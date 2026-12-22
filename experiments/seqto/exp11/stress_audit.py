"""Independent NumPy refit and transfer audit of the signed policies.

Uses only the source fields at each excitation and the known coordinates of
the two edited cells. No challenger force or field is passed to the scorer.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import numpy as np
from replicate11 import METHODS, check, read, inputs, state, directed, features


def fit(train, records):
    links, x, contexts = features(train, records)
    check(len(links) == 2056, 'Training edge count changed')
    y = np.array([float(records[b]['force_N']) - float(records[a]['force_N']) for a,b in links])
    active = np.flatnonzero(np.any(x, axis=0))
    mu = np.stack([v.mean(0) for v in contexts])
    scale = np.array([(2 / v.var(axis=0).sum())**.5 for v in contexts])
    blocks = [x[:,active], *[(v-m)*s for v,m,s in zip(contexts,mu,scale)]]
    models = {}
    for name, use in zip(METHODS, ((), (0,), (1,), (0,1))):
        z = np.column_stack([blocks[0], *[blocks[i+1] for i in use]])
        gram = z.T @ z
        gram.flat[::len(gram)+1] += .01 * np.trace(gram) / 64
        w = np.linalg.solve(gram, z.T @ y)
        raw = np.zeros(630)
        raw[active] = w[:len(active)]
        context = np.zeros((2,18))
        for j,idx in enumerate(use):
            context[idx] = w[len(active)+18*j:len(active)+18*(j+1)]
        models[name] = raw, context

    def scores(source, field, targets):
        grid = state(source, {'flux16': field})
        out = {m: {} for m in METHODS}
        for target in targets:
            check((source ^ target).bit_count()==2, 'Invalid relocation')
            donor = 632 - (source & ~target).bit_length()
            recipient = 632 - (target & ~source).bit_length()
            patches = []
            for pos in (donor,recipient):
                r,c = divmod(pos,35)
                patches.append(grid[:,r:r+3,c:c+3].reshape(2,9))
            fields = (np.column_stack(patches)-mu)*scale[:,None]
            for m,(raw,context) in models.items():
                out[m][target] = raw[recipient]-raw[donor]+np.sum(context*fields)
        return out
    return scores


def unique(rows):
    d = {int(r['key'],16):r for r in rows}
    check(len(d)==len(rows) and all(k.bit_count()==180 for k in d), 'Duplicate or malformed layout')
    return d


def audit_pool(exc, records, scores, expected):
    choices = defaultdict(list)
    links = directed(records)
    for a,b in links:
        choices[a].append(b)
    group = {}
    for key in choices:
        stack = [key]
        while stack:
            k = stack.pop()
            if k not in group:
                group[k] = key
                stack.extend(choices[k])
    pred = {k:scores(k,records[k]['flux16'],targets) for k,targets in choices.items()}
    y = {k:float(r['force_N']) for k,r in records.items()}
    for a,targets in choices.items():
        pred[a]['oracle'] = {b:y[b]-y[a] for b in targets}
    summary = {}
    for method in (*METHODS, 'oracle'):
        gains = []
        blocks = defaultdict(list)
        for a,targets in choices.items():
            if len(targets)<2:
                continue
            s = pred[a][method]
            b = min(targets, key=lambda t:(-s[t],t))
            pick = b if s[b]>0 else a
            gain = y[pick]-y[a]
            target, effect = expected.pop((exc,method,a))
            check(target==pick and abs(effect-gain)<1e-12, f'Different choice at {exc} for {method}')
            gains.append(gain)
            blocks[group[a]].append(gain)
        correct = sum(int(np.sign(pred[a][method][b])==np.sign(y[b]-y[a])) for a,b in links)
        summary[exc,method] = dict(layouts=len(y), edges=len(links)//2, starts=len(gains),
            components=len(blocks), mean_N=mean(gains), mean_component_N=mean(map(mean,blocks.values())),
            improved=sum(x>1e-5 for x in gains), lost=sum(x< -1e-5 for x in gains), sign_acc=correct/len(links))
    return summary


def verify(data, detail, results=None):
    records, _, _ = inputs(data)
    pools = {at:unique(read(data/f'cache{at}.csv')) for at in (625,500,375)}
    challengers = unique(read(data/'challengers.csv'))
    record = json.loads((data/'record.jsonl').read_text())
    ref = int(record['key'].split('@')[0],16)
    blocked = {ref}.union(challengers, *pools.values())
    train = sorted(k for k in records if all((k^b).bit_count()>=4 for b in blocked))
    check((len(blocked),len(train),len(challengers))==(1108,523,188), 'Unexpected holdout')
    scores = fit(train, records)
    expected = {}
    for r in read(detail):
        k = int(r['AT']),r['method'],int(r['source'],16)
        check(k not in expected, 'Repeated decision')
        expected[k] = (int(r['choice'],16),float(r['gain_N']))
    summary = {}
    for exc, pool in pools.items():
        summary.update(audit_pool(exc,pool,scores,expected))
        print(exc,'AT patch_B',summary[exc,'patch_B'])
    check(not expected,'Unused recorded decisions')
    pred = scores(ref, record['flux16'], sorted(challengers))
    actual = {k:float(v['force_N']) for k,v in challengers.items()}
    baseline = float(record['force_N'])
    check(baseline > max(actual.values()), 'Reference no longer best')
    elite = {}
    for m,s in pred.items():
        order = sorted(s, key=lambda k:(-s[k],k))
        vals = [actual[k] for k in order]
        elite[m] = dict(record_N=baseline, best_challenger_N=max(vals),
            false_positives=sum(int(a>0) for a in s.values()), first_N=vals[0],
            selected_N=vals[0] if s[order[0]]>0 else baseline,
            rank_of_best=vals.index(max(vals))+1,best5_N=max(vals[:5]))
    print('Elite patch_B',elite['patch_B'])
    if results:
        for name, table in [('stress',summary),('elite',elite)]:
            for row in read(results/(name+'.csv')):
                key = (int(row['AT']),row['method']) if name=='stress' else row['method']
                for metric, value in table.pop(key).items():
                    check(abs(value-float(row[metric]))<1e-12, f'Drift in {name} {key} {metric}')
            check(not table,'Incomplete '+name+' table')
        print('All transfer summaries and all elite rankings matched.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--detail',type=Path,required=True)
    p.add_argument('--results',type=Path,help='Directory containing stress.csv and elite.csv')
    verify(**vars(p.parse_args()))

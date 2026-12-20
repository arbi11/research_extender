"""Retrospective, held-out top-three action replay on recorded PPO continuations.

Usage: python branch_replay.py DATA_DIR (or omit DATA_DIR for the reduced archive).
For each greedy PPO state find stochastic A trajectories matching the entire action
history, designer and excitation. Quantities before/after a choice use actual
logged FEMM outputs. Force from a later trajectory is never used to choose its
own branch. Random resplits reuse trajectories, they do not add observations.
"""
import argparse, json, csv, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

OUT = Path('branch')


def export(name, rows):
    with open(OUT / name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def rows(p):
    with p.open() as f:
        for l in f:
            yield json.loads(l)


def getstates(root):
    final_maps = {}
    cases = defaultdict(dict)
    moves = defaultdict(dict)
    for s in ('s0', 's1', 's2'):
        meta = json.loads((root / s / ('results_exp2_' + s + '.json')).read_text())
        assert not meta['mock'] and (not meta['errors']) and meta['finished']
        final_maps[s] = {(int(float(at)), v['key']): v for at, case in meta['contestants']['A'].items() for v in case['charged_layouts']}
        for p in rows(root / s / 'plays.jsonl'):
            if p['contestant'] != 'A' or p['cut_by_budget']:
                continue
            assert p['job'] == s and len(p['actions']) == p['steps'] == 75
            case = (s, int(p['at']))
            assert p['play'] not in cases[case]
            label = final_maps[s][case[1], p['final_key']]
            assert abs(label['femm_N'] - p['final_force_N']) < 0.0001
            p['final_pred'] = label['pred_N']
            cases[case][p['play']] = p
        for d in rows(root / ('control_' + s) / 'decisions.jsonl'):
            if d['arm'] != 'SA':
                continue
            assert d['play'] == 0 and d['job'] == s
            case = (s, int(d['at']))
            assert d['step'] not in moves[case]
            moves[case][d['step']] = d
    assert len(cases) == len(moves) == 15
    keys = {}
    for case, ps in sorted(cases.items()):
        s, at = case
        seq = ps[0]['actions']
        assert len(moves[case]) == 75
        for i, d in sorted(moves[case].items()):
            assert int(seq[i]) == d['chosen'] == d['short'][0]
            assert d['i_femm'] == int(np.argmax(d['femm'])) and len(set(d['short'])) == len(d['short']) in (2, 3)
            if i < 74:
                assert abs(d['femm'][0] - moves[case][i + 1]['cur']) < 1e-06
            else:
                assert abs(d['femm'][0] - ps[0]['final_force_N']) <= 1e-05
            pools = [[] for _ in d['short']]
            for play, p in sorted(ps.items()):
                if not play or seq[:i] != p['actions'][:i]:
                    continue
                c = int(p['actions'][i])
                if c in d['short']:
                    k = d['short'].index(c)
                    pools[k].append([play, p['final_force_N'], p['final_iron'], p['final_pred']])
            keys[s+'_'+str(at)+'_'+str(i+1)]={'s':s,'at':at,'move':i+1,'ppo_final':ps[0]['final_force_N'],
                'actions':d['short'],'new_iron':d['new'],'now':d['femm'],'surrogate':d['pred'],'pools':pools}
    print('PPO plays with play zero excluded:', sum((len(v) - 1 for v in cases.values())))
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, nargs='?')
    a = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    reduced = OUT / 'states.json'
    if a.data:
        D = getstates(a.data)
        # Reduced data contains action choices and rewards but no private model weights or masks.
        reduced.write_text(json.dumps(D,separators=(',',':'))+'\n')
    else:
        if not reduced.is_file():
            parser.error('Pass the extracted private inputs directory for the first run.')
        D = json.loads(reduced.read_text())
    assert len(D) == 1125
    recap = []
    status = []
    for key, d in D.items():
        P = d['pools']
        n = [len(g) for g in P]
        m = int(np.argmax(d['now']))
        s = int(np.argmax(d['surrogate']))
        av = [round(np.mean([x[1] for x in g]), 8) if g else None for g in P]
        rec=dict(designer=d['s'],AT=d['at'],move=d['move'],immediate_best_rank=m+1,surrogate_best_rank=s+1,
                force_spread_N=max(d['now'])-min(d['now']),min_visits=min(n),available_actions=sum(k>0 for k in n),
                greedy_final_N=d['ppo_final'])
        for i in range(len(n)):
            rec.update({f'action{i+1}':d['actions'][i],f'new_iron{i+1}':d['new_iron'][i],f'immediate_N{i+1}':d['now'][i],
                f'n{i+1}':n[i],f'mean_terminal_N{i+1}':av[i]})
        status.append(rec)
        if m != 0 and n[0] and n[m] and (d['now'][m] - d['now'][0] > 1e-07):
            diff = av[m] - av[0]
            recap.append(dict(designer=d['s'],AT=d['at'],move=d['move'],ppo_action=d['actions'][0],
               reranked_action=d['actions'][m],n_ppo=n[0],n_reranked=n[m],min_both=min(n[m],n[0]),n_all_min=min(n),
               immediate_ppo_N=d['now'][0],immediate_reranked_N=d['now'][m],immediate_increase_N=d['now'][m]-d['now'][0],
               terminal_ppo_N=av[0],terminal_reranked_N=av[m],terminal_change_N=diff,terminal_change_pct=100*diff/av[0],
               terminal_delta_as_pct_greedy=100*diff/d['ppo_final']))
    export('state_coverage.csv', status)
    export('immediate_vs_terminal.csv', recap)
    def caseavg(R, field):
        groups = defaultdict(list)
        for row in R:
            groups[row['designer'], row['AT']].append(row[field])
        return float(np.mean([np.mean(q) for q in groups.values()]))
    print('All 3 observed:', sum((x['available_actions'] == 3 for x in status)))
    sensitivity = []
    for n in [1, 2, 3, 4, 5, 10]:
        R = [x for x in recap if x['min_both'] >= n]
        r=dict(min_n=n,states=len(R),cases=len(set((x['designer'],x['AT']) for x in R)),
               win=sum(x['terminal_change_N']>1e-5 for x in R),loss=sum(x['terminal_change_N']< -1e-5 for x in R),
               tie=sum(abs(x['terminal_change_N'])<=1e-5 for x in R),
               net_mean_pct=np.mean([x['terminal_delta_as_pct_greedy'] for x in R]),
               net_case_mean_pct=caseavg(R,'terminal_delta_as_pct_greedy'))
        print(r)
        sensitivity.append(r)
    export('support_sensitivity.csv', sensitivity)
    # Compare all choices on the SAME held-out suffixes. 1 and 2 rollouts on
    # common min=4 support; 4 on min=8 and 8 on min=16 as sensitivity.
    reps=2000
    results = []
    for k, minimum in [(1, 4), (2, 4), (1, 8), (2, 8), (4, 8), (8, 16)]:
        for key, d in D.items():
            p = [np.array([z[1] for z in x], float) for x in d['pools']]
            if len(p) != 3 or min(map(len, p)) < minimum:
                continue
            seed = int.from_bytes(hashlib.sha256(('seqto' + key).encode()).digest()[:8], 'little')
            rng = np.random.default_rng(seed)
            select = []
            test = []
            learned = []
            chrono = []
            future = []
            future_pred = []
            for bi, a in enumerate(p):
                mu_pred = np.array([z[3] for z in d['pools'][bi]])
                chrono.append(a[:k].mean())
                future.append(a[k:].mean())
                future_pred.append(mu_pred[:k].mean())
                # Sampling without replacement per action and repeated split.
                idx=np.argpartition(rng.random((reps,len(a))),k-1,axis=1)[:,:k]
                v = a[idx].sum(1)
                learned.append(mu_pred[idx].mean(1))
                select.append(v / k)
                test.append((a.sum() - v) / (len(a) - k))
            select = np.stack(select, 1)
            test = np.stack(test, 1)
            opt = np.argmax(select, axis=1)
            y = test[np.arange(reps), opt]
            ref = test[:, 0]
            simulated = test[np.arange(reps), np.argmax(np.stack(learned, 1), axis=1)]
            now = test[:, np.argmax(d['now'])]
            surrogate = test[:, np.argmax(d['surrogate'])]
            scale = 100 / d['ppo_final']
            results.append(dict(k=k,min_support=minimum,designer=d['s'],AT=d['at'],move=d['move'],
                   n1=len(p[0]),n2=len(p[1]),n3=len(p[2]),immediate_differs=int(np.ptp(d['now'])>1e-7),
                   ppo_heldout_N=ref.mean(),rollout_heldout_N=y.mean(),exact_heldout_N=now.mean(),
                   rollout_delta_pct=(y-ref).mean()*scale,exact_delta_pct=(now-ref).mean()*scale,
                   surrogate_delta_pct=(surrogate-ref).mean()*scale,
                   predicted_rollout_delta_pct=(simulated-ref).mean()*scale,
                   chronological_delta_pct=(future[np.argmax(chrono)]-future[0])*scale,
                   chrono_pred_delta_pct=(future[np.argmax(future_pred)]-future[0])*scale,
                   rollout_switched_pct=100*(opt!=0).mean(),
                   hindsight_delta_pct=(max(q.mean() for q in p)-p[0].mean())*scale,
                   rollout_optimism_pct=(select.max(1)-y).mean()*scale))
    export('replay_states.csv', results)
    summary = []
    for k, n in sorted(set(((x['k'], x['min_support']) for x in results))):
        for label in ('all', 'unequal_immediate', 'tied_immediate'):
            r=[x for x in results if x['k']==k and x['min_support']==n and
                     (label=='all' or bool(x['immediate_differs'])==(label=='unequal_immediate'))]
            if not r:
                continue
            s = dict(k=k, min_support=n, group=label, states=len(r), cases=len(set(((x['designer'], x['AT']) for x in r))))
            for field in ('rollout_delta_pct', 'exact_delta_pct', 'surrogate_delta_pct', 'predicted_rollout_delta_pct', 'chronological_delta_pct', 'chrono_pred_delta_pct', 'rollout_switched_pct', 'hindsight_delta_pct', 'rollout_optimism_pct'):
                s[field] = np.mean([x[field] for x in r])
                s['case_' + field] = caseavg(r, field)
            summary.append(s)
            if label == 'all':
                print(k, n, label, len(r), [round(s['case_' + f + '_delta_pct'], 3) for f in ('rollout', 'exact', 'surrogate', 'hindsight')])
    export('replay_summary.csv', summary)
if __name__ == '__main__':
    main()

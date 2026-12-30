"""Check the public tables or rebuild them from the private measurement ledger."""
import argparse
import csv
import io
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

from audit import audit, digest, require
from measure import charged, check_targets, geometry, read_cache
from settings import ARMS, CASES, HERE, K, N, NEW, OLD, load, name

TOL = 1e-5
RECORD = 73.73560229915084
GROUPS = ('fresh', 'replay')


def group(s):
    return 'fresh' if s in NEW else 'replay'


def min_distance(k, others):
    return min((int(k, 16) ^ int(j, 16)).bit_count() for j in others)


def signatures(work):
    # Only paid observations, plans and fixed choices. No post-prefix labels.
    output = {}
    for s in CASES:
        plan = load(work / 'plans' / name(s))
        plan.pop('seconds')
        prefix = load(work / 'first' / name(s))['paid']
        output[str(s)] = dict(pool=len(plan['candidates']), paid=digest(list(prefix.items())),
                              plan=digest(plan), choices=digest(plan['picks']))
    return output


def compare(rows, arm, reference, metric='final'):
    end = '_N' if metric == 'final' else '_last5_N'
    pairs = [(r[arm + end], r[reference + end]) for r in rows]
    pct = [100 * (x / y - 1) for x, y in pairs]
    return dict(outcome=metric, strategy=arm, reference=reference, n=len(rows),
                wins=sum(x-y > TOL for x, y in pairs),
                ties=sum(abs(x-y) <= TOL for x, y in pairs),
                losses=sum(y-x > TOL for x, y in pairs),
                mean_pct=round(fmean(pct), 8), median_pct=round(median(pct), 8),
                min_pct=round(min(pct), 8), max_pct=round(max(pct), 8),
                mean_delta_N=round(fmean(x-y for x, y in pairs), 8))


def summarize(rows):
    require([r['stream'] for r in rows] == list(CASES), 'Wrong cases or order')
    for r in rows:
        require(r['group'] == group(r['stream']) and r['budget'] == N + K, 'Cohort/budget')
        for arm in ARMS:
            tail = r[arm + '_last5_N']
            require(0 < tail < float('inf') and r['prefix_N'] > 0 and
                    max(r['prefix_N'], tail) == r[arm + '_N'], 'Invalid retained score')
        require(1 <= r['shared_picks'] <= K and 2 <= r['diverse_min_cells'] and
                (r['relaxed_slots'] > 0) == (r['diverse_min_cells'] < 12), 'Spacing/overlap')
        require(r['diverse_N'] - r['direct_N'] <= TOL or r['diverse_best_new'] == 1,
                'Diverse win without a new proposal')
    results = []
    for g in GROUPS:
        block = [r for r in rows if r['group'] == g]
        for arm, ref in [('diverse','direct'), ('diverse','ppo'), ('diverse','random'),
                         ('direct','ppo'), ('random','ppo')] + [(a,'prefix') for a in ARMS]:
            results.append(dict(group=g, **compare(block, arm, ref)))
        for ref in ('direct', 'random'):
            results.append(dict(group=g, **compare(block, 'diverse', ref, 'last5')))
    return results


def score(work):
    audit(work)
    paid, choices = charged(work)
    records = read_cache(work / 'ledger.jsonl')
    truth = {geometry(r): r['force_N'] for r in records}
    used = set().union(*(p.keys() for p in paid.values()),
                       *(keys for arms in choices.values() for keys in arms.values()))
    require(len(records) == len(truth) and set(truth) == used, 'Measurement ledger mismatch')
    executed = load(work / 'physical.json')
    rows, picks, costs = [], [], []
    for s in CASES:
        filename = name(s)
        result = load(work / 'labels' / filename)
        plan = load(work / 'plans' / filename)
        pool = plan['candidates']
        keys = choices[s]
        for k, v in paid[s].items():
            require(truth[k] == v['N'], 'Prefix measurement')
        require(result['selected'] == keys and all(truth[k] == score for k, score in
                result['forces'].items()), 'Trial measurement')
        prefix = max(v['N'] for v in paid[s].values())
        r = dict(group=group(s), stream=s, budget=N + K, prefix_N=prefix, pool=len(pool))
        for arm in ARMS:
            best = max(keys[arm], key=truth.get)
            r[arm + '_last5_N'] = truth[best]
            r[arm + '_N'] = max(prefix, truth[best])
            if arm == 'diverse':
                r['diverse_best_new'] = int(best not in keys['direct'])
        r['shared_picks'] = len(set(keys['direct']) & set(keys['diverse']))
        r['relaxed_slots'] = sum(t < 12 for t in plan['thresholds'])
        r['ppo_overlap'] = len(set(keys['ppo']) & set(pool))
        ranking = sorted(pool, key=lambda k: (-pool[k]['score'], k))
        for arm in ('direct', 'diverse', 'random'):
            selected = keys[arm]
            d = [(int(x, 16) ^ int(y, 16)).bit_count() for x, y in combinations(selected, 2)]
            r[arm + '_min_cells'] = min(d)
            r[arm + '_mean_cells'] = fmean(d)
            for i, key in enumerate(selected):
                threshold = plan['thresholds'][i-1] if i and arm == 'diverse' else ''
                picks.append(dict(group=group(s), stream=s, strategy=arm, position=i+1,
                                  model_rank=ranking.index(key)+1, threshold=threshold,
                                  min_cells=min_distance(key, selected[:i]) if i else '',
                                  predicted_N=pool[key]['score'], measured_N=truth[key],
                                  beats_prefix=int(truth[key]-prefix > TOL)))
        rows.append(r)
        rollout = load(work / 'histories' / filename)['native'] if s in NEW else 0
        extra = load(work / 'first' / filename)['native_prefix'] if s in NEW else 0
        native = executed['rollouts'].get(str(s), [])
        require(len(native) == len(set(native)) == rollout + extra and
                set(native) <= set(paid[s]).union(keys['ppo']), 'Physical count')
        costs.append(dict(group=group(s), stream=s, budget_per_arm=N+K,
                          rollout=rollout, prefix_labels=extra,
                          unique_tail_requests=len(result['forces'])))
    require(max(r['ppo_N'] for r in rows if r['group'] == 'replay') == RECORD, 'Prior best')
    historical = set(choices[OLD[0]]['direct'])
    require(all(set(choices[s]['direct']) == historical for s in OLD), 'Earlier top five')
    coverage = []
    for g in GROUPS:
        for arm in ('direct', 'diverse', 'random'):
            selected = [k for s in CASES if group(s) == g for k in choices[s][arm]]
            slots = [p for p in picks if p['group'] == g and p['strategy'] == arm]
            subset = [r for r in rows if r['group'] == g]
            coverage.append(dict(group=g, strategy=arm, requests=len(slots),
                                 distinct=len(set(selected)), old_five_hits=sum(k in historical for k in selected),
                                 min_cells=min(r[arm + '_min_cells'] for r in subset),
                                 mean_cells=round(fmean(r[arm + '_mean_cells'] for r in subset), 6),
                                 median_rank=median(p['model_rank'] for p in slots),
                                 worst_rank=max(p['model_rank'] for p in slots),
                                 beats_prefix=sum(p['beats_prefix'] for p in slots),
                                 best_proposal_N=max(p['measured_N'] for p in slots),
                                 best_final_N=max(r[arm + '_N'] for r in subset)))
    confirmations = load(work / 'confirmations.json')
    targets = check_targets(paid, choices, truth)
    require(set(targets) == set(confirmations), 'Confirmation coverage')
    max_diff = max(abs(truth[k]-confirmations[k]) for k in targets)
    require(max_diff <= 0.001, 'Empty-cache repeat mismatch')
    rollout_keys = [k for v in executed['rollouts'].values() for k in v]
    post = executed['verification']
    require(not set(rollout_keys).intersection(post) and len(post) == len(set(post)) and
            set(post) <= set().union(*(ks for arms in choices.values() for ks in arms.values())),
            'Solver work mismatch')
    counts = [dict(rollouts_and_prefix=len(rollout_keys), distinct_rollout_masks=len(set(rollout_keys)),
                   verification=len(post), confirmations=len(targets), distinct_paid=len(truth),
                   max_abs_confirmation_delta_N=max_diff,
                   physical_total=len(rollout_keys)+len(post)+len(targets))]
    return dict(runs=rows, summary=summarize(rows), coverage=coverage, costs=costs,
                executions=counts, picks=picks)


def render(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def read(path):
    def number(v):
        try:
            return int(v) if v.isdigit() else float(v)
        except ValueError:
            return v
    with path.open() as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path)
    p.add_argument('--out', type=Path, default=HERE / 'results')
    p.add_argument('--plans-only', action='store_true')
    args = p.parse_args()
    if args.work:
        require(signatures(args.work) == load(HERE / 'reference.json'), 'Different candidate plans')
        if args.plans_only:
            audit(args.work, True)
            return
        args.out.mkdir(parents=True, exist_ok=True)
        for label, records in score(args.work).items():
            destination = args.work if label == 'picks' else args.out
            (destination / (label + '.csv')).write_text(render(records))
    elif args.plans_only:
        p.error('Expected --work with --plans-only')
    summary = summarize(read(args.out / 'runs.csv'))
    require(render(summary) == (args.out / 'summary.csv').read_text(), 'Summary mismatch')
    passed = all(r['wins'] > r['losses'] and r['mean_pct'] > 0 for r in summary[:2])
    print('Verified paired comparisons. Advance diversity:', passed)


if __name__ == '__main__':
    main()

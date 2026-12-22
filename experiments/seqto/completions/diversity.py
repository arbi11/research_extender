"""Post-hoc reuse and geometry checks for s2. No outcomes feed back into planning."""
import argparse
from functools import reduce
from itertools import combinations
from pathlib import Path

from report import TOL, render, score_files
from trial import ATS, NEW_SEED, cases, load, tag


def summarize(work):
    # Recheck the selection locks and paired budgets before inspecting masks.
    rows, _ = score_files(work)
    by_run = {(r['designer'], r['at'], r['stream']): r for r in rows}
    labels, pools, baselines = {}, {}, {}
    prior_ppo = set()
    for i, at, stream in cases():
        name = tag(i, at, stream) + '.json'
        result = load(work / 'verify' / name)
        baseline = {k: v['N'] for k, v in load(work / 'first' / name)['paid'].items()}
        baseline.update({k: result['forces'][k] for k in result['selected']['ppo']})
        if stream != NEW_SEED:
            prior_ppo.update(baseline)
        if i == 2:
            baselines[at, stream] = max(baseline, key=baseline.get)
            labels[at, stream] = result
            pools[at, stream] = set(load(work / 'plans' / name)['candidates'])

    records = []
    for at in ATS:
        streams = sorted(s for a, s in labels if a == at)
        old = set()
        for stream in streams:
            row = by_run['s2', at, stream]
            result = labels[at, stream]
            choices = result['selected']['direct']
            winner = max(choices, key=result['forces'].get)
            won = row['direct_N'] - row['ppo_N'] > TOL
            distances = [(int(k, 16) ^ int(j, 16)).bit_count()
                         for k, j in combinations(choices, 2)]
            bits = [int(k, 16) for k in choices]
            changes = (int(baselines[at, stream], 16) ^ int(winner, 16)).bit_count()
            records.append(dict(group=row['group'], at=at, stream=stream,
                                pool=len(pools[at, stream]),
                                earlier_direct_repeats=len(old.intersection(choices)),
                                distinct_direct_so_far=len(old.union(choices)),
                                min_cells_changed=min(distances), max_cells_changed=max(distances),
                                shared_iron=reduce(int.__and__, bits).bit_count(),
                                union_iron=reduce(int.__or__, bits).bit_count(),
                                best_pick_vs_ppo_cells=changes, direct_win=int(won),
                                win_seen_in_27_ppo_runs=int(winner in prior_ppo) if won else ''))
            old.update(choices)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(render(summarize(args.work)))

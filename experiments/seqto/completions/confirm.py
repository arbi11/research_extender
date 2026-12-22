"""Independent empty-cache force checks for the final PPO and direct s2 designs."""
import copy
import csv
import multiprocessing as mp
import tempfile
from pathlib import Path

from trial import ATS, arguments, cases, load, tag


def confirm(task):
    from generate import evaluator
    from ccore_femm import mask_from_key
    args, at = task
    matched = {}
    for case in cases():
        if case[:2] != (2, at):
            continue
        name = tag(*case) + '.json'
        prefix = load(args.work / 'first' / name)['paid']
        data = load(args.work / 'verify' / name)
        for arm in ('ppo', 'direct'):
            paid = {k: v['N'] for k, v in prefix.items()}
            paid.update({k: data['forces'][k] for k in data['selected'][arm]})
            best = max(paid, key=paid.get)
            matched[best] = paid[best]
    rows = []
    for index, (key, expected) in enumerate(matched.items(), start=1):
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            cfg = copy.copy(args)
            cfg.work = Path(tmp)
            solver = evaluator(cfg, 2, at)
            try:
                force = solver(mask_from_key(key), at)[1]
                if solver.n_solved != 1 or not abs(force - expected) <= 0.001:
                    raise ValueError(f'Confirmation failed at {at} AT')
            finally:
                solver.close()
            rows.append(dict(at=at, design=index, trial_N=expected,
                             independent_N=force, abs_difference_N=abs(force - expected)))
    return rows


if __name__ == '__main__':
    args = arguments()
    args.port += 60
    with mp.get_context('fork').Pool(min(args.workers, 3)) as pool:
        rows = [r for group in pool.map(confirm, [(args, a) for a in ATS]) for r in group]
    with (args.work / 'confirmation.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'unique final s2 designs re-solved, maximum difference in N',
          max(r['abs_difference_N'] for r in rows))

"""Pre-measurement draw from the remaining Experiment 9 frame. No field lookups."""
from collections import Counter
import argparse
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp9'))
import plan9 as prev
from plan9 import (check, read, write, digest, hashes, validate_frame, check_prior,
                   SOURCE, DELTA, NAMES, traits)

SEED = 2026122110
COUNTS = (582, 0, 904, 385, 481)
QUOTAS = (10, 0, 10, 40, 40)


def remaining(nine, prior):
    lock = json.loads((prev.HERE/'lock.json').read_text())
    check(hashes(nine) == lock, 'Wrong Experiment 9 frame or sample')
    frame = read(nine/'frame.csv')
    validate_frame(frame, prior)
    past = read(nine/'choices.csv')
    check(past == stringify(prev.sample(frame)), 'Wrong previous sample')
    paid = {r['key'] for r in past}
    rows = [r for r in frame if not {r['before'], r['after']} & paid]
    check(len(paid) == 200 and len(rows) == 2352 and
          Counter(int(r['group']) for r in rows) == Counter(dict(enumerate(COUNTS,1))),
          'Unexpected remaining families')
    return rows


def stringify(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


def sample(frame):
    rng = random.Random(SEED)
    chosen = []
    for g, (n, q) in enumerate(zip(COUNTS, QUOTAS), 1):
        rows = sorted((r for r in frame if int(r['group']) == g), key=lambda r:r['before'])
        check(len(rows) == n, 'Population count')
        chosen.extend(rng.sample(rows, q))
    rng.shuffle(chosen)
    sides = ['before', 'after'] * 50
    rng.shuffle(sides)
    out = []
    for i, (r, side) in enumerate(zip(chosen, sides), 1):
        for s in [side, 'after' if side == 'before' else 'before']:
            out.append(dict(call=len(out)+1, pair=i, group=int(r['group']), side=s,
                            key=r[s], actions=r[s+'_path']))
    check(len(out) == len({r['key'] for r in out}) == 200, 'Overlapping endpoints')
    return out


def validate(a, paths=False):
    frame = remaining(a.nine, a.prior)
    check(frame == read(a.work/'frame.csv'), 'Changed eligibility')
    picks = read(a.work/'choices.csv')
    check(picks == stringify(sample(frame)), 'Draw changed')
    check(hashes(a.work) == json.loads((a.work/'lock.json').read_text()) ==
          json.loads((HERE/'lock.json').read_text()), 'Selection lock')
    if paths:
        check_prior(a, picks)
    return picks


def args(measure=False):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('prior', 'inputs', 'nine', 'work'):
        p.add_argument('--'+k, required=True, type=lambda s:Path(s).resolve())
    if measure:
        p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    return p.parse_args()


if __name__ == '__main__':
    a = args()
    frame = remaining(a.nine, a.prior)
    choices = sample(frame)
    check_prior(a, choices)
    a.work.mkdir(parents=True, exist_ok=True)
    write(a.work/'frame.csv', frame)
    write(a.work/'choices.csv', choices)
    lock = hashes(a.work)
    (a.work/'lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    if (HERE/'lock.json').exists():
        validate(a)
    print('100 unseen pairs, 200 legal paths, no new solves.', lock)

"""Independently verify locked masks, geometry and 625 AT charge ledgers."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from settings import ARMS, AT, C, CASES, DESIGNER, K, N, OLD, load, name

# Digest of (arm, mask, force) in the earlier archive, ordered by stream,
# then PPO, direct, random, then pick. This covers 4 x 3 x 5 observations.
PRIOR_LABELS = '2715f5de8a092a9b6cd52ee46d512649101ea21616b482091219889d9d3b0088'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, separators=(',', ':'), sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def cells(key):
    raw = bytes.fromhex(key)
    require(len(raw) == 79 and raw.hex() == key and not raw[-1] & 3, 'Mask encoding')
    return {j for j in range(630) if raw[j // 8] & (128 >> (j % 8))}


def check_plan(paid, plan):
    pool, picks = plan['candidates'], plan['picks']
    require(len(paid) == N and len(pool) >= K and not paid.keys() & pool.keys(), 'Pool or prefix')
    for k, row in paid.items():
        require(len(cells(k)) == row['iron'] <= 180 and 0 < row['N'] < math.inf, 'Paid state')
    layouts = {k: cells(k) for k in pool}
    for k, row in pool.items():
        require(len(layouts[k]) == 180 and row['parent'] in paid
                and math.isfinite(row['score']), 'Invalid proposal')
    ranking = sorted(pool, key=lambda k: (-pool[k]['score'], k))
    require(ranking[:K] == picks['direct'], 'Direct ranking')
    random = picks['random']
    require(len(set(random)) == len(random) == K and set(random) <= pool.keys(), 'Random picks')

    # Use the largest feasible separation capped at 12. All distances between
    # equal-mass sets are even, so this reproduces every two-cell fallback.
    chosen, thresholds = [ranking[0]], []
    for _ in range(K - 1):
        gap = {k: min(len(layouts[k].symmetric_difference(layouts[j])) for j in chosen)
               for k in ranking if k not in chosen}
        threshold = min(12, max(gap.values()))
        chosen.append(next(k for k in ranking if k in gap and gap[k] >= threshold))
        thresholds.append(threshold)
    require(chosen == picks['diverse'], 'Diverse ranking')
    require(thresholds == plan['thresholds'], 'Relaxation thresholds')


def check_labels(seed, paid, picks, history, result, seen):
    require((history['designer'], history['at'], history['stream']) ==
            (f's{DESIGNER}', AT, seed), 'Wrong stream')
    events = history['events'][:N + K]
    require(events[:N] == [[k, r['iron']] for k, r in paid.items()], 'Prefix order')
    tail = [k for k, iron in events[N:] if len(cells(k)) == iron <= 180]
    selected, truth = result['selected'], result['forces']
    require(set(selected) == set(ARMS) and selected['ppo'] == tail, 'Wrong PPO tail or arms')
    require(set(truth) == set().union(*selected.values()), 'Missing or extra solver labels')
    for arm, keys in selected.items():
        require(len(keys) == K and len(set(paid).union(keys)) == N + K, 'Charged budget')
        require(arm == 'ppo' or picks[arm] == keys, 'Choices changed after lock')
    for k, value in [(k, r['N']) for k, r in paid.items()] + list(truth.items()):
        require(0 < value < math.inf and seen.setdefault(k, value) == value,
                'Inconsistent force for repeated geometry')


def audit(work, plans_only=False):
    locks = load(work / 'locks.json')
    require(set(locks) == {Path(name(s)).stem for s in CASES}, 'Unexpected stream set')
    previous = load(C / 'native_reference.json')
    plans, seen, replay = {}, {}, []
    for seed in CASES:
        path = work / 'plans' / name(seed)
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == locks[path.stem], 'Plan changed since lock')
        plan = json.loads(raw)
        paid = load(work / 'first' / name(seed))['paid']
        check_plan(paid, plan)
        if seed in OLD:
            ref = previous[path.stem]
            old = {k: plan[k] for k in ('parents', 'candidates', 'predictions')}
            old['picks'] = {k: plan['picks'][k] for k in ('direct', 'random', 'local')}
            require(digest(list(paid.items())) == ref['prefix'] and digest(old) == ref['plan'],
                    'Archived inputs changed')
        plans[seed] = paid, plan['picks']
    print(f'Checked {len(plans)} locked plans and all diverse choices.')
    if plans_only:
        return
    for seed, (paid, picks) in plans.items():
        result = load(work / 'labels' / name(seed))
        history = load(work / 'histories' / name(seed))
        check_labels(seed, paid, picks, history, result, seen)
        if seed in OLD:
            for arm in ('ppo', 'direct', 'random'):
                replay.extend((arm, k, result['forces'][k]) for k in result['selected'][arm])
    require(digest(replay) == PRIOR_LABELS, 'Archived outcomes changed')
    print(f'Checked {len(plans) * len(ARMS)} arms of {N + K} requests each, '
          f'{len(seen)} distinct measured layouts and {len(replay)} archived selections.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--plans-only', action='store_true')
    args = parser.parse_args()
    audit(args.work, args.plans_only)

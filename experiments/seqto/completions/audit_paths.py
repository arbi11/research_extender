"""Independently validate paid PPO prefixes, legal completions and locked picks.

No FEMM invocation or candidate force lookup is needed. This check uses the
original controller, even if the planner uses a different representation.
"""
from collections import Counter
import math

import numpy as np

from trial import HORIZON, IRON, K, NEW_SEED, PAID, arguments, cases, load, tag


def check(value, message):
    if not value:
        raise ValueError(message)


def step(state, digit):
    from seqto_v3 import apply_move

    mask, location, previous = state
    check(digit in '01234567' and mask.sum() < IRON, 'Invalid action or play already full')
    action = int(digit)
    result, position, accepted, _ = apply_move(mask, location, previous, action)
    check(accepted and result.sum() <= IRON, 'Rejected action or iron limit exceeded')
    return result, position, action


def audit_prefix(record, paid):
    from ccore_femm import mask_key
    from seqto_v3 import START_POS, START_PREV, start_layout

    events = record['events'][:PAID]
    check(len(events) == len(paid) == PAID, 'Wrong prefix cost')
    check(list(paid) == [key for key, _ in events], 'Paid prefix or order changed')
    states = {}
    for play, (moves, _, _) in enumerate(record['history']):
        state = start_layout(), START_POS, START_PREV
        for n in range(len(moves) + 1):
            check(n <= HORIZON, 'PPO play over horizon')
            if n:
                state = step(state, moves[n - 1])
            mask, pos, prev = state
            key = mask_key(mask)
            if key in states:
                continue
            check(events[len(states)] == [key, int(mask.sum())], 'First visit differs from ledger')
            saved = paid[key]
            check((saved['play'], saved['actions'], tuple(saved['pos']), saved['prev'], saved['iron'])
                  == (play, moves[:n], pos, prev, int(mask.sum())), 'Incorrect saved anchor state')
            check(math.isfinite(saved['N']) and saved['N'] > 0, 'Invalid paid force')
            states[key] = state
            if len(states) == PAID:
                return states
    raise ValueError('History ended before the budget cutoff')


def audit_plan(case, paid, states, plan, historic):
    from ccore_femm import mask_key

    anchors = set()
    for low, high, limit in [(172, 179, 8), (160, 171, 5), (140, 159, 3)]:
        eligible = [key for key, row in paid.items()
                    if low <= row['iron'] <= high and len(row['actions']) <= HORIZON - 6]
        anchors.update(sorted(eligible, key=lambda key: (-paid[key]['N'], key))[:limit])

    parents = plan['parents']
    check(set(parents) == anchors, 'Missing or extra parent score')
    pool = plan['candidates']
    check(plan['predictions'] == len(pool) + len(parents), 'Prediction count mismatch')
    first_best = {}
    counts = Counter()
    check(len(pool) >= K, 'Not enough distinct candidates')
    for key, record in pool.items():
        check(key not in historic and key not in paid, 'Previously seen proposal')
        parent, suffix = record['parent'], record['suffix']
        check(parent in anchors, 'Invalid or unpaid anchor')
        check(0 < len(suffix) <= min(18, HORIZON - len(paid[parent]['actions'])),
              'Empty or overlong continuation')
        state = states[parent]
        for digit in suffix:
            state = step(state, digit)
        check(state[0].sum() == IRON and mask_key(state[0]) == key, 'Endpoint mismatch')
        check(all(math.isfinite(record[f]) for f in ('score', 'local')), 'Invalid scores')
        local = paid[parent]['N'] + record['score'] - parents[parent]
        check(abs(local - record['local']) < 1e-10, 'Wrong local force correction')
        wave = record['wave']
        check(wave in (1, 2, 3), 'Unknown search wave')
        counts[wave, parent] += 1
        if wave == 1:
            first_best[parent] = max(record['score'], first_best.get(parent, -math.inf))

    expanded = sorted(first_best, key=lambda key: (-first_best[key], key))[:4]
    check(sum(n for (wave, _), n in counts.items() if wave != 3) < K
          or not any(wave == 3 for wave, _ in counts), 'Unexpected fallback search')
    for parent in parents:
        check(counts[1, parent] <= 24 and counts[2, parent] <= 72, 'Wave limit exceeded')
        if counts[2, parent]:
            check(parent in expanded and counts[1, parent] == 24, 'Unqualified expansion')

    expected = {}
    for arm, field in [('direct', 'score'), ('local', 'local')]:
        expected[arm] = sorted(pool, key=lambda key: (-pool[key][field], key))[:K]
    ordered = sorted(pool)
    rng = np.random.default_rng([*case, 51])
    expected['random'] = [ordered[j] for j in rng.choice(len(ordered), size=K, replace=False)]
    check(plan['picks'] == expected, 'Locked choices differ from recomputed ranking or random draw')
    return len(pool)


def main():
    args = arguments()
    historic = set((args.work / 'historic.txt').read_text().splitlines())
    check(bool(historic), 'Historical exclusion list missing')
    total = runs = 0
    for case in cases(args.phase):
        name = tag(*case) + '.json'
        source = args.work / 'fresh' if case[2] == NEW_SEED else args.trial
        paid = load(args.work / 'first' / name)['paid']
        plan = load(args.work / 'plans' / name)
        try:
            states = audit_prefix(load(source / name), paid)
            total += audit_plan(case, paid, states, plan, historic)
        except ValueError as error:
            raise ValueError(f'{name} failed. {error}') from error
        runs += 1
    print(f'Verified {runs} prefixes, {total} candidate paths and {runs * 3} shortlists.')


if __name__ == '__main__':
    main()

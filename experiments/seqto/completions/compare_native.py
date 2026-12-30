"""Compare a native rerun with the frozen experiment, excluding machine timings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from trial import HERE, NEW_SEED, cases, load, tag


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def fingerprints(work, plans_only):
    """Keep order-sensitive sequences as lists. Never inspect outcomes at the plan gate."""
    runs = {}
    for case in cases():
        key = tag(*case)
        name = key + '.json'
        plan = load(work / 'plans' / name)
        plan.pop('seconds')
        paid = load(work / 'first' / name)['paid']
        row = dict(prefix=digest(list(paid.items())), plan=digest(plan),
                   choices=digest(plan['picks']))
        if case[2] == NEW_SEED:
            fresh = load(work / 'fresh' / name)
            row['policy'] = digest([fresh['history'], fresh['events']])
        if not plans_only:
            row['verification'] = digest(load(work / 'verify' / name))
        runs[key] = row
    return runs


def check(work, plans_only):
    expected = load(HERE / 'native_reference.json')
    actual = fingerprints(work, plans_only)
    if set(actual) != set(expected):
        raise ValueError('Unexpected cohort')
    differences = [f'{name} {k}' for name, row in actual.items()
                   for k, value in row.items() if value != expected[name][k]]
    if differences:
        raise ValueError('Native result differs from frozen run: ' + ', '.join(differences))
    print('Matched 30 paid prefixes, three new PPO histories, all plans and all picks.')
    if plans_only:
        return

    def records(path):
        with path.open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if path.name == 'runs.csv':
            for row in rows:
                row.pop('search_elapsed_s')
        return rows

    for name in ('runs', 'summary', 'excitation', 'accounting', 'confirmation',
                 'prediction_errors', 'diversity'):
        reference = HERE / 'results' / (name + '.csv')
        if records(reference) != records(work / 'results' / reference.name):
            raise ValueError(f'Regenerated table mismatch: {name}')
    print('All verified labels and seven result tables matched, excluding elapsed times.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--plans-only', action='store_true')
    args = p.parse_args()
    check(args.work, args.plans_only)

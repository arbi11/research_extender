"""Audit solver ledgers for all arms and report physical work separately."""
import argparse
from pathlib import Path
import json
import math
import csv
from collections import Counter

from trial import cases, tag, load, NEW_SEED, K, PAID


def cache(path, at):
    results = {}
    with path.open() as f:
        for r in map(json.loads, f):
            key, excitation = r['key'].split('@')
            if r['ampere_turns'] != at or float(excitation) != at or 'mock' in r:
                raise ValueError('Wrong excitation or mock record')
            if key in results or not math.isfinite(r['force_N']):
                raise ValueError('Duplicate or invalid solver record')
            results[key] = r['force_N']
    return results


def audit(work, trial):
    accounting = []
    previous = {(r['designer'], int(r['at']), int(r['stream'])): r
                for r in load(trial / 'scores.json') if r['budget'] == 200}
    by_case = {}
    for i, at, stream in cases():
        stem = f's{i}_{at}'
        name = tag(i, at, stream)
        is_new = stream == NEW_SEED
        source = work / 'fresh' if is_new else trial
        record = load(source / (name + '.json'))
        prefix = load(work / 'first' / (name + '.json'))
        data = load(work / 'verify' / (name + '.json'))
        targets, force = data['selected'], data['forces']
        if stem not in by_case:
            existing = cache((work / 'fresh' if i == 2 else trial) / (stem + '.jsonl'), at)
            verified = cache(work / 'verify' / (stem + '.jsonl'), at)
            if any(verified[k] != f for k, f in existing.items()):
                raise ValueError('Old solver answer changed')
            by_case[stem] = existing, verified, set(existing)
        existing, verified, known = by_case[stem]
        seen = list(prefix['paid']) + targets['ppo']
        if seen != [k for k, _ in record['events'][:PAID + K]] or len(set(seen)) != PAID + K:
            raise ValueError('Incorrect PPO reference')
        for k, v in prefix['paid'].items():
            if existing[k] != v['N']:
                raise ValueError('Incorrect paid force')
        if any(verified[k] != value for k, value in force.items()):
            raise ValueError('Incorrect label')
        if not is_new:
            old = previous[f's{i}', at, stream]['ppo_N']
            if max(verified[k] for k in seen) != old:
                raise ValueError('Baseline differs from published result')
        counts = Counter()
        for arm, keys in targets.items():
            counts[arm] = len(set(keys) - known)
            known.update(keys)
        if dict(counts) != data['native']:
            raise ValueError('Native charge mismatch')
        accounting.append(dict(
            designer=f's{i}', at=at, stream=stream,
            new_rollout=record['native'] if is_new else 0,
            new_prefix=prefix['native_prefix'], new_ppo_tail=counts['ppo'],
            new_completions=counts['direct'] + counts['local'] + counts['random'],
            distinct_proposals=len(set(force) - set(targets['ppo'])),
            true_budget_per_arm=len(seen)))
    if any(known != set(verified) for _, verified, known in by_case.values()):
        raise ValueError('Unexplained extra evaluations')
    return accounting


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'trial', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    rows = audit(args.work, args.trial)
    with args.out.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    print('Verified 27 original PPO baselines, three new baselines and every charged result.')

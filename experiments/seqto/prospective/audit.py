"""Independently reconcile private trajectories and candidate choices to the native logs."""
from pathlib import Path
import argparse
import json
import math
from report import ATS, STREAMS, BUDGETS, DESIGNERS, require, render


def load(p):
    return json.loads(p.read_text())


def audit(work, archive, initial):
    scores = {(r['designer'], r['at'], r['stream'], r['budget']): r
              for r in load(work / 'scores.json')}
    counts = []
    for d in DESIGNERS:
        previous = {a: set() for a in ATS}
        with (archive / d / 'plays.jsonl').open() as f:
            for r in map(json.loads, f):
                if r['at'] in previous and r['contestant'] == 'A':
                    previous[r['at']].add(r['actions'])
        for at in ATS:
            case = f'{d}_{at}'
            path = work / (case + '.jsonl')
            original = (initial / path.name).read_bytes()
            with path.open('rb') as f:
                require(f.read(len(original)) == original, 'Original cache changed')
                fresh = [json.loads(line) for line in f]
            with path.open() as f:
                cache = {r['key'].split('@')[0]: r['force_N'] for r in map(json.loads, f)
                         if r['ampere_turns'] == at and 'mock' not in r}
            new_keys = {r['key'].split('@')[0] for r in fresh}
            charged, pools, all_events, prefixes = set(), set(), set(), set()
            n_plays = new_gen = new_verify = new_diagnostic = 0
            for stream in STREAMS:
                stem = case + '_' + str(stream)
                generated = load(work / (stem + '.json'))
                plans = load(work / (stem + '_choices.json'))
                labels = load(work / (stem + '_forces.json'))
                require(generated['greedy_error'] <= .001, 'Greedy mismatch')
                events = generated['events']
                new_gen += generated['native']
                new_verify += labels['native_verified']
                new_diagnostic += labels['native_diagnostic']
                all_events.update(k for k, _ in events)
                n_plays += len(generated['history'])
                prefixes.update(x[0] for x in generated['history'][1:])
                require(all(cache[k] == v for k, v in labels['force'].items()), 'Mislabeled force')
                for budget, plan in zip(BUDGETS, plans, strict=True):
                    row = scores[d, at, stream, budget]
                    target = row['paid']
                    require(target == budget or len(generated['history']) == 300, 'Premature halt')
                    require(plan['budget'] == budget and plan['ppo'] == [k for k, _ in events[:target]],
                            'PPO ledger mismatch')
                    cost = full = 0
                    sub_seen, full_seen = [], []
                    for key, iron in events:
                        require(int(key, 16).bit_count() == iron, 'Iron count mismatch')
                        if iron == 180:
                            full += 1
                            full_seen.append(key)
                            cost += int(full <= 5)
                        else:
                            sub_seen.append(key)
                            cost += 1
                        if cost == target:
                            break
                    require(cost == target and sub_seen == plan['sub'] and full_seen == plan['full'],
                            'Wrong stopping point')
                    require(plan['choices']['arrival'] == full_seen[:5], 'Arrival selection')
                    for arm, chosen in plan['choices'].items():
                        require(set(chosen) <= set(full_seen), 'Invalid shortlist')
                        keys = set(sub_seen + chosen)
                        require(len(keys) == target, 'Duplicate or uncharged solve')
                        require(max(cache[k] for k in keys) == row[arm + '_N'], 'Scoring error')
                        charged.update(keys)
                    require(max(cache[k] for k in plan['ppo']) == row['ppo_N'], 'PPO score')
                    require(max((cache[k] for k in full_seen), default=None) == row['full_oracle_N'],
                            'Ceiling error')
                    charged.update(plan['ppo'])
                    if budget == 200:
                        pools.update(full_seen)
            require(len(fresh) == len(new_keys) == new_gen + new_verify + new_diagnostic,
                    'New solves did not reconcile')
            require(new_keys <= all_events, 'Unexplained native solve')
            require(all(r['ampere_turns'] == at and 'mock' not in r and math.isfinite(r['force_N'])
                        for r in fresh), 'Wrong solver output')
            counts.append(dict(designer=d, at=at, plays_started=n_plays,
                               distinct_stochastic_action_sequences=len(prefixes),
                               unseen_action_sequences=sum(not any(old.startswith(x) for old in previous[at])
                                                           for x in prefixes),
                               distinct_requested_masks=len(all_events), distinct_full=len(pools),
                               native_generation=new_gen, native_verification=new_verify,
                               native_diagnostic_first=new_diagnostic,
                               native_diagnostic_only=len(new_keys - charged),
                               total_native=len(fresh), new_full=len(pools & new_keys)))
    return counts


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('work', 'archive', 'initial', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    rows = audit(args.work, args.archive, args.initial)
    args.out.write_text(render(rows))
    print('All 27 trajectory groups reconciled.', sum(r['total_native'] for r in rows), 'new trial solves.')

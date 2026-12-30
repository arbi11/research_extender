"""Dependence sensitivity of full-graph, one-step navigation.

Equal weighting gives each connected component containing eligible starts
one vote. Leave-one-out summaries retain equal weighting of the remaining
starts. Paired wins use the same starts in each component with a 1e-5 N
tie band. These descriptive ranges are not confidence intervals.
"""
import argparse
import csv
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean

METHODS = ('mask_ridge', 'mask_kernel', 'random_chord', 'random_log',
           'random_transport', 'jepa_chord', 'jepa_log', 'jepa_transport')
TOL = 1e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def components(choices):
    masks = {int(r['call']): int(r['key'], 16) for r in choices}
    require(len(choices) == len(masks) == len(set(masks.values())) == 200 and
            all(k.bit_count() == 180 for k in masks.values()), 'Invalid masks')
    adj = {k: set() for k in masks}
    for i, j in combinations(masks, 2):
        if (masks[i] ^ masks[j]).bit_count() == 2:
            adj[i].add(j)
            adj[j].add(i)
    starts = {i for i in adj if len(adj[i]) >= 2}
    seen, blocks = set(), []
    for start in sorted(starts):
        if start in seen:
            continue
        block, stack = set(), [start]
        while stack:
            u = stack.pop()
            if u not in block:
                block.add(u)
                stack.extend(adj[u] - block)
        seen.update(block)
        blocks.append(block & starts)
    require(len(starts) == 90 and len(blocks) == 13, 'Unexpected graph')
    return adj, starts, blocks


def analyze(choices, details):
    adj, starts, blocks = components(choices)
    values = {m: {} for m in METHODS}
    for row in details:
        m = row['method']
        if row['graph'] != 'full' or m not in values:
            continue
        s, path = int(row['start']), list(map(int, row['path'].split()))
        require(s in starts and s not in values[m] and len(adj[s]) == int(row['degree']),
                'Incorrect start or degree')
        require(1 <= len(path) <= 4 and path[0] == s and len(set(path)) == len(path)
                and all(j in adj[i] for i, j in zip(path, path[1:])), 'Illegal path')
        gain = float(row['gain1_N'])
        require(isfinite(gain) and (len(path) > 1 or gain == 0), 'Invalid gain')
        values[m][s] = gain
    require(all(set(v) == starts for v in values.values()), 'Incomplete decisions')
    results = []
    for method, v in values.items():
        omitted = [mean(v[i] for i in starts - b) for b in blocks]
        out = dict(method=method, starts=len(starts), components=len(blocks),
                   start_mean_N=mean(v.values()),
                   component_mean_N=mean(mean(v[i] for i in b) for b in blocks),
                   omit_min_N=min(omitted), omit_max_N=max(omitted))
        for ref in ('mask_ridge', 'jepa_chord'):
            diff = {i: v[i] - values[ref][i] for i in starts}
            deltas = [mean(diff[i] for i in b) for b in blocks]
            rest = [mean(diff[i] for i in starts - b) for b in blocks]
            out[ref + '_blocks_beaten'] = sum(d > TOL for d in deltas)
            out[ref + '_blocks_tied'] = sum(abs(d) <= TOL for d in deltas)
            out[ref + '_omit_diff_min_N'] = min(rest)
            out[ref + '_omit_diff_max_N'] = max(rest)
        results.append(out)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('choices', 'details', 'out'):
        p.add_argument('--' + flag, type=Path, required=True)
    args = p.parse_args()
    with args.choices.open() as c, args.details.open() as d:
        rows = analyze(list(csv.DictReader(c)), csv.DictReader(d))
    with args.out.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

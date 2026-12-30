"""Independently replay Experiment 11 from the historical ledgers and edge scores.

Only the Python standard library is required. Rebuild all candidate exchanges
from the occupied coordinates, including candidates with nonpositive scores.
The output is an aggregate table. Mask keys remain private.
"""
import argparse
import csv
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean


FILES = {'starts': 5, 'wave1': 95, 'wave2': 95, 'nine': 200, 'ten': 200}
FAMILIES = 'ABCDE'
METHODS = ('raw', 'jepa', 'field', 'joint', 'force_only', 'hybrid', 'direct')
PRESCRIBED = {(14, 8), (8, 23)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def occupied(key):
    buf = bytes.fromhex(key)
    require(len(buf) == 79 and buf.hex() == key and not buf[-1] & 3, 'Invalid mask encoding')
    sites = {divmod(i, 35) for i in range(630) if buf[i // 8] & (128 >> (i % 8))}
    require(len(sites) == 180, 'Incorrect iron budget')
    require(all(r < 15 and 5 <= c <= 25 and not (r < 9 and 11 <= c <= 13)
                for r, c in sites), 'Iron outside design window')
    return sites


def ledgers(data):
    force = {family: {} for family in FAMILIES}
    sites = {}
    for name, size in FILES.items():
        with (data / (name + '.csv')).open(newline='') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == size, 'Unexpected row count in ' + name)
        for r in rows:
            key, group, value = r['key'], r['group'], float(r['force_N'])
            require(key not in sites, 'Duplicate historical mask')
            require(group in {'1', '2', '3', '4', '5'}, 'Invalid family code')
            require(isfinite(value) and value > 0, 'Invalid force')
            sites[key] = occupied(key)
            force[FAMILIES[int(group) - 1]][key] = value
    return force, sites


def scored_graph(file, nodes, sites):
    # All masks have the same area, so two changed cells imply one relocation.
    expected = {(a, b) for a, b in combinations(sorted(nodes), 2)
                if len(sites[a] ^ sites[b]) == 2}
    neighbors = {key: {} for key in nodes}
    with file.open(newline='') as f:
        reader = csv.DictReader(f)
        require(all((reader.fieldnames or []).count(c) == 1
                    for c in ('source', 'target', *METHODS)), 'Missing or duplicate score columns')
        for r in reader:
            a, b = r['source'], r['target']
            edge = tuple(sorted((a, b)))
            require(edge in expected, 'Unexpected or repeated edge in ' + file.name)
            expected.remove(edge)
            scores = {m: float(r[m]) for m in METHODS}
            require(all(map(isfinite, scores.values())), 'Invalid score')
            neighbors[a][b] = scores
            neighbors[b][a] = {m: -v for m, v in scores.items()}
    require(not expected, f'{len(expected)} missing edges in {file.name}')
    return neighbors


def replay(neighbors, sites, values, other):
    gains = {m: [] for m in (*METHODS, 'oracle')}
    for start, candidates in neighbors.items():
        options = sorted(k for k in candidates
                         if not other or (sites[start] ^ sites[k]) != PRESCRIBED)
        if len(options) < 2:
            continue
        baseline = values[start]
        for method in METHODS:
            # max keeps the first target in lexicographic order on exact ties.
            best = max(options, key=lambda k: candidates[k][method])
            choice = best if candidates[best][method] > 0 else start
            gains[method].append(values[choice] - baseline)
        gains['oracle'].append(max(values[k] for k in [start, *options]) - baseline)
    require(gains['oracle'], 'No eligible starts')
    return gains


def audit(data, scores):
    force, sites = ledgers(data)
    rows = []
    for family in FAMILIES:
        values = force[family]
        neighbors = scored_graph(scores / (family + '.csv'), values, sites)
        for graph in ('full', 'other'):
            gains = replay(neighbors, sites, values, graph == 'other')
            for method, changes in gains.items():
                rows.append(dict(graph=graph, family=family, method=method,
                                 n=len(changes), gain_N=mean(changes)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'scores', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data, args.scores)
    with args.out.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(result)

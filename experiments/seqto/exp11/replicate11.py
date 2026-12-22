"""Independent NumPy replication of the source-context comparison.

Rebuild the five folds from ledger lineage, derive edits from changed bits,
solve normal equations and compare every replay against the recorded choices.
No fitted objects or code from the main pipeline are required.
"""
import argparse
from base64 import b64decode
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean
from struct import unpack
import numpy as np


METHODS = ('raw', 'patch', 'source_B', 'patch_B')
FAMILIES = 'ABCDE'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def inputs(root):
    values, groups, parents = {}, {}, {}
    for name in ('starts', 'wave1', 'wave2', 'nine', 'ten'):
        for row in read(root / (name + '.csv')):
            k = int(row['key'], 16)
            check(k not in values and k.bit_count() == 180 and k % 4 == 0, 'Invalid mask')
            values[k] = row
            groups[k] = int(row['group'])
            if name in ('starts', 'wave1'):
                parents[row['call']] = k
    check(len(values) == 595, 'Unexpected cohort size')
    forbidden = defaultdict(set)
    for name in ('wave1_pool', 'wave2_pool'):
        for row in read(root / (name + '.csv')):
            forbidden[int(row['group'])].update((parents[row['parent']], int(row['key'], 16)))
    return values, groups, forbidden


def directed(keys):
    # Both directions are needed because the two starting fields differ.
    return sorted((a, b) for x, y in combinations(keys, 2) if (x ^ y).bit_count() == 2
                  for a, b in ((x, y), (y, x)))


def state(key, record):
    geometry = np.array(list(format(key, '0632b')[:630]), dtype=float).reshape(18, 35)
    field = np.array(unpack('<630e', b64decode(record['flux16'], validate=True))) * 2.
    check(np.all((0 <= field) & (field <= 2)), 'Invalid archived field')
    return np.pad(np.stack((geometry, field.reshape(18, 35)**2)), ((0, 0), (1, 1), (1, 1)))


def features(keys, records):
    links = directed(keys)
    cache = {k: state(k, records[k]) for k in keys}
    raw = np.zeros((len(links), 630))
    blocks = np.empty((len(links), 2, 2, 3, 3))
    for i, (a, b) in enumerate(links):
        # The target contributes the locations of the two changed bits only.
        donor, recipient = 632 - (a & ~b).bit_length(), 632 - (b & ~a).bit_length()
        raw[i, donor], raw[i, recipient] = -1, 1
        source = cache[a]
        for j, position in enumerate((donor, recipient)):
            r, c = divmod(position, 35)
            blocks[i, :, j] = source[:, r:r+3, c:c+3]
    return links, raw, [blocks[:, block].reshape(-1, 18) for block in (0, 1)]


def fit_predict(train, test, records):
    e, x, contexts = features(train, records)
    h, q, queries = features(test, records)
    y = np.array([float(records[b]['force_N']) - float(records[a]['force_N']) for a, b in e])
    # Eliminate inactive columns. Ridge assigns them exactly zero weight.
    active = x.any(axis=0)
    blocks = [(x[:, active], q[:, active])]
    for z, u in zip(contexts, queries):
        mu = z.mean(axis=0)
        scale = (2. / z.var(axis=0).sum())**.5
        blocks.append(((z-mu)*scale, (u-mu)*scale))
    for v, _ in blocks:
        check(abs(np.sum(v*v)/len(v) - 2.) < 1e-10, 'Training scale')
        check(np.abs(v.mean(axis=0)).max() < 1e-10, 'Training centering')
    predictions = {}
    for method, axes in zip(METHODS, [(0,), (0, 1), (0, 2), (0, 1, 2)]):
        X = np.column_stack([blocks[j][0] for j in axes])
        Q = np.column_stack([blocks[j][1] for j in axes])
        lam = .01 * np.sum(X*X) / 64.
        beta = np.linalg.solve(X.T @ X + lam*np.eye(X.shape[1]), X.T @ y)
        predictions[method] = dict(zip(h, Q @ beta))
    return h, predictions


def replay(edges, predictions, graph):
    choices = defaultdict(list)
    familiar = (1 << (631-14*35-8)) | (1 << (631-8*35-23))
    for a, b in edges:
        if graph == 'full' or a ^ b != familiar:
            choices[a].append(b)
    decisions = {}
    for method, scores in predictions.items():
        for a, options in choices.items():
            if len(options) >= 2:
                best = min(options, key=lambda b: (-scores[a,b], b))
                decisions[method, a] = best if scores[a,best] > 0 else a
    return choices, decisions


def verify(data, detail, summary=None):
    records, groups, forbidden = inputs(data)
    expected = {}
    for r in read(detail):
        idx = (r['family'], r['graph'], r['method'], int(r['source'], 16))
        check(idx not in expected, 'Duplicate recorded choice')
        expected[idx] = (int(r['target'], 16), float(r['gain_N']))
    totals = defaultdict(list)
    details = defaultdict(int)
    for g, family in enumerate(FAMILIES, 1):
        test = sorted(k for k in records if groups[k] == g)
        train = sorted(k for k in records if groups[k] != g and k not in forbidden[g]
                       and all((k ^ x).bit_count() >= 4 for x in test))
        links, scores = fit_predict(train, test, records)
        for graph in ('full', 'other'):
            choices, selected = replay(links, scores, graph)
            # Only now use the held-out force labels to assess the frozen decisions.
            y = {k: float(records[k]['force_N']) for k in test}
            for (method, a), b in selected.items():
                key = family, graph, method
                target, gain = expected.pop((*key, a))
                check(b == target, f'Changed target in {key}')
                check(abs((y[b]-y[a])-gain) < 1e-12, f'Changed gain in {key}')
                totals[key].append(y[b]-y[a])
                details[graph, method] += 1
            for method in METHODS:
                direction = [bool(np.sign(scores[method][a,b]) == np.sign(y[b] - y[a]))
                             for a in choices for b in choices[a]]
                details[family,graph,method] = (len(direction), mean(map(int, direction)))
    check(not expected, 'Extra decisions in detail file')
    if summary is not None:
        rows = {key: (len(gains), mean(gains), *details[key]) for key, gains in totals.items()}
        for graph in ('full', 'other'):
            for method in METHODS:
                n, gain, count, acc = zip(*(rows[g, graph, method] for g in FAMILIES))
                rows['equal_family',graph,method] = sum(n), mean(gain), sum(count), mean(acc)
        for r in read(summary):
            key = r['family'], r['graph'], r['method']
            n, gain, count, accuracy = rows.pop(key)
            check(int(r['n']) == n, f'Start count in {key}')
            check(abs(float(r['gain_N'])-gain) < 1e-12, f'Mean in {key}')
            check(int(r['directed']) == count, f'Edge count in {key}')
            check(abs(float(r['sign_acc'])-accuracy) < 1e-12, f'Accuracy in {key}')
        check(not rows, 'Incomplete summary')
    for graph in ('full', 'other'):
        for method in METHODS:
            gain = mean(mean(totals[f,graph,method]) for f in FAMILIES)
            print(graph, method, details[graph,method], 'choices verified, equal-family mean', gain)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--detail', type=Path, required=True)
    p.add_argument('--summary', type=Path, help='Optional direction.csv to check family summaries')
    verify(**vars(p.parse_args()))

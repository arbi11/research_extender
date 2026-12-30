"""Independent stage costs for the 625 AT refinement trial. All masks are private."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SIZES = {0: 10, 1: 100, 2: 90}
RECORD = 73.73560229915084
TOL = 1e-5
EXTRA = 'a5ce90f7b33f386d995e5d405ef23945698b82900520edf255e26517eee43441'


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def setup():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--stage', type=int, choices=[0, 1, 2, 3], required=True)
    p.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    p.add_argument('--port', type=int, default=49610)
    a = p.parse_args()
    a.inputs, a.work = a.inputs.resolve(), a.work.resolve()
    a.book = a.inputs / 'book'
    a.assets = a.inputs / 'assets'
    c5 = a.book / 'C5'
    sys.path[:0] = list(map(str, [c5 / 'thesis_redo', c5, a.book / 'vendor/pyfemm-qt', a.assets]))
    os.environ['FEMM_DIR'] = str(a.book / '_toolchain/femm-qt/linux-x86_64')
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    manifest = json.loads((HERE.parent / 'completions/kit_files.json').read_text())
    for name, h in manifest.items():
        if name.startswith(('book/', 'assets/')) or name in ('historic.txt', 'seed/s2_625.jsonl'):
            check(digest(a.inputs / name) == h, 'Input mismatch '+name)
    check(digest(a.work / 'extra.txt') == EXTRA, 'Changed supplemental exclusions')
    return a


def exclusions(a):
    return set((a.inputs / 'historic.txt').read_text().splitlines()) | set((a.work / 'extra.txt').read_text().splitlines())


def replay(row):
    from ccore_femm import mask_key
    from seqto_v3 import apply_move, start_layout, START_POS, START_PREV
    m, pos, prev = start_layout(), START_POS, START_PREV
    check(len(row['actions']) <= 75, 'Path too long')
    for x in row['actions']:
        check(x in '01234567', 'Unknown action')
        m, pos, ok, _ = apply_move(m, pos, prev, int(x))
        check(ok and int(m.sum()) <= 180, 'Infeasible move')
        prev = int(x)
    check(mask_key(m) == row['key'], 'Path mismatch')
    check(len(row['actions']) == 75 or m.sum()==180 or not any(
          ok and n.sum() <= 180 for n, _, ok, _ in
          (apply_move(m,pos,prev,i) for i in range(8))), 'Early ending')


def key(row):
    return int(row['key'], 16)


def completed(a, stop):
    rows = []
    for i in range(stop):
        choices = read(a.work / f'picks{i}.csv')
        labels = read(a.work / f'labels{i}.csv')
        check(len(choices) == len(labels) == SIZES[i], 'Charge count')
        for choice, label in zip(choices, labels):
            check(label['key'] == choice['key'] and math.isfinite(float(label['N'])), 'Label mismatch')
            rows.append(dict(choice, N=float(label['N'])))
    check(len(rows) == len({key(r) for r in rows}), 'Duplicate charge')
    return rows


def winner(rows):
    return max((r for r in rows if key(r).bit_count()==180), key=lambda r:r['N'])


def e_distance(x, y):
    return (x ^ y).bit_count() // 2

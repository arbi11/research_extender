"""Verify Experiment 14 masks, charges, native answers and repetitions offline.

The matched edit checks operate on sets of (row, column) coordinates, separately
from the integer bit operations that generated the selections. No FEMM analyses.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from frame14 import setup, check, read, write, replay
from search12 import decode
from solve7 import model, check_saved, cells
from fields9 import solutions
from verify9 import mesh_parts, RECORD, TOL
from verify13 import MESH

COHORTS = ('local_row', 'local_column', 'family_row', 'family_column')
METHODS = ('notch_A', 'cavity_A', 'notch_B', 'cavity_B')


def neighbors(pos):
    i, j = pos
    return {(x, y) for x in range(i-1, i+2) for y in range(j-1, j+2)} - {pos}


def matched(picks):
    """Verify the 28 parents and their 112 distinct, fully crossed children."""
    check(len(picks) == 140 and len({p['key'] for p in picks}) == 140, 'Matched sample size')
    starts = []
    for j, parent in enumerate(picks[:28]):
        label = COHORTS[j//7]
        src = cells(parent['key'])
        check(int(parent['call']) == j+1 and int(parent['group']) == 1
              and parent['method'] == 'parent' and int(parent['parent']) == 0
              and parent['cohort'] == label and len(src) == 180, f'Parent {j+1}')
        check(all(len(src - other) >= 3 for other in starts), 'Starts too close')
        starts.append(src)
        donors, recipients = [], []
        for k, expected in enumerate(METHODS):
            i = 28 + 4*j + k
            child = picks[i]
            check(int(child['call']) == i+1 and int(child['parent']) == j+1
                  and int(child['group']) == 2 and child['method'] == expected
                  and child['cohort'] == label, f'Child {i+1}')
            dst = cells(child['key'])
            check(len(src-dst) == len(dst-src) == 1, f'Expected one relocation at {i+1}')
            donor, = src - dst
            recipient, = dst - src
            missing = neighbors(recipient) - src
            if expected.startswith('cavity'):
                check(not missing, f'Non-enclosed cavity at {i+1}')
            else:
                check(len(missing) == 1, f'Notch occupancy at {i+1}')
                (x, y), = missing
                offset = (abs(x-recipient[0]), abs(y-recipient[1]))
                axis = (1, 0) if label.endswith('_row') else (0, 1)
                check(offset == axis, f'Notch axis at {i+1}')
            donors.append(donor)
            recipients.append(recipient)
        a, b = donors[0], donors[2]
        n, c = recipients[:2]
        check(donors == [a, a, b, b] and a != b and b not in neighbors(a),
              f'Donors at parent {j+1}')
        check(recipients == [n, c, n, c] and c != n
              and not {a, b} & (neighbors(n) | neighbors(c)), f'Recipients at parent {j+1}')


def verify(a):
    """Return a geometry-free call ledger from a completed private archive."""
    _, blocked, anchor = setup(a)
    work = a.work
    picks, labels = read(work/'choices.csv'), read(work/'paired.csv')
    root = work/'paired'
    check(len(picks) == len(labels) == 200, 'Expected 200 calls')
    for name in ('charge.json', 'result.json'):
        check(set(work.rglob(name)) == {root/f'{i:03d}'/name for i in range(1, 201)},
              'Missing or extra ' + name)
    fresh = {r['key'] for r in picks[:196]}
    check(len(fresh) == 196 and not fresh & blocked, 'Duplicate or historical discovery')
    matched(picks[:140])
    old = cells(anchor['key'])
    pool = {r['key'] for phase in ('wave1', 'wave2') for r in read(a.prior/(phase+'_pool.csv'))}
    for p in picks[:28]:
        d = len(old - cells(p['key']))
        if p['cohort'].startswith('family'):
            check(d >= 4 and p['key'] in pool, 'Wrong family source')
        else:
            check(d <= 5, 'Wrong local distance')
    template = (a.prior/'native3/1/design.fem').read_text()
    data = solutions(work) if (work/'fields').is_dir() else (
        (i, (root/f'{i:03d}/design.ans').read_bytes()) for i in range(1, 201))
    previous, ledger = [anchor], []
    for i, (p, row) in enumerate(zip(picks, labels), 1):
        folder = root/f'{i:03d}'
        path = folder/'design.fem'
        stage = 1 if i <= 28 else 2 if i <= 140 else 3 if i <= 196 else 5
        parent = int(p['parent'])
        check(i == int(p['call']) and stage == int(p['group']) and 0 <= parent < i,
              f'Call order at {i}')
        if stage == 3:
            check(parent == 0, 'Peak-search parent')
        replay(p)
        model(path, p['key'])
        request = dict(call=i, group=stage, key=p['key'],
                       model=check_saved(path, template, p['key'], 0.5))
        check(json.loads((folder/'charge.json').read_text()) == request, f'Charge {i}')
        raw = json.loads((folder/'result.json').read_text())
        check(all(raw[k] == v for k, v in request.items()) and
              {k:str(v) for k,v in raw.items()} == row, f'Ledger mismatch at {i}')
        idx, ans = next(data)
        check(idx == i and sha256(ans).hexdigest() == row['solution'], f'Answer hash at {i}')
        check(mesh_parts(ans, path.read_bytes()) == MESH, f'Unexpected mesh at {i}')
        field, force = decode(row), raw['force_N']
        check(len(field) == 630 and all(0 <= x <= 2 for x in field) and max(field) > 0
              and math.isfinite(force) and force > 0, f'Invalid field or force at {i}')
        if stage == 5:
            leaders = sorted(range(1, 197), key=lambda k: (-previous[k]['force_N'], k))[:3]
            check(parent == ([0]+leaders)[i-197], f'Wrong repeat target at {i}')
            src = previous[parent]
            check(raw['key'] == src['key'] and abs(force - src['force_N']) <= TOL
                  and raw['flux16'] == src['flux16'], f'Unconfirmed result at {i}')
            if parent:
                check(all(raw[k] == src[k] for k in ('model', 'solution')),
                      f'Nonidentical native repeat at {i}')
        previous.append(raw)
        ledger.append(dict(call=i, stage=stage, method=p['method'], parent=parent,
                           cohort=p['cohort'], steps=len(p['actions']),
                           from_record=len(old - cells(p['key'])),
                           model_delta_N=p['mean_N'], model_sd_N=p['sd_N'],
                           force_N=force, delta_record_N=force-RECORD))
    check(next(data, None) is None, 'Extra solution')
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','inputs','work','out'):
        parser.add_argument('--'+name, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    calls = verify(args)
    write(args.out, calls)
    print('Verified 200 charges, native results, meshes, paths and all four confirmations.')

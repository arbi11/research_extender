"""Experiment 8 FEMM 5 measurement, one new session per 625 AT call.

The caller supplies ordered (call, group, mask) triples. Keep the output
private. A charge is written before analysis. A charged call with no result
stops the phase and is never automatically retried.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp7'))
from solve7 import MODELS, check_saved, layout, model
from study import check, digest, read, write


def _inputs(inputs, prior):
    manifest = json.loads((HERE.parent / 'completions/kit_files.json').read_text())
    for name, sha in manifest.items():
        check(digest(inputs / name) == sha, 'Kit mismatch ' + name)
    path = prior / 'native3/1/design.fem'
    check(digest(path) == MODELS[1], 'Wrong reference model')
    return path.read_text()


def _open(femm, port):
    # A call owns a disjoint sequence of possible ports. Skip busy ones
    # before launch. Never use an already running solver.
    for candidate in range(port, 65536, 200):
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', candidate))
            except OSError:
                continue
        session = femm.FemmSession(port=candidate, headless=True)
        if session._proc is not None:
            return session
        session._sock.close()
    raise RuntimeError('No idle port available for this call')


def _field(session):
    """Sample the 18 x 35 centers, matching ccore_femm._solve_once."""
    import numpy as np
    from ccore_femm import flux_to_b64
    grid = np.zeros((18, 35), dtype=np.float32)
    for i in range(18):
        for j in range(35):
            bx, by = session.mo_getb(i + 0.5, j + 0.5)
            grid[i, j] = float(np.hypot(bx, by))
    check(np.isfinite(grid).all() and grid.max() > 0, 'Invalid field')
    return flux_to_b64(np.clip(grid / 2.0, 0.0, 1.0).astype(np.float32))


def _one(args):
    inputs, root, template, port, task = args
    idx, group, key = task
    folder = root / f'{idx:03d}'
    folder.mkdir(exist_ok=True, mode=0o700)
    path = folder / 'design.fem'
    answer = folder / 'design.ans'
    charge = folder / 'charge.json'
    result = folder / 'result.json'
    if charge.exists():
        check(result.is_file(), f'Incomplete charged call {idx}. Do not retry.')
        stamp = check_saved(path, template, key, 0.5)
        paid = dict(call=idx, group=group, key=key, model=stamp)
        row = json.loads(result.read_text())
        check(json.loads(charge.read_text()) == paid and
              all(row[k] == v for k, v in paid.items()) and digest(answer) == row['solution']
              and math.isfinite(row['force_N']) and row['force_N'] > 0 and len(row['flux16']) == 1680,
              'Inconsistent saved result')
        return row
    check(not result.exists() and not answer.exists(), 'Orphaned result')
    path.write_text(layout(template, key, 0.5))
    model(path, key)
    stamp = digest(path)
    c5 = inputs / 'book/C5'
    vendor = inputs / 'book/vendor/pyfemm-qt'
    sys.path[:0] = [str(vendor), str(c5 / 'thesis_redo'), str(c5)]
    os.environ['FEMM_DIR'] = str(inputs / 'book/_toolchain/femm-qt/linux-x86_64')
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import femm
    check(Path(femm.__file__).resolve() == (vendor / 'femm.py').resolve(), 'Wrong FEMM client')
    session = _open(femm, port + idx - 1)
    process = session._proc
    try:
        session.opendocument(str(path))
        with charge.open('x') as f:
            json.dump(dict(call=idx, group=group, key=key, model=stamp), f)
        start = time.monotonic()
        session.mi_analyse(0)
        session.mi_loadsolution()
        session.mo_groupselectblock(5)
        integral = session.mo_blockintegral(19)
        force = -float(integral[0] if isinstance(integral, (list, tuple)) else integral)
        check(math.isfinite(force) and force > 0, 'Invalid force')
        session.mo_clearblock()
        field = _field(session)
        session.mo_close()
        seconds = round(time.monotonic() - start, 3)
    finally:
        session.close()
        process.wait(timeout=20)
    check(check_saved(path, template, key, 0.5) == stamp, 'Model changed')
    model(path, key)
    row = dict(call=idx, group=group, key=key, force_N=force, model=stamp,
               solution=digest(answer), seconds=seconds, flux16=field)
    with result.open('x') as f:
        json.dump(row, f)
    print('Call', idx, 'group', group, 'force', force, flush=True)
    return row


def measure(inputs, prior, work, phase, tasks, workers=8, port=50100):
    """Run the ordered phase and return row dictionaries in selection order."""
    inputs, prior, work = (Path(x).resolve() for x in (inputs, prior, work))
    check(phase and phase[0].isalpha() and all(c.isalnum() or c in '_-' for c in phase),
          'Invalid phase name')
    tasks = [tuple(t) for t in tasks]
    numbers = {idx for idx, _, _ in tasks}
    check(tasks and len(tasks) == len(numbers) and 1 <= workers <= 8 and
          1024 <= port <= 65336, 'Bad phase, worker or port settings')
    template = _inputs(inputs, prior)
    root = work / phase
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    for idx, group, key in tasks:
        check(type(idx) is int and 1 <= idx <= 200 and type(group) is int and
              1 <= group <= 5, 'Invalid call or group')
        layout(template, key, 0.5)
    for p in work.glob('*/[0-9][0-9][0-9]/charge.json'):
        same = p.parent.parent == root
        check((int(p.parent.name) in numbers) == same, 'Call number or phase reused')
    args = [(inputs, root, template, port, t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        rows = list(pool.map(_one, args))
    check([(r['call'], r['group'], r['key']) for r in rows] == tasks, 'Order changed')
    ledger = work / (phase + '.csv')
    if ledger.exists():
        check(read(ledger) == [{k: str(v) for k, v in r.items()} for r in rows], 'Existing ledger changed')
    else:
        write(ledger, rows)
    return rows

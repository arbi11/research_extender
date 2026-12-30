"""Read Bx, By in tesla from previously solved C-core answers. No new analyses.

Only disposable copies of the original .fem and .ans enter the postprocessor.
A three-digit filename is the call number within one work directory. Array
indices [i,j,:] correspond to x=i+0.5 mm, y=j+0.5 mm and components (Bx,By).
"""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'exp12'))
from readback12 import records, _open, check, digest, CALLS


def _verify(field, i, row):
    check(field.shape == (18, 35, 2) and field.dtype == np.float64 and
          np.isfinite(field).all(), f'Invalid field at {i}')
    # Follow the book's order of casts, clipping and half-precision quantization.
    magnitude = np.hypot(field[..., 0], field[..., 1]).astype(np.float32)
    packed = np.clip(magnitude / 2.0, 0.0, 1.0).astype('<f2').tobytes()
    check(packed == base64.b64decode(row['flux16'], validate=True),
          f'Center field mismatch at {i}')


def _read(inputs, folder, i, row):
    vendor = inputs / 'book/vendor/pyfemm-qt'
    sys.path.insert(0, str(vendor))
    os.environ['FEMM_DIR'] = str(inputs / 'book/_toolchain/femm-qt/linux-x86_64')
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import femm
    check(Path(femm.__file__).resolve() == (vendor/'femm.py').resolve(), 'Wrong FEMM client')
    model, answer = folder/'design.fem', folder/'design.ans'
    session = _open(femm, 55700 + i - 1)
    proc = session._proc
    try:
        session.opendocument(str(model))
        session.mi_loadsolution()
        session.mo_groupselectblock(5)
        result = session.mo_blockintegral(19)
        force = -float(result[0] if isinstance(result, (list, tuple)) else result)
        session.mo_clearblock()
        check(math.isfinite(force) and force == row['force_N'], f'Force mismatch at {i}')
        field = np.empty((18, 35, 2), dtype=np.float64)
        for x in range(18):
            for y in range(35):
                field[x, y] = session.mo_getb(x + .5, y + .5)
        session.mo_close()
    finally:
        session.close()
        proc.wait(timeout=20)
    check(digest(model) == row['model'] and digest(answer) == row['solution'],
          f'Native files changed at {i}')
    _verify(field, i, row)
    return field


def _stamp(row, path):
    return dict(call=row['call'], model=row['model'], solution=row['solution'],
                force_N=row['force_N'], bxby_sha256=digest(path), centers=630)


def extract(inputs: Path, work: Path, out: Path, ids: list[int], workers: int = 4):
    """Extract selected calls, rechecking provenance and values for cached calls."""
    inputs, work, out = (Path(p).resolve() for p in (inputs, work, out))
    calls = sorted(ids)
    check(calls and len(calls) == len(set(calls)) and
          all(type(i) is int and i in CALLS for i in calls), 'Invalid call list')
    check(1 <= workers <= 8 and out != work and not out.is_relative_to(inputs)
          and all(not out.is_relative_to(work/f) for f in ('paired','fields')),
          'Invalid workers or destination')
    for name, stamp in json.loads((HERE.parent/'completions/kit_files.json').read_text()).items():
        if name.startswith('book/'):
            check(digest(inputs/name) == stamp, 'Kit mismatch '+name)
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    pending, seen = {}, []
    workers = min(workers, len(calls))

    def collect():
        for task in wait(pending, return_when=FIRST_COMPLETED).done:
            field = task.result()
            folder, row, path, stamp = pending.pop(task)
            np.save(folder/path.name, field, allow_pickle=False)
            (folder/stamp.name).write_text(json.dumps(_stamp(row, folder/path.name))+'\n')
            (folder/path.name).replace(path)
            (folder/stamp.name).replace(stamp)
            for name in ('design.fem', 'design.ans'):
                (folder/name).unlink()

    # records validates the model, answer and header, even when reusing .npy.
    with TemporaryDirectory(dir=out) as tmp, ProcessPoolExecutor(workers) as pool:
        for i, model, answer, row in records(work, calls):
            seen.append(i)
            path, stamp = out/f'{i:03d}.npy', out/f'{i:03d}.json'
            if stamp.exists():
                check(json.loads(stamp.read_text()) == _stamp(row, path), f'Cache mismatch at {i}')
                _verify(np.load(path, allow_pickle=False), i, row)
                continue
            check(not path.exists(), f'Unverified cache file at {i}')
            folder = Path(tmp)/f'{i:03d}'
            folder.mkdir()
            (folder/'design.fem').write_bytes(model)
            (folder/'design.ans').write_bytes(answer)
            pending[pool.submit(_read, inputs, folder, i, row)] = folder, row, path, stamp
            if len(pending) >= 2*workers:
                collect()
        while pending:
            collect()
    check(seen == calls, 'Missing or reordered solution')
    print(f'Verified {len(calls)} forces and {630*len(calls)} B magnitudes in {out}. Zero new solves.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'work', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--call', type=int, action='append', help='Repeat for a subset. Default all 200')
    a = parser.parse_args()
    extract(a.inputs, a.work, a.out, a.call or list(CALLS), a.workers)

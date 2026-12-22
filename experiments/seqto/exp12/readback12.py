"""Reopen stored FEMM solutions, integrate armature force and resample 630 centers.

This uses the original FEMM postprocessor. It runs no magnetic analyses.
By default verify all 200 calls, using native answers when present or the
lossless fields/ archive. Use --call N for an individual completed call.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / f'exp{i}') for i in (8, 9)]
from solver8 import _field, _open, check, digest, write
from fields9 import CALLS, HEADER, sha, solutions


def inspect_one(args):
    inputs, folder, i, expected_force, expected_field, model_hash, answer_hash = args
    vendor = inputs / 'book/vendor/pyfemm-qt'
    c5 = inputs / 'book/C5'
    sys.path[:0] = [str(vendor), str(c5/'thesis_redo'), str(c5)]
    os.environ['FEMM_DIR'] = str(inputs / 'book/_toolchain/femm-qt/linux-x86_64')
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import femm
    check(Path(femm.__file__).resolve() == (vendor/'femm.py').resolve(), 'Wrong FEMM client')
    model, answer = folder/'design.fem', folder/'design.ans'
    session = _open(femm, 54500 + i - 1)
    process = session._proc
    try:
        session.opendocument(str(model))
        session.mi_loadsolution()
        session.mo_groupselectblock(5)
        result = session.mo_blockintegral(19)
        force = -float(result[0] if isinstance(result, (list, tuple)) else result)
        session.mo_clearblock()
        field = _field(session)
        session.mo_close()
    finally:
        session.close()
        process.wait(timeout=20)
    check(digest(model) == model_hash and digest(answer) == answer_hash, f'Copy changed at {i}')
    check(math.isfinite(force) and force > 0, f'Invalid force at {i}')
    return dict(call=i, force_N=force, delta_N=force-expected_force, field_exact=field==expected_field)


def records(work, calls):
    """Require the stored answers to match their per-call solution hashes."""
    folders = {}
    for i in calls:
        wave = (i-1)//49 + 1
        choices = [work/root/f'{i:03d}' for root in ('paired', f'wave{wave}')]
        matches = [p for p in choices if (p/'result.json').is_file()]
        check(len(matches) == 1, f'Missing or duplicate result at {i}')
        folders[i] = matches[0]
    packed = any(not (f/'design.ans').is_file() for f in folders.values())
    if packed:
        answers = ((i,data) for i,data in solutions(work) if i in folders)
    else:
        answers = ((i,(folder/'design.ans').read_bytes()) for i,folder in folders.items())
    for i, data in answers:
        folder = folders[i]
        row = json.loads((folder/'result.json').read_text())
        model = (folder/'design.fem').read_bytes()
        check(row['call']==i and sha(model)==row['model'] and sha(data)==row['solution']
              and data.startswith(model+HEADER), f'Unmatched solution at {i}')
        yield i, model, data, row


def audit(a):
    os.umask(0o077)
    for name, stamp in json.loads((HERE.parent/'completions/kit_files.json').read_text()).items():
        if name.startswith('book/'):
            check(digest(a.inputs/name)==stamp, 'Kit mismatch '+name)
    check(all(not a.out.is_relative_to(p) for p in (a.work,a.inputs)), 'Use a separate output directory')
    a.out.mkdir(parents=True,exist_ok=True)
    check(not any(a.out.iterdir()), 'Use an empty output directory')
    calls = [a.call] if a.call else list(CALLS)
    workers = min(a.workers,len(calls))
    rows, pending = [], {}

    def collect():
        for task in wait(pending, return_when=FIRST_COMPLETED).done:
            rows.append(task.result())
            directory = pending.pop(task)
            for name in ('design.fem','design.ans'):
                (directory/name).unlink()
            if len(rows)%25 == 0:
                print('Reopened',len(rows),'answers',flush=True)

    # Only disposable copies are exposed to FEMM. Bound disk usage even on packed input.
    with TemporaryDirectory(dir=a.out) as tmp, ProcessPoolExecutor(workers) as pool:
        for i, model, answer, r in records(a.work,calls):
            folder = Path(tmp)/f'{i:03d}'
            folder.mkdir()
            (folder/'design.fem').write_bytes(model)
            (folder/'design.ans').write_bytes(answer)
            args = (a.inputs,folder,i,r['force_N'],r['flux16'],r['model'],r['solution'])
            pending[pool.submit(inspect_one,args)] = folder
            if len(pending) >= 2*workers:
                collect()
        while pending:
            collect()
    rows.sort(key=lambda r:r['call'])
    check([r['call'] for r in rows]==calls,'Incomplete readback')
    write(a.out/'readback.csv',rows)
    stats = dict(calls=len(rows),new_solves=0,centers_per_call=630,
                 force_exact=sum(r['delta_N']==0 for r in rows),
                 max_abs_delta_N=max(abs(r['delta_N']) for r in rows),
                 field_exact=sum(r['field_exact'] for r in rows))
    (a.out/'readback.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)
    check(stats['force_exact']==stats['field_exact']==len(rows),'Readback disagreement')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','work','out'):
        p.add_argument('--'+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--workers',type=int,choices=range(1,7),default=4)
    p.add_argument('--call',type=int,choices=CALLS,metavar='N')
    audit(p.parse_args())

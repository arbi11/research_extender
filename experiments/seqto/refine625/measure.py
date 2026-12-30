"""Run one locked batch against the original FEMM 5 model, retaining complete logs."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import socket

from study import (check, completed, digest, exclusions, key, read, replay,
                   setup, SIZES, winner, write)


def solve_block(task):
    from ccore_femm import FemmEvaluator, mask_from_key, mask_key
    book, folder, port, order = task
    folder.mkdir(exist_ok=True)
    path = folder/'cache.jsonl'
    with (folder/'session.log').open('a') as log:
        solver = FemmEvaluator(str(book/'C5/ccore_seqto_dqn.fem'),str(folder/'design.fem'),
                               lambda msg: print(msg,file=log,flush=True),str(path),
                               restart_every=5, settle_s=0.45, port=port)
        try:
            for k in order:
                mask = mask_from_key(k)
                check(mask_key(mask)==k and int(mask.sum())==180,'Invalid mask')
                check(math.isfinite(solver(mask,625)[1]),'Failed solve')
        finally:
            solver.close()
    with path.open() as f:
        records=list(map(json.loads,f))
    check([r['key'] for r in records]==[k+'@625' for k in order], 'Cache or order mismatch')
    check(all(r['iron']==180 and r['ampere_turns']==625 and 'mock' not in r
              and r['force_N']>0 and math.isfinite(r['force_N']) for r in records),'Invalid result')
    return {k:r['force_N'] for k,r in zip(order,records)}


def main():
    a=setup()
    w,stage=a.work,a.stage
    check(stage in (1,2,3),'Wrong solver stage')
    rows=completed(a,stage)
    locks=json.loads((w/'locks.json').read_text())
    for path, sha in locks.items():
        check(digest(w/path)==sha,'Lock mismatch '+path)
    if stage==3:
        # Independent, isolated sessions for the anchor and strongest new mask.
        targets=[winner(rows[:10]),winner(rows[10:])]
        workers=2
    else:
        check(f'picks{stage}.csv' in locks,'Unsealed selection')
        targets=read(w/f'picks{stage}.csv')
        workers=a.workers
        check(len(targets)==SIZES[stage],'Shortlist length')
        check(not ({r['key'] for r in targets} & (exclusions(a)|{r['key'] for r in rows})), 'Excluded')
    keys=[r['key'] for r in targets]
    check(len(set(keys))==len(keys),'Duplicate')
    for r in targets:
        replay(r)
    out=w/f'labels{stage}.csv'
    check(not out.exists(),'Stage complete')
    root=w/f'native{stage}'
    root.mkdir(exist_ok=True)
    manifest=root/'workers.json'
    spec={'workers':workers,'order':keys}
    if manifest.exists():
        check(json.loads(manifest.read_text())==spec,'Cannot change worker assignment on resume')
    else:
        manifest.write_text(json.dumps(spec))
    tasks=[(a.book,root/str(j),a.port+j,keys[j::workers]) for j in range(workers)]
    for _,_,port,_ in tasks:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',port))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results={k:v for block in pool.map(solve_block,tasks) for k,v in block.items()}
    check(len(results)==len(keys),'Physical count')
    write(out,[dict(key=k,N=results[k]) for k in keys])
    print('Stage',stage,'physical measurements',len(results),'best',max(results.values()),flush=True)


if __name__=='__main__':
    main()

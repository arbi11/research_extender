"""Construct legal local layouts. Only previously charged labels may influence selection."""
import json
import threading

from neighbor import alternatives
from study import (check, completed, digest, e_distance, exclusions, key, read, replay,
                   setup, SIZES, winner, write)


def recovery(a):
    rows = read(a.work / 'dreams.csv')
    check(sum(int(r['count']) for r in rows)==1000 and len({key(r) for r in rows})==len(rows), 'Dream count')
    order = sorted(rows, key=lambda r:(-float(r['pred_N']),r['key']))[:10]
    for r in order:
        replay(r)
    write(a.work / 'picks0.csv', order)
    wanted = {r['key'] for r in order}
    with (a.inputs / 'seed/s2_625.jsonl').open() as f:
        paid = {r['key'].split('@')[0]:r['force_N'] for r in map(json.loads,f)
                if r['key'].endswith('@625') and r['key'].split('@')[0] in wanted}
    check(len(paid)==10, 'Missing original measurements')
    write(a.work / 'labels0.csv', [dict(key=r['key'],N=paid[r['key']]) for r in order])


def predict(a, keys):
    import torch
    from ccore_femm import mask_from_key, mask_key
    from exp2_what_if import Guesser
    torch.set_num_threads(1)
    model = Guesser(str(a.assets / 'rebuilt'), torch, threading.Lock(),18,35,mask_key,n_members=3)
    out = {}
    for i in range(0,len(keys),128):
        block = keys[i:i+128]
        out.update(zip(block, map(float, model.predict([mask_from_key(k) for k in block],625))))
        if i % 1280==0:
            print('Scoring',i,'of',len(keys),flush=True)
    return out


def residuals(rows, pool):
    # Linear ridge on occupancy changes relative to the original anchor.
    import numpy as np
    loc = rows[10:]
    anchor = winner(rows[:10])
    offset = anchor['N'] - float(anchor['pred_N'])

    def changes(items):
        packed = np.asarray([list(bytes.fromhex(r['key'])) for r in items],dtype=np.uint8)
        return np.unpackbits(packed, axis=1).astype(float) - np.unpackbits(
            np.frombuffer(bytes.fromhex(anchor['key']),dtype=np.uint8))

    x = changes(loc)
    y = np.asarray([r['N']-float(r['pred_N'])-offset for r in loc])
    beta = x.T @ np.linalg.solve(x @ x.T + np.eye(len(y)),y)
    return offset + changes(pool) @ beta


def choose(rows, pool, stage):
    anchor = key(winner(rows))
    chosen = {}
    if stage==1:
        # At the inner bend one possible addition has consistently helped in older pairs.
        bend = 1 << (631-8*35-23)
        order = sorted(pool,key=lambda r:(-float(r['pred_N']),r['key']))
        def add(rule, matches, stop):
            for r in order:
                if len(chosen) >= stop:
                    break
                if r['key'] not in chosen and matches(r):
                    chosen[r['key']] = dict(r,rule=rule)
        add('direct',lambda r:True,5)
        add('bend',lambda r:(key(r)^anchor).bit_count()==2 and key(r)&bend,55)
        for size, stop in [(1,55),(2,80),(3,100)]:
            add(f'radius{size}',lambda r:e_distance(key(r),anchor)==size,stop)
        add('fill',lambda r:True,100)
    else:
        corrections=residuals(rows,pool)
        estimates=[dict(r,corrected_N=float(r['pred_N'])+float(delta))
                   for r,delta in zip(pool,corrections)]
        order=sorted(estimates,key=lambda r:(-r['corrected_N'],r['key']))
        chosen={r['key']:dict(r,rule='residual') for r in order[:90]}
    check(len(chosen)==SIZES[stage], 'Incomplete shortlist')
    return list(chosen.values())


def main():
    a=setup()
    w=a.work
    if a.stage==0:
        recovery(a)
    else:
        check(a.stage in (1,2),'Planning stage')
        rows=completed(a,a.stage)
        center=winner(rows)
        blocked=exclusions(a) | {r['key'] for r in rows}
        paths={k:path for k,path in alternatives(center['key']) if k not in blocked}
        check(len(paths)>=SIZES[a.stage],'Insufficient alternatives')
        print('Eligible',len(paths),'at',center['N'],flush=True)
        predictions={}
        if a.stage==2:
            predictions={r['key']:float(r['pred_N']) for r in read(w/'pool1.csv') if r['key'] in paths}
        predictions.update(predict(a,sorted(paths.keys()-predictions.keys())))
        pool=[dict(key=k,actions=paths[k],pred_N=predictions[k],radius=e_distance(int(k,16),key(center)))
              for k in sorted(paths)]
        write(w/f'pool{a.stage}.csv',pool)
        picks=choose(rows,pool,a.stage)
        for r in picks:
            replay(r)
        write(w/f'picks{a.stage}.csv',picks)
    print('Locked SHA256',digest(w/f'picks{a.stage}.csv'))


if __name__=='__main__':
    main()

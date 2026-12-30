"""Reconcile the archived selections, FEMM ledgers, legal paths and native models."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from study import HERE, RECORD, SIZES, TOL, check, completed, digest, key, read, winner, write


def cells(hexkey):
    b = bytes.fromhex(hexkey)
    check(len(b)==79 and b.hex()==hexkey and b[-1]&3==0,'Mask format')
    out = {divmod(i,35) for i in range(630) if b[i//8] & (128 >> (i%8))}
    check(all(r < 15 and 5 <= c <= 25 and not (r < 9 and 11 <= c <= 13) for r,c in out),'Window')
    return out


def model(path, expected):
    lines = path.read_text().splitlines()
    current = next(float(x.split('=')[1]) for x in lines if '<TotalAmps_re>' in x)
    check(math.isclose(current*500*27,625,rel_tol=1e-12),'Coil current')
    labels = next(i for i,x in enumerate(lines) if x.startswith('[NumBlockLabels]'))
    actual=set()
    for line in lines[labels+1:]:
        v = line.split()
        if v and v[6]=='3' and v[2]=='2':
            actual.add((int(float(v[0])),int(float(v[1]))))
    check(actual==cells(expected) and len(actual)==180, 'FEMM steel labels')
    return lines[:labels+1]


def compare(a,b):
    for k in ('femm_N','repeat_N'):
        check(float(b[k]) > float(a[k])+TOL, 'No confirmed gain')
    for x in (a,b):
        check(abs(float(x['femm_N'])-float(x['repeat_N']))<=0.001,'Confirmation tolerance')


def check_native(w, num, rows):
    root=w/f'native{num}'
    plan=json.loads((root/'workers.json').read_text())
    keys=plan['order']
    check(keys==[r['key'] for r in rows], 'Worker order')
    for i in range(plan['workers']):
        folder=root/str(i)
        log=(folder/'session.log').read_text().splitlines()
        check(len([l for l in log if l.startswith('cache:')])==1 and
              log[0].startswith('cache: 0 solved layouts') and not any('FEMM error' in l for l in log),
              'Cache prefill, retry or restart of a worker process')
        with (folder/'cache.jsonl').open() as f:
            measurements=list(map(json.loads,f))
        subset=rows[i::plan['workers']]
        check(len(measurements)==len(subset)==sum(l.strip().startswith('solve ') for l in log),'Solve count')
        for r,m in zip(subset,measurements):
            check(m['key']==r['key']+'@625' and m['iron']==180 and m['ampere_turns']==625 and
                  'mock' not in m and m['force_N']==float(r['N']) and m['force_N']>0,'Changed force or mask')


def physical(w):
    rows=completed(type('Run',(),dict(work=w)),3)
    check(len(rows)==200,'Not 200 paid designs')
    for i in (1,2):
        locks=json.loads((HERE/f'lock{i}.json').read_text())
        check(all(digest(w/path)==sha for path,sha in locks.items()),'Selection fingerprint')
    check(locks==json.loads((w/'locks.json').read_text()),'Local lock mismatch')
    verify=read(w/'labels3.csv')
    old,new=winner(rows[:10]),winner(rows[10:])
    check(old['N']==RECORD and len(verify)==2,'Original best or checks')
    for batch,portion in enumerate((rows[10:110],rows[110:],verify),1):
        check_native(w,batch,portion)
    confirm=[]
    for i,(r,v) in enumerate(zip((old,new),verify)):
        check(r['key']==v['key'],'Wrong confirmation target')
        header=model(w/f'native3/{i}/design.fem',r['key'])
        if i==0:
            initial=header
        check(initial==header,'Different models')
        confirm.append(dict(call=rows.index(r)+1,femm_N=r['N'],repeat_N=float(v['N'])))
    compare(*confirm)
    return rows,confirm


def audit_kit(a):
    from certify import certify
    from neighbor import alternatives
    from select_local import choose
    from study import exclusions,replay
    w=a.work
    hist=exclusions(a)
    check(len(hist)==243412,'Archive size')
    dreams=read(w/'dreams.csv')
    check(len(dreams)==190 and sum(int(r['count']) for r in dreams)==1000,'Wrong imagination history')
    for r in dreams:
        replay(r)
    check(sorted(dreams,key=lambda r:(-float(r['pred_N']),key(r)))[:10]==read(w/'picks0.csv'),'Recovery order')
    paid=completed(a,1)
    wanted={r['key'] for r in paid}
    with (a.inputs/'seed/s2_625.jsonl').open() as f:
        cache={r['key'].split('@')[0]:r['force_N'] for r in map(json.loads,f)
               if r['key'].endswith('@625') and r['key'].split('@')[0] in wanted}
    check(all(cache[r['key']]==r['N'] for r in paid),'Recovery force')
    for i in (1,2):
        paid=completed(a,i)
        anchor=winner(paid)['key']
        blocked=hist|{r['key'] for r in paid}
        stats=certify(anchor)
        pool=read(w/f'pool{i}.csv')
        legal={k:seq for k,seq in alternatives(anchor) if k not in blocked}
        check(len(legal)==len(pool) and legal=={r['key']:r['actions'] for r in pool},'Candidate mismatch')
        choices=choose(paid,pool,i)
        picks=read(w/f'picks{i}.csv')
        check([r['key'] for r in choices]==[r['key'] for r in picks],'Different sequence')
        for r in picks:
            replay(r)
        print('Pass',i,'eligible',len(legal),'legal path checks',stats)


def tables(rows):
    output=[]
    high=0.
    for i,r in enumerate(rows,1):
        high=max(high,r['N'])
        group=0 if i<=10 else 1 if i<=110 else 2
        dist=(key(winner(rows[:(10 if group==1 else 110)]))^key(r)).bit_count() if group else None
        check(not group or (dist in (2,4,6) and dist==2*int(r['radius']) and len(cells(r['key']))==180),'Exchange size')
        output.append(dict(call=i,stage=group,rule=r.get('rule','imagined'),radius=r.get('radius',''),
                           moves=len(r['actions']),iron=len(cells(r['key'])),predicted_N=r['pred_N'],
                           corrected_N=r.get('corrected_N',''),measured_N=r['N'],best_paid_N=high))
    return output


def public(rows, confirm):
    check(len(rows)==200 and len(confirm)==2,'Budget')
    frontier=[]
    best=0.
    for i,row in enumerate(rows,1):
        stage=0 if i<=10 else 1 if i<=110 else 2
        check(int(row['call'])==i and int(row['stage'])==stage and int(row['moves'])<=75,'Call order')
        if stage:
            check(int(row['iron'])==180 and 1<=int(row['radius'])<=3,'Iron count')
        f=float(row['measured_N'])
        check(math.isfinite(f) and f>0,'Invalid force')
        best=max(best,f)
        check(float(row['best_paid_N'])==best,'Retention')
    for name,start,end in [('recovery',1,10),('direct_5',11,15),('first_pass',11,110),('second_pass',111,200),('entire_search',1,200)]:
        selected=rows[start-1:end]
        win=max(selected,key=lambda r:float(r['measured_N']))
        f=float(win['measured_N'])
        frontier.append(dict(group=name,start=start,end=end,best_call=win['call'],best_N=f,
                             best_retained_N=rows[end-1]['best_paid_N'],delta_N=f-RECORD,
                             delta_pct=100*(f/RECORD-1),above_record=sum(float(r['measured_N'])>RECORD+TOL for r in selected)))
    compare(*confirm)
    check([float(r['femm_N']) for r in confirm]==[RECORD,best],'Winner verification')
    check(all(float(rows[int(x['call'])-1]['measured_N'])==float(x['femm_N']) for x in confirm),'Call mismatch')
    return frontier


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.work:
        if not a.out:
            p.error('Provide a fresh output directory')
        a.out.mkdir(parents=True)
        paid,confirm=physical(a.work)
        rows=tables(paid)
        result=public(rows,confirm)
        for name,records in [('calls',rows),('checks',confirm),('summary',result)]:
            write(a.out/(name+'.csv'),records)
    else:
        base=HERE/'results'
        result=public(read(base/'calls.csv'),read(base/'checks.csv'))
        check([{k:str(v) for k,v in r.items()} for r in result]==read(base/'summary.csv'),'Summary mismatch')
    print('Verified 200 charged layouts, original and new winners.',result[-1])

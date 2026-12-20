"""Select five separated starts and freeze each phase before its measurements."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'exp7'),str(HERE.parent/'refine625')]
from study import read,write,check,digest,replay,e_distance,key
from plan7 import PRIOR,prepare
from solve7 import MODELS

BLOCK=dict(PRIOR)
BLOCK.update({'native3/0/design.fem':MODELS[0],'native3/1/design.fem':MODELS[1],
              'exp7.csv':'2a8c1861489610d3ca1969023e72d049ff298e335e41921afd4e73acafceb755'})
PHASES=('starts','wave1','wave2','repeats')
SIZES=(5,95,95,5)
GROUPS=range(1,6)
RECORD=73.79336957338529


def setup(a):
    for name,sha in BLOCK.items():
        check(digest(a.prior/name)==sha,'Unexpected input '+name)
    a.incumbent,_,paid,hist=prepare(a)
    a.blocked=hist|paid|{r['key'] for r in read(a.prior/'exp7.csv')}
    check(len(a.blocked)==243790,'Exclusion count')


def choose_start(rows):
    ordered=sorted(rows,key=lambda r:(-float(r['pred_N']),r['key']))
    for gap in range(8,0,-1):
        selected=[]
        for row in ordered:
            if all(e_distance(key(row),key(u))>=gap for u in selected):
                selected.append(row)
                if len(selected)==5:
                    return gap,selected
    raise ValueError('Fewer than five eligible starts')


def starts(a):
    seen={}
    trajectories=Counter()
    stats=[]
    for policy,num in enumerate((3000,3000,4000)):
        rows=read(a.work/f'plays{policy}.csv')
        check(len(rows)==num,'Missing plays')
        for play,row in enumerate(rows):
            check(int(row['policy'])==policy and int(row['play'])==play and
                  math.isfinite(float(row['pred_N'])) and int(row['iron'])==key(row).bit_count(),
                  'Trajectory mismatch')
            trajectories[row['key']]+=1
            seen.setdefault(row['key'],row)
        stats.append(summarize('s'+str(policy),rows,a.blocked))
    stats.append(summarize('combined',list(seen.values()),a.blocked,10000))
    eligible=[r for r in seen.values() if r['key'] not in a.blocked and int(r['iron'])==180]
    gap,best=choose_start(eligible)
    seeds=[]
    for i,r in enumerate(best,1):
        replay(r)
        seeds.append(dict(call=i,group=i,key=r['key'],actions=r['actions'],pred_N=r['pred_N'],
                          policy=r['policy'],play=r['play'],frequency=trajectories[r['key']],
                          from_record=e_distance(key(r),a.incumbent),separation=gap))
    return stats,seeds


def summarize(name,rows,blocked,n=None):
    all_keys={r['key'] for r in rows}
    full={k for k in all_keys if int(k,16).bit_count()==180}
    return dict(policy=name,trajectories=n or len(rows),unique=len(all_keys),full=len(full),
                excluded_full=len(full&blocked),eligible=len(full-blocked))


def paid_before(work,i):
    records=[]
    for phase,count in zip(PHASES[:i],SIZES):
        choices=read(work/(phase+'_picks.csv'))
        labels=read(work/(phase+'.csv'))
        check(len(choices)==len(labels)==count,'Incomplete '+phase)
        for r,v in zip(choices,labels):
            check(all(r[k]==v[k] for k in ('call','group','key')) and
                  int(v['call'])==len(records)+1 and math.isfinite(float(v['force_N'])),'Call mismatch')
            records.append(dict({k:r[k] for k in ('call','group','key','actions','pred_N')},
                                force_N=v['force_N'],flux16=v['flux16']))
    check(len(records)==len({r['key'] for r in records}),'Duplicate search layout')
    return records


def best_per_group(records):
    return [max((r for r in records if int(r['group'])==g),key=lambda r:float(r['force_N'])) for g in GROUPS]


def fingerprint(work,i):
    names=[f'plays{p}.csv' for p in range(3)]+['imagination.csv']
    for j,phase in enumerate(PHASES[:i+1]):
        names.append(phase+'_picks.csv')
        if j in (1,2):
            names.append(phase+'_pool.csv')
    if i:
        names.append(PHASES[i]+'_inputs.csv')
    return {name:digest(work/name) for name in sorted(names)}


def run(a):
    setup(a)
    i=PHASES.index(a.phase)
    phase=a.phase
    w=a.work
    lock=HERE/(phase+'_lock.json')
    if a.action=='plan':
        if not i:
            summary,choices=starts(a)
            write(w/'imagination.csv',summary)
            print(summary)
            print('Starts',[(v['policy'],round(float(v['pred_N']),4),v['from_record']) for v in choices])
        else:
            check(fingerprint(w,i-1)==json.loads((HERE/(PHASES[i-1]+'_lock.json')).read_text()),'Previous lock')
            paid=paid_before(w,i)
            write(w/(phase+'_inputs.csv'),paid)
            if i<3:
                from refine8 import propose
                pool,choices=propose(a,paid)
                write(w/(phase+'_pool.csv'),pool)
            else:
                choices=[dict(call=195+g,group=g,key=r['key'],actions=r['actions'],source_call=r['call'])
                         for g,r in enumerate(best_per_group(paid),1)]
        write(w/(phase+'_picks.csv'),choices)
        hashes=fingerprint(w,i)
        (w/(phase+'_lock.json')).write_text(json.dumps(hashes,indent=2)+'\n')
        if lock.exists():
            check(hashes==json.loads(lock.read_text()),'Replay changed '+phase)
        print('Frozen',phase,len(choices),hashes[phase+'_picks.csv'],flush=True)
        return
    check(fingerprint(w,i)==json.loads(lock.read_text()),'Unsealed or changed shortlist')
    choices=read(w/(phase+'_picks.csv'))
    previous=paid_before(w,i)
    if i:
        check(previous==read(w/(phase+'_inputs.csv')),'Changed prior measurements')
    check(len(choices)==SIZES[i] and len({r['key'] for r in choices})==SIZES[i],'Shortlist')
    used=a.blocked|{r['key'] for r in previous}
    best=best_per_group(previous) if i==3 else []
    tasks=[]
    for pos,row in enumerate(choices):
        g=pos//(SIZES[i]//5)+1
        idx=sum(SIZES[:i])+pos+1
        check(int(row['call'])==idx and int(row['group'])==g and key(row).bit_count()==180,'Wrong budget')
        if i<3:
            check(row['key'] not in used,'Excluded layout')
        else:
            check(row['key']==best[g-1]['key'],'Wrong repeat')
        replay(row)
        tasks.append((idx,g,row['key']))
    from solver8 import measure
    measure(a.inputs,a.prior,w,phase,tasks,workers=a.workers)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('work','prior','inputs'):
        p.add_argument('--'+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--phase',choices=PHASES,required=True)
    p.add_argument('--action',choices=['plan','measure'],required=True)
    p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    run(p.parse_args())

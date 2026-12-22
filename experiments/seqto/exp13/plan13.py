"""Experiment 13. Only --run starts magnetic analyses. Never retry a charged call."""
import argparse
import json
from pathlib import Path

from search13 import (HERE,check,initialize,menus,parents,recommend,search,pick,
                      digest,read,write)
from plan12 import csv_lock
from solver8 import measure


def plan(a):
    model,hist,blocked,anchor=initialize(a)
    if not a.audit:
        a.work.mkdir(exist_ok=True,parents=True)
        check(not any(a.work.iterdir()),'Use a fresh work directory')
    pools=menus(anchor,blocked)
    all_picks,paid,labels=[],[],[]
    previous={}
    for stage in range(1,6):
        name='stage'+str(stage)
        extra={}
        if stage==1:
            picks=parents(a,pools,blocked,anchor)
            extra['pool_sizes']=[len(pools[k]) for k in sorted(pools)]
        elif stage==2:
            picks,decisions=recommend(a,model,paid,blocked)
            extra['decisions']=csv_lock(a.work,'decisions',decisions,a.audit)
        elif stage in (3,4):
            n=196-len(paid)
            picks,extra=search(stage,n//2 if stage==3 else n,anchor,hist,blocked,paid,pools)
        else:
            top=sorted(paid,key=lambda r:(-float(r['force_N']),int(r['call'])))[:3]
            picks=[pick(197+i,5,r['key'],r['actions'],'repeat' if i else 'reference',int(r['call']))
                   for i,r in enumerate([anchor]+top)]
        if stage<5:
            keys=[r['key'] for r in picks]
            check(len(keys)==len(set(keys)) and not set(keys)&(blocked|{r['key'] for r in paid}),
                  'Repeated geometry')
        check([p['call'] for p in picks]==list(range(len(paid)+1,len(paid)+1+len(picks)))
              and len(paid)+len(picks)<=200,'Budget exceeded')
        stamp=csv_lock(a.work,name+'_picks',picks,a.audit) if picks else None
        info=dict(stage=stage,n=len(picks),picks_sha256=stamp,extra=extra,previous=dict(previous))
        lock=a.work/(name+'_lock.json')
        if a.audit:
            check(info==json.loads(lock.read_text()),'Stage drift '+name)
        else:
            with lock.open('x') as f:
                f.write(json.dumps(info,indent=2)+'\n')
        print('Locked',name,len(picks),stamp,extra,flush=True)
        if stage==1 and (HERE/'first.json').exists():
            check(json.loads((HERE/'first.json').read_text())==info,'First selection drift')
        if a.preflight:
            return
        if not picks:
            check(stage==2,'Unexpected empty stage')
            continue
        tasks=[(p['call'],stage,p['key']) for p in picks]
        if a.run:
            check(stamp==digest(a.work/(name+'_picks.csv')),'Decision drift')
            measure(a.inputs,a.prior,a.work,name,tasks,workers=a.workers,port=51300)
        records=read(a.work/(name+'.csv'))
        check([(int(r['call']),int(r['group']),r['key']) for r in records]==tasks,'Measurement order')
        previous[name]=digest(a.work/(name+'.csv'))
        all_picks.extend(picks)
        labels.extend(records)
        paid.extend({**p,**r} for p,r in zip(picks,records))
        print(name,'peak',max(float(r['force_N']) for r in records),flush=True)
    check(len(all_picks)==len(labels)==200 and len({r['key'] for r in labels[:196]})==196,'Call count')
    for name,rows in [('choices',all_picks),('paired',labels)]:
        csv_lock(a.work,name,rows,a.audit)
    if a.run:
        out=a.work/'paired'
        out.mkdir()
        for r in all_picks:
            src=a.work/f"stage{r['group']}"/f"{r['call']:03d}"
            src.rename(out/src.name)
    print('Replayed decisions' if a.audit else 'Measured calls',len(paid),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','work','inputs'):
        p.add_argument('--'+name,required=True,type=lambda s:Path(s).resolve())
    g=p.add_mutually_exclusive_group(required=True)
    for mode in ('preflight','run','audit'):
        g.add_argument('--'+mode,action='store_true')
    p.add_argument('--workers',type=int,default=8,choices=range(1,9))
    plan(p.parse_args())

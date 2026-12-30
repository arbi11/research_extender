"""Prospective 200-call test. Only explicit --run performs magnetic analyses."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from frame14 import HERE, setup, build, N, read, check, digest, pick
from direction14 import train, freeze, decide, METHODS, selected
from peak14 import picks as peak
from plan12 import csv_lock
from solver8 import measure
from flux14 import extract
from verify14 import matched, verify


def seal(path, value, audit):
    text=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if audit:
        check(path.read_text()==text,'Changed '+path.name)
    else:
        with path.open('x') as f:
            f.write(text)
    return sha256(text.encode()).hexdigest()


def run(a):
    if not a.audit:
        a.work.mkdir(exist_ok=True,parents=True,mode=0o700)
        check(not any(a.work.iterdir()),'Only an empty private work directory is allowed')
    model,blocked,anchor=setup(a)
    models=train(a.base)
    parents,children=build(a,blocked,anchor)
    matched(parents+children)
    candidates=peak(a.base,a.work,blocked|{p['key'] for p in parents+children},196-5*N)
    extra=[pick(5*N+i,3,t['key'],t['actions'],t['arm'],mu=t['score'])
           for i,t in enumerate(candidates,1)]
    fresh=parents+children+extra
    keys={r['key'] for r in fresh}
    check(len(fresh)==len(keys)==196 and not keys&blocked,'Invalid proposals')
    locks={'prior_keys':len(blocked),'starts':N,'crossed_edits':4*N,'peak':len(extra),
           'models_sha256':seal(a.work/'weights.json',freeze(models),a.audit),
           'choices_sha256':csv_lock(a.work,'fresh',fresh,a.audit)}
    seal(a.work/'first.json',locks,a.audit)
    print('Premeasurement lock',locks,flush=True)
    if not a.preflight or (HERE/'first.json').exists():
        check(locks==json.loads((HERE/'first.json').read_text()),'First lock drift')
    if a.preflight:
        return
    paid=[]
    all_rows=[]
    previous={'first':digest(a.work/'first.json')}
    for group in (1,2,3,5):
        stage='stage'+str(group)
        if group==2:
            if not a.audit:
                extract(a.inputs,a.work,a.work/'flux',list(range(1,N+1)),a.workers)
            preds=decide(a,model,models,paid,children)
            previous['predictions']=csv_lock(a.work,'predictions',preds,a.audit)
            choices=[dict(parent=i+1,**{k:selected(preds[4*i:4*i+4],k) for k in METHODS}) for i in range(N)]
            previous['decisions']=csv_lock(a.work,'decisions',choices,a.audit)
        if group==5:
            top=sorted(paid,key=lambda r:(-float(r['force_N']),int(r['call'])))[:3]
            todo=[pick(197+i,5,r['key'],r['actions'],'repeat' if i else 'reference',int(r['call']))
                  for i,r in enumerate([anchor]+top)]
        else:
            todo=[p for p in fresh if p['group']==group]
        stamp=csv_lock(a.work,stage+'_picks',todo,a.audit)
        positions=[p['call'] for p in todo]
        check(positions==list(range(len(paid)+1,len(paid)+1+len(todo))) and max(positions)<=200,'Budget')
        seal(a.work/(stage+'_lock.json'),dict(group=group,prior=previous,picks=stamp),a.audit)
        print('Locked',stage,len(todo),stamp,flush=True)
        tasks=[(p['call'],group,p['key']) for p in todo]
        if a.run:
            check(stamp==digest(a.work/(stage+'_picks.csv')),'Changed selection')
            measure(a.inputs,a.prior,a.work,stage,tasks,workers=a.workers,port=51700)
            out=a.work/'paired'
            out.mkdir(exist_ok=True)
            for i in positions:
                (a.work/stage/f'{i:03d}').rename(out/f'{i:03d}')
        rows=read(a.work/(stage+'.csv'))
        check([(int(r['call']),int(r['group']),r['key']) for r in rows]==tasks,'Solver order')
        previous[stage]=digest(a.work/(stage+'.csv'))
        all_rows.extend(rows)
        paid.extend({**p,**r} for p,r in zip(todo,rows))
        print('Done',stage,len(paid),'total charges',flush=True)
    csv_lock(a.work,'choices',fresh+todo,a.audit)
    csv_lock(a.work,'paired',all_rows,a.audit)
    verify(a)
    print('Verified all 200 calls',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','work','base'):
        p.add_argument('--'+name,required=True,type=lambda s:Path(s).resolve())
    g=p.add_mutually_exclusive_group(required=True)
    for mode in ('run','audit','preflight'):
        g.add_argument('--'+mode,action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    run(p.parse_args())

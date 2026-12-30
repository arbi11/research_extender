"""Freeze one wave at a time. Only --run spends the 200-call budget."""
import argparse
import json
from pathlib import Path
import tempfile

from search12 import HERE, keystr, check, witness, replay, select, best
from frame9 import setup, FILES, read, write, digest
from run12 import POLICY, SCORER


def initialize(a):
    a.prior=a.base/'prior'
    for name,value in FILES.items():
        check(digest(a.prior/name)==value,'History input '+name)
    check(digest(HERE.parent/'exp11/recommend.py')==SCORER,'Changed scorer')
    check(digest(a.base/'policy.json')==POLICY,'Changed coefficients')
    check(digest(a.base/'challengers.csv')=='de936dc983d663f102a5889d5dc39a4517410fa6a3728b6ad4f53015075d9339',
          'Experiment 7 outcomes')
    setup(a)
    used=a.blocked|{r['key'] for n in ('starts','wave1','wave2') for r in read(a.prior/(n+'_picks.csv'))}
    for folder,exp in [('nine','exp9'),('study','exp10')]:
        path=a.base/folder/'choices.csv'
        check(digest(path)==json.loads((HERE.parent/exp/'lock.json').read_text())['choices.csv'],'History')
        used.update(r['key'] for r in read(path))
    check(len(used)==244385,'Exclusion history')
    anchor=json.loads((a.prior/'native3/1/cache.jsonl').read_text())
    anchor.update(call=0,key=keystr(a.incumbent))
    anchor['actions']=witness(anchor['key'])
    replay(anchor)
    e7=read(a.base/'challengers.csv')
    check([r['key'] for r in e7]==[r['key'] for r in read(a.prior/'exp7.csv')],'E7 outcome alignment')
    history=[(r['key'],float(r['N'])) for j in range(3) for r in read(a.prior/f'labels{j}.csv')
             if int(r['key'],16).bit_count()==180]+[(r['key'],float(r['force_N'])) for r in e7]
    check(len(history)==len(set(k for k,_ in history))==383 and all(k in used for k,_ in history),
          'Local reference set')
    return json.loads((a.base/'policy.json').read_text()),history,used,anchor


def repeats(anchor,results):
    parents=[anchor]+sorted(results,key=lambda r:(-float(r['force_N']),int(r['call'])))[:3]
    return [dict(call=197+i,group=5,key=r['key'],actions=r['actions'],parent=int(r['call']),k=0,
                 method='repeat' if i else 'reference',score_N='',adjusted_N='')
            for i,r in enumerate(parents)]


def csv_lock(work,name,rows,audit):
    path=work/(name+'.csv')
    if audit:
        with tempfile.TemporaryDirectory() as folder:
            test=Path(folder)/path.name
            write(test,rows)
            check(digest(test)==digest(path),'Selection or outcome drift in '+name)
    else:
        write(path,rows)
    return digest(path)


def execute(a):
    model,history,blocked,anchor=initialize(a)
    if not a.audit:
        a.work.mkdir(exist_ok=True,parents=True)
        check(not any(a.work.iterdir()),'Use a fresh work directory')
    choices,results,all_rows=[],[],[]
    for wave in range(1,6):
        phase='wave'+str(wave)
        if wave<5:
            picks,logs=select(model,history,blocked,anchor,results,wave)
        else:
            picks,logs=repeats(anchor,results),[]
        lock=csv_lock(a.work,phase+'_picks',picks,a.audit)
        info=dict(phase=phase,first=picks[0]['call'],last=picks[-1]['call'],picks_sha256=lock,
                  inputs=logs,prior_results=[digest(a.work/f'wave{i}.csv') for i in range(1,wave)])
        marker=a.work/(phase+'_lock.json')
        if a.audit:
            check(json.loads(marker.read_text())==info,'Lock mismatch')
        else:
            with marker.open('x') as stream:
                stream.write(json.dumps(info,indent=2)+'\n')
        print(phase,lock,logs,flush=True)
        if wave==1 and (HERE/'first.json').exists():
            check(json.loads((HERE/'first.json').read_text())==info,'First selection changed')
        if a.preflight:
            return
        tasks=[(p['call'],wave,p['key']) for p in picks]
        if a.run:
            from solver8 import measure
            check(digest(a.work/(phase+'_picks.csv'))==lock,'Changed premeasurement decisions')
            measure(a.inputs,a.prior,a.work,phase,tasks,workers=a.workers,port=51500)
        labels=read(a.work/(phase+'.csv'))
        check([(int(r['call']),int(r['group']),r['key']) for r in labels]==tasks,'Measurement mismatch')
        choices.extend(picks)
        all_rows.extend(labels)
        results.extend({**p,**r} for p,r in zip(picks,labels))
        winner=best(labels)
        print(phase,'peak',winner['force_N'],'call',winner['call'],flush=True)
    check(len(all_rows)==len(choices)==200 and len(set(r['key'] for r in choices[:196]))==196,'Budget')
    for name,rows in [('choices',choices),('paired',all_rows)]:
        csv_lock(a.work,name,rows,a.audit)
    if a.run:
        out=a.work/'paired'
        out.mkdir()
        for r in choices:
            source=a.work/f"wave{r['group']}"/f"{r['call']:03d}"
            source.rename(out/source.name)
    print('Replayed decisions' if a.audit else 'Measured calls',len(choices),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','work','inputs'):
        p.add_argument('--'+name,required=True,type=lambda s:Path(s).resolve())
    group=p.add_mutually_exclusive_group(required=True)
    for mode in ('preflight','run','audit'):
        group.add_argument('--'+mode,action='store_true')
    p.add_argument('--workers',type=int,default=8,choices=range(1,9))
    execute(p.parse_args())

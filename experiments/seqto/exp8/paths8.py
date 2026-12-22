"""Replay every saved action trace against the original controller, without FEMM."""
import argparse
from pathlib import Path
from plan8 import setup,read,check,replay,starts,key,PHASES,digest,fingerprint,HERE
import json


def run(a):
    setup(a)
    totals={}
    summary,seeds=starts(a)
    check([{k:str(v) for k,v in r.items()} for r in seeds]==read(a.work/'starts_picks.csv'),'Starts')
    check([{k:str(v) for k,v in r.items()} for r in summary]==read(a.work/'imagination.csv'),'Totals')
    # For repeated action strings the endpoint must be identical.
    known={}
    def validate(name,rows):
        steps=0
        for r in rows:
            if r['actions'] in known:
                check(known[r['actions']]==r['key'],'Different endpoint')
            else:
                replay(r)
                known[r['actions']]=r['key']
            steps+=len(r['actions'])
        totals[name]=[len(rows),steps]
        print(name,len(rows),'paths',steps,'moves',flush=True)
    for j in range(3):
        validate(f'plays{j}',read(a.work/f'plays{j}.csv'))
    blocked=set(a.blocked)
    for i,phase in enumerate(PHASES):
        check(fingerprint(a.work,i)==json.loads((HERE/(phase+'_lock.json')).read_text()),'Lock')
        picks=read(a.work/(phase+'_picks.csv'))
        if phase in ('wave1','wave2'):
            pool=read(a.work/(phase+'_pool.csv'))
            check(all(r['key'] not in blocked for r in pool),'Historical or previously paid proposals')
            validate(phase+'_pool',pool)
        if i<3:
            check(all(r['key'] not in blocked for r in picks),'Repeated charge')
            blocked.update(r['key'] for r in picks)
        validate(phase,picks)
    print('Unique paths replayed',len(known),'total recorded moves',sum(r[1] for r in totals.values()))
    check(len(blocked)==243790+195,'Unique search count')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','work','inputs'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())

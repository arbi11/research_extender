"""Create the unmeasured matched pairs. Selection never reads predictions or ranks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exp8'))
from plan8 import BLOCK,setup,check,read,write,key,replay,digest
from neighbor import witness

EIGHT=json.loads((HERE.parent/'exp8/repeats_lock.json').read_text())
FILES={**BLOCK,**{name:EIGHT[name] for name in ('starts_picks.csv','wave1_pool.csv',
             'wave2_pool.csv','wave1_picks.csv','wave2_picks.csv')}}
def bit(r,c):
    return 1 << (631-35*r-c)

SOURCE=bit(14,8)
DEST=bit(8,23)
DELTA=SOURCE|DEST
NAMES='ABCDE'


def keystr(n):
    return format(n,'0158x')


def family(k,starts):
    return min(range(5),key=lambda g:((k^starts[g]) & ~DELTA).bit_count())+1


def build(a):
    for name,d in FILES.items():
        check(digest(a.prior/name)==d,'Wrong input '+name)
    setup(a)
    x,y=map(key,read(a.prior/'labels3.csv'))
    check(x^y==DELTA and (x&DELTA)==SOURCE,'Different reference exchange')
    starts=list(map(key,read(a.prior/'starts_picks.csv')))
    earlier={r['key'] for phase in ('starts','wave1','wave2') for r in read(a.prior/(phase+'_picks.csv'))}
    check(len(earlier)==195 and not earlier&a.blocked,'Prior charge list')
    blocked=a.blocked|earlier
    pool={key(r) for wave in (1,2) for r in read(a.prior/f'wave{wave}_pool.csv')}
    check(len(pool)==9081,'Experiment 8 candidate pool')
    possible={(k & ~DELTA)|SOURCE for k in pool if (k&DELTA).bit_count()==1}
    unseen=sorted(k for k in possible if keystr(k) not in blocked and keystr(k^DELTA) not in blocked)
    check(len(unseen)==3645,'Unseen count')
    pairs=[]
    for k in unseen:
        old,new=keystr(k),keystr(k^DELTA)
        u=witness(old)
        if not u:
            continue
        v=witness(new)
        if not v:
            continue
        for target,actions in ((old,u),(new,v)):
            replay(dict(key=target,actions=actions))
        pairs.append(dict(group=family(k,starts),before=old,after=new,before_path=u,after_path=v))
    check(len(pairs)==2452,'Eligible count')
    print('Complete geometry pairs',len(pairs),Counter(p['group'] for p in pairs),flush=True)
    print('Baseline SHA256',sha256(''.join(p['before']+'\n' for p in pairs).encode()).hexdigest(),flush=True)
    return pairs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','inputs','work'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    write(a.work/'frame.csv',build(a))

"""Pick 100 complete intervention pairs before evaluating either side."""
import argparse
import json
from pathlib import Path
import random
from frame9 import (HERE, SOURCE, DEST, DELTA, NAMES, bit, keystr, check, read,
                    write, digest, family, replay, setup, FILES)
from hashlib import sha256

SEED=2026122009
COUNTS=(607,1,942,401,501)
QUOTAS=(25,1,38,16,20)
FINGERPRINT='0dab73a2982a77b8934fa4e52a83146434ad3c01f4ba560b720ae02c5a26faa4'


def occupancy(k,r,c,diagonal=False):
    return sum(bool(k & bit(r+i,c+j)) for i in (-1,0,1) for j in (-1,0,1)
               if 1<=abs(i)+abs(j)<=(2 if diagonal else 1))


def traits(k):
    return dict(donor_neighbors=occupancy(k,14,8,True),recipient_neighbors=occupancy(k,8,23))


def sample(frame):
    rng=random.Random(SEED)
    selected=[]
    for g,(N,n) in enumerate(zip(COUNTS,QUOTAS),1):
        pop=sorted((r for r in frame if int(r['group'])==g),key=lambda r:r['before'])
        check(len(pop)==N,'Population changed')
        selected.extend(rng.sample(pop,n))
    rng.shuffle(selected)
    directions=['before','after']*50
    rng.shuffle(directions)
    rows=[]
    for i,(pair,first) in enumerate(zip(selected,directions),1):
        for side in (first,'after' if first=='before' else 'before'):
            rows.append(dict(call=len(rows)+1,pair=i,group=int(pair['group']),side=side,
                             key=pair[side],actions=pair[side+'_path']))
    check(len(rows)==len({r['key'] for r in rows})==200,'Duplicate selection')
    return rows


def validate_frame(frame,prior):
    starts=[int(r['key'],16) for r in read(prior/'starts_picks.csv')]
    check(len(frame)==sum(COUNTS) and len(starts)==5,'Frame size')
    check(len({r[s] for r in frame for s in ('before','after')})==4904,'Duplicate pairs')
    fingerprint=sha256(''.join(r['before']+'\n' for r in frame).encode()).hexdigest()
    check(fingerprint==FINGERPRINT,'Different baseline pool')
    for row in frame:
        k=int(row['before'],16)
        check(k.bit_count()==180 and k&DELTA==SOURCE and row['after']==keystr(k^DELTA)
              and family(k,starts)==int(row['group']),'Wrong geometry or stratum')


def check_prior(a,rows):
    for name,d in FILES.items():
        check(digest(a.prior/name)==d,'Wrong input '+name)
    setup(a)
    used=a.blocked|{r['key'] for name in ('starts','wave1','wave2')
                    for r in read(a.prior/(name+'_picks.csv'))}
    check(len(used)==243985,'Wrong exclusion history')
    for r in rows:
        check(r['key'] not in used,'Historical endpoint')
        replay(r)


def hashes(work):
    return {name:digest(work/name) for name in ('frame.csv','choices.csv')}


def args(parser=None):
    p=parser or argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','prior','work'):
        p.add_argument('--'+name,required=True,type=lambda s:Path(s).resolve())
    return p.parse_args()


if __name__=='__main__':
    a=args()
    frame=read(a.work/'frame.csv')
    validate_frame(frame,a.prior)
    rows=sample(frame)
    check_prior(a,rows)
    write(a.work/'choices.csv',rows)
    lock=hashes(a.work)
    (a.work/'lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    if (HERE/'lock.json').exists():
        check(lock==json.loads((HERE/'lock.json').read_text()),'Selection drift')
    print('Verified 100 pairs and 200 legal paths',lock)

"""Prospective paired decisions plus a separate uncertainty-guided peak-force search."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import random
import sys
import numpy as np
from run13 import HERE, PINS
from plan12 import initialize as previous
from search12 import check, score, decode, generate, bits, grid, witness, keystr, bit, replay, WINDOW
from frame9 import read, write, digest
from stability12 import features, fits
from plan8 import RECORD

SEED=2026122213


def initialize(a):
    model,history,used,anchor=previous(a)
    for name,sha in PINS.items():
        check(digest(a.base/name)==sha,'Changed history '+name)
    old=read(a.base/'twelve/paired.csv')[:196]
    check([r['key'] for r in old]==[r['key'] for r in read(a.base/'twelve/choices.csv')[:196]],'Prior order')
    history.extend((r['key'],float(r['force_N'])) for r in old)
    used.update(r['key'] for r in old)
    check(len(used)==244581 and len(history)==579,'Exclusion history')
    check({r['key'] for r in read(a.base/'training.csv')}<=used,'Overlap with E11 training')
    return model,history,used,anchor


def distance(key,other):
    return (int(key,16)^int(other,16)).bit_count()//2


def pick(i,stage,key,path,method,parent=0,cohort='',mu='',sd=''):
    row=dict(call=i,group=stage,key=key,actions=path,method=method,parent=parent,
             cohort=cohort,mean_N=mu,sd_N=sd)
    replay(row)
    check(int(key,16).bit_count()==180,'Wrong iron volume')
    return row


def menus(anchor,used):
    """Unmeasured restricted 1–4 relocation pool from the record."""
    base=int(anchor['key'],16)
    pools={k:[] for k in range(1,5)}
    for k,cut,more in generate(base,decode(anchor)):
        key=keystr(base^cut^more)
        if key not in used:
            pools[k].append(key)
    return pools


def parents(a,pools,used,anchor):
    """40 local and 40 broader new designs. Selection uses no fresh field or force."""
    rows=[]
    rng=random.Random(SEED)
    def draw(pool,n,cohort):
        start=len(rows)
        keys=sorted(set(pool)-used)
        rng.shuffle(keys)
        for key in keys:
            if any(distance(key,r['key'])<2 for r in rows):
                continue
            path=witness(key)
            if path:
                rows.append(pick(len(rows)+1,1,key,path,'parent',cohort=cohort))
            if len(rows)==start+n:
                return
        raise ValueError('Insufficient parents in '+cohort)
    for k in (2,3):
        draw(pools[k],20,'local'+str(k))
    by_group=defaultdict(list)
    for phase in ('wave1','wave2'):
        for r in read(a.prior/(phase+'_pool.csv')):
            if distance(r['key'],anchor['key'])>=4:
                by_group[int(r['group'])].append(r['key'])
    for g in range(1,6):
        draw(by_group[g],8,'family'+str(g))
    check(len(rows)==80,'Parent budget')
    return rows


def singles(parent,used):
    base=int(parent['key'],16)
    for k,cut,more in generate(base,decode(parent)):
        if k!=1:
            break
        key=keystr(base^cut^more)
        if key not in used:
            yield key


def recommend(a,model,parents,used):
    """Every start sees its complete fresh single-move menu. Endpoints may be shared."""
    seen=used|{p['key'] for p in parents}
    W=np.stack(list(fits(read(a.base/'training.csv'))))
    check(W.shape==(524,325),'Refit count')
    paid={}
    decisions=[]
    for p in parents:
        keys=sorted(singles(p,seen))
        check(len(set(keys))==len(keys) and keys,'Parent menu')
        original=score(model,p['key'],decode(p),keys)
        selected=None
        for i in sorted(range(len(keys)),key=lambda i:(-round(float(original[i]),10),keys[i])):
            path=witness(keys[i])
            if path:
                selected=(keys[i],path,original[i])
                break
        check(selected is not None,'Empty legal menu')
        key,path,value=selected
        scores=W@np.r_[features(p,key),1.]
        check(abs(value-scores[0])<1e-9,'Frozen fit drift')
        raw=bool(value>0)
        switches=int(np.count_nonzero(scores[1:]<=0))
        gate=raw and not switches
        if raw and key not in paid:
            paid[key]=pick(81+len(paid),2,key,path,'recommended',int(p['call']),p['cohort'])
        decisions.append(dict(parent=int(p['call']),cohort=p['cohort'],covered=len(keys),
                              top_key=key,top_actions=path,child=paid[key]['call'] if raw else 0,
                              original_N=round(float(value),10),lowest_N=round(float(min(scores[1:])),10),
                              highest_N=round(float(max(scores[1:])),10),nonpositive=switches,
                              raw_move=int(raw),gated_move=int(gate)))
    check(len(decisions)==80 and len(paid)<=80,'Decision budget')
    return list(paid.values()),decisions


def special(incumbent):
    """Prespecified disconnected cuts omitted by boundary-based generation."""
    base=int(incumbent,16)
    fill=bit(14,8)|bit(8,22)
    for pair in [((12,22),(12,23)),((11,23),(12,22)),((11,22),(12,23)),
                 ((11,5),(14,23)),((11,5),(12,22)),((12,23),(14,22))]:
        yield keystr(base^fill^sum(bit(*p) for p in pair))


def expanded(incumbent):
    base=int(incumbent,16)
    donors=[bit(*p) for p in ((11,5),(8,23),(11,22),(11,23),(12,22),(12,23),
                              (14,21),(14,22),(14,23),(6,24),(6,25))]
    additions={0}
    for m in sorted({v&~base for v in grid()[2].values()}):
        if 0<m.bit_count()<=4:
            additions.update({x|m for x in additions if (x|m).bit_count()<=4})
    for n in (2,3,4):
        for cut in combinations(donors,n):
            for z in sorted(x for x in additions if x.bit_count()==n):
                yield keystr(base^sum(cut)^z)


def matrix(keys,source):
    a=np.frombuffer(b''.join(bytes.fromhex(k) for k in keys),np.uint8).reshape(-1,79)
    b=np.frombuffer(bytes.fromhex(source),np.uint8)
    return np.unpackbits(a^b,axis=1)[:,WINDOW].astype(float)


def kernel(dot):
    return dot+.30*dot*(dot-1)/2


def posterior(history,anchor,keys):
    # Anchored Gaussian regression on edit indicators with pair interactions.
    # Posterior standard deviation is an acquisition heuristic, not FEMM noise.
    source=anchor['key']
    observed=[(k,f) for k,f in history if 0<distance(k,source)<=5]
    X=matrix([k for k,_ in observed],source)
    prior=-.425
    y=np.array([f-RECORD for _,f in observed])-prior*X.sum(1)
    K=kernel(X@X.T)+.10*np.eye(len(y))
    inv=np.linalg.inv(K)
    alpha=inv@y
    # Evaluate the mean for the entire pool via fitted single and pair terms.
    linear=X.T@alpha+prior
    pair=.30*((X.T*alpha)@X)
    np.fill_diagonal(pair,0)
    short=defaultdict(list)
    for start in range(0,len(keys),4096):
        part=keys[start:start+4096]
        Z=matrix(part,source)
        pred=Z@linear+.5*((Z@pair)*Z).sum(1)
        for k,u in zip(part,pred):
            short[distance(k,source)].append((round(float(u),9),k))
    finalists=[]
    for d in sorted(short):
        finalists.extend(sorted(short[d],key=lambda r:(-r[0],r[1]))[:2000])
    stats={}
    for start in range(0,len(finalists),512):
        part=finalists[start:start+512]
        Z=matrix([r[1] for r in part],source)
        H=kernel(Z@X.T)
        sd2=kernel(Z.sum(1))-((H@inv)*H).sum(1)
        check(sd2.min()>=-1e-7,'Invalid conditional variance')
        check(np.max(abs(H@alpha+prior*Z.sum(1)-[r[0] for r in part]))<1e-7,'Posterior mismatch')
        for (mean,k),sd in zip(part,np.sqrt(np.maximum(0.,sd2))):
            stats[k]=(mean,round(float(sd),9))
    return stats,len(y)


def search(stage,n,anchor,history,used,paid,pools):
    source=anchor['key']
    blocked=used|{r['key'] for r in paid}
    candidates=set(expanded(source))
    for pool in pools.values():
        candidates.update(pool)
    for p in sorted(paid,key=lambda r:(-float(r['force_N']),int(r['call'])))[:6]:
        candidates.update(singles(p,blocked))
    candidates.difference_update(blocked)
    obs=history+[(p['key'],float(p['force_N'])) for p in paid]
    stats,count=posterior(obs,anchor,sorted(candidates))
    rows=[]
    failed=set()
    def take(k,method):
        if k in blocked or k in failed:
            return False
        path=witness(k)
        if not path:
            failed.add(k)
            return False
        u,s=stats.get(k,('',''))
        rows.append(pick(len(paid)+len(rows)+1,stage,k,path,method,mu=u,sd=s))
        blocked.add(k)
        return True
    if stage==3:
        for key in special(source):
            take(key,'joint')
    # Alternate conservative and optimistic acquisition, 2:1. First require
    # diverse batch picks, then relax within-batch separation when necessary.
    orders={name:sorted(stats,key=lambda k:(-round(stats[k][0]+c*stats[k][1],9),k))
            for name,c in [('conservative',-.50),('explore',.75)]}
    initial=len(rows)
    while len(rows)<n:
        method='explore' if (len(rows)-initial)%3==2 else 'conservative'
        picked=any(take(k,method) for gap in (2,1) for k in orders[method]
                   if k not in blocked and k not in failed and all(distance(k,r['key'])>=gap for r in rows))
        check(picked,'Short acquisition list')
    return rows,dict(pool=len(candidates),finalists=len(stats),train=count)

"""One deterministic record-search batch. Uses only pre-E14 measurements.

The grid convention is (row, col) = (x, y). All features below use the
incumbent vector field, never a field measured on a proposed layout. The
regression is a ranking heuristic. Scores can extrapolate, especially on long
strips. The current directory argument is unused so the full set can be locked
before any measurements.
"""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'exp13'))
from search13 import (bit, bits, check, distance, grid, keystr, read, replay,
                      witness, matrix, menus, WINDOW, RECORD)


def _data(base):
    out = {}
    for j in range(3):
        for r in read(base/'prior'/f'labels{j}.csv'):
            if int(r['key'],16).bit_count()==180:
                out[r['key']]=float(r['N'])
    for name in ('challengers.csv','twelve/paired.csv','thirteen/paired.csv'):
        for r in read(base/name):
            out[r['key']]=float(r['force_N'])
    anchor=read(base/'thirteen/paired.csv')[196]
    check(int(anchor['call'])==197 and float(anchor['force_N'])==RECORD, 'Reference changed')
    vec=np.load(base/'flux13/197.npy',allow_pickle=False)
    check(vec.shape==(18,35,2) and np.isfinite(vec).all(), 'Incumbent vector field')
    return anchor, vec, out


def _rails():
    """Move a lengthwise strip from the yoke into the upper side near the pole.

    Both separated iron rails and shifted solid strips are considered. The
    two strips can be offset by up to two columns. Geometry certification
    later discards layouts that cannot be built by the saved controller.
    """
    for n in range(3,10):
        for start in range(14,24-n):
            add=sum(bit(8,j) for j in range(start,start+n))
            for r in (11,12,14):
                for lo in range(max(13,start-2),min(start+3,25-n)):
                    cut=sum(bit(r,j) for j in range(lo,lo+n))
                    yield cut,add
                    for d in (bit(11,5),bit(12,23),bit(11,23),bit(14,23)):
                        if not cut&d:
                            yield cut|d,add|bit(14,8)
                    for d in bits(cut):
                        for q in (bit(11,5),bit(12,23),bit(11,23),bit(14,23)):
                            if not cut&q:
                                yield cut^d^q,add


def _pool(anchor,vec,excluded):
    source=anchor['key']
    raw=int(source,16)
    # Include ordinary boundary changes plus joint cuts along weak flow.
    candidates=set()
    for group in menus(anchor,excluded).values():
        candidates.update(group)
    start,_,brushes,_=grid()
    norm=np.linalg.norm(vec,axis=2).ravel()
    donors=sorted(bits(raw&~start),key=lambda b:(round(float(norm[632-b.bit_length()]),8),b))[:20]
    additions={0}
    for extra in sorted({b&~raw for b in brushes.values()}):
        if 0<extra.bit_count()<=3:
            additions.update({x|extra for x in additions if (x|extra).bit_count()<=3})
    for n in (2,3):
        cuts=list(map(sum,combinations(donors,n)))
        for add in sorted(p for p in additions if p.bit_count()==n):
            candidates.update(keystr(raw^cut^add) for cut in cuts)
    rails={keystr(raw^cut^add) for cut,add in _rails()
           if not add&raw and not cut&~raw and cut.bit_count()==add.bit_count()}
    candidates.update(rails)
    candidates.difference_update(excluded)
    return sorted(candidates), rails


def _physics(source,vec):
    """Linear and quadratic proxies for disruption to the old flux path.

    Penalize interruptions to loaded iron/iron faces and changes in yoke
    thickness. The score coefficients are learned from historical outcomes.
    A face with two removed endpoints does not count as a new boundary.
    """
    occupied=np.array([bool(int(source,16)&(1<<(631-int(i)))) for i in WINDOW])
    pos={int(i):a for a,i in enumerate(WINDOW)}
    B=vec.reshape(-1,2)[WINDOW]
    mag=np.linalg.norm(B,axis=1)
    col=WINDOW%35
    # Directions 0 and 1 correspond to the normal of a shared face.
    faces=[]
    for dim,step in enumerate((35,1)):
        a=np.array([i for i,z in enumerate(WINDOW)
                    if occupied[i] and z+step in pos and occupied[pos[z+step]]])
        b=np.array([pos[WINDOW[i]+step] for i in a])
        faces.append((a,b,((B[a,dim]+B[b,dim])/2)**2))
    effects=np.column_stack([occupied,occupied*mag**2, occupied*np.maximum(mag-1.15,0)**2*4,
                             occupied*B[:,0]**2,occupied*B[:,1]**2,
                             (~occupied)*mag**2,(~occupied)*np.abs(B[:,0]),
                             (~occupied)*np.abs(B[:,1]),col==25])
    cross=(col[:,None]==np.arange(14,25))*(1-2*occupied[:,None].astype(float))

    def features(X):
        z=[X@effects,((X@cross)**2).sum(1,keepdims=True)]
        for a,b,w in faces:
            z.append(((X[:,a]-X[:,b])**2)@w[:,None])
        return .15*np.column_stack(z)
    return features


def _score(anchor,vec,data,keys):
    source=anchor['key']
    # Keep the regression local. Long rail shifts are extrapolations.
    obs=sorted(k for k in data if 0<distance(k,source)<=5)
    X=matrix(obs,source)
    physics=_physics(source,vec)
    H=physics(X)
    prior=-.35
    response=np.array([data[k]-RECORD for k in obs])-prior*X.sum(1)
    dot=X@X.T
    K=dot+.08*dot*(dot-1)/2+H@H.T
    # The diagonal regularizer discounts distant measurements.
    coef=np.linalg.solve(K+np.diag(.05*(X.sum(1)/2)**1.5),response)
    first=prior+X.T@coef
    second=.08*((X.T*coef)@X)
    np.fill_diagonal(second,0)
    physical=H.T@coef
    support=np.sqrt(1/(1+X.sum(0)))
    out={}
    for i in range(0,len(keys),1024):
        block=keys[i:i+1024]
        M=matrix(block,source)
        values=M@first+.5*((M@second)*M).sum(1)+physics(M)@physical
        penalty=M@support
        for k,z,p in zip(block,values,penalty):
            out[k]=round(float(z),8),round(float(p),8)
    return out


def picks(base:Path,current:Path,excluded:set[str],count:int)->list[dict]:
    """Require initialized book paths and the full set of already charged keys."""
    if not count:
        return []
    anchor,vec,data=_data(base)
    check(set(data)<=excluded,'Missing historical exclusion')
    keys,rails=_pool(anchor,vec,excluded)
    rank=_score(anchor,vec,data,keys)
    source=anchor['key']
    # Keep the all-iron yoke and split-yoke variants both represented.
    outer=sum(bit(14,c) for c in range(13,25))
    local=[k for k in keys if distance(k,source)<=3]
    short=[k for k in local if distance(k,source)<=2]
    orders={
        'flux_fit':sorted(local,key=lambda k:(-rank[k][0],k)),
        'flux_guard':sorted(short,key=lambda k:(-round(rank[k][0]-.35*rank[k][1],8),k)),
        'flux_rail':sorted((k for k in rails-excluded if distance(k,source)>=4),key=lambda k:(-rank[k][0],k))
    }
    split=[k for k in orders['flux_rail'] if (int(k,16)&outer).bit_count()>9]
    solid=[k for k in orders['flux_rail'] if (int(k,16)&outer).bit_count()<=9]
    selected=[]
    blocked=set()
    plan=('flux_guard','flux_fit','flux_rail','flux_fit','flux_guard')
    while len(selected)<count:
        name=plan[len(selected)%len(plan)]
        def take(arm,gap):
            order=orders[arm]
            if arm=='flux_rail':
                order=split if (len(selected)//5)%2==0 else solid
            for k in order:
                if k in blocked or any(distance(k,x['key'])<gap for x in selected):
                    continue
                blocked.add(k)
                path=witness(k)
                if path:
                    check(int(k,16).bit_count()==180 and k not in excluded,'Invalid mask')
                    candidate=dict(key=k,actions=path,arm=arm,score=rank[k][0])
                    replay(candidate)
                    selected.append(candidate)
                    return True
        check(take(name,2) or take(name,1) or take('flux_fit',1),'Insufficient fresh layouts')
    return selected

"""Experiment 12. Score from solved parents, construct legal endpoints, never solve here."""
import base64
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / x) for x in ('exp9','exp11')]
from frame9 import bit, keystr, witness, check, replay
from neighbor import grid, bits, _cutouts, spread
from recommend import score, occupancy, WINDOW


def decode(row):
    return 2*np.frombuffer(base64.b64decode(row['flux16'], validate=True), '<f2').astype(float)


def terms(model, row, observations):
    """Recover the additive E11 cell coefficients with one row and one column of scores.

    Let f(i,j)=d_i+a_j. For any fixed occupied i0 and unoccupied j0, use
    d_i=f(i,j0) and a_j=f(i0,j)-f(i0,j0). The offset cancels for equal volume.
    The intermediate single changes used here are algebraic probes only.
    """
    src=row['key']
    base=int(src,16)
    B=decode(row)
    cells=[1 << (631-int(i)) for i in WINDOW]
    remove=[x for x in cells if x&base]
    add=[x for x in cells if not x&base]
    probes=[keystr(base^x^add[0]) for x in remove]+[keystr(base^remove[0]^x) for x in add[1:]]
    s=score(model,src,B,probes)
    raw=dict(zip(remove,s[:len(remove)]))
    raw[add[0]]=0.
    raw.update(zip(add[1:],s[len(remove):]-s[0]))

    # Residuals of the fixed prediction from this parent to known masks.
    # X is XOR, with donor/recipient sign already carried by the coefficients.
    X=np.stack([np.abs(occupancy(key)-occupancy(src))[WINDOW] for key,_ in observations])
    y=np.array([f-float(row['force_N']) for _,f in observations])
    prior=np.array([raw[x] for x in cells])
    weight=1/np.maximum(1.,X.sum(1)/2)**2
    support=X.T@weight
    beta=np.linalg.solve((X.T*weight)@X+np.eye(len(cells)), (X.T*weight)@(y-X@prior))
    adjusted=dict(zip(cells,prior+beta-0.20/np.sqrt(1+support)))
    return B,raw,adjusted


def generate(base,B):
    """Use unions of new brush footprints. Coverage is necessary, witness is decisive."""
    start,_,brushes,_=grid()
    domain=sum(brushes)
    additions={0}
    for more in sorted({v & ~base for v in brushes.values()}):
        if 0<more.bit_count()<=4:
            additions.update({m|more for m in additions if (m|more).bit_count()<=4})

    # Test all single donors, including holes inside iron. For larger cuts
    # combine connected boundary patches with disconnected low-field sets.
    donors=list(bits(base&~start))
    low=sorted(donors,key=lambda b:(B[632-b.bit_length()],b))[:14]
    for k in (1,2,3,4):
        cuts=set(donors) if k==1 else set(_cutouts(base,k,start,domain))
        if k>1:
            cuts.update(map(sum,combinations(low,k)))
            cuts.update(h&base for h in hedge() if (h&base).bit_count()==k and not h&start)
        # The set of legal brush centers excluding any touched by a cut.
        # An existing cell that loses every covering brush must be replaced
        # by a newly legal brush. Compute the exact test with bit sets below.
        common=sum(b for b,v in brushes.items() if not v&~base)
        loss=[]
        for cut in sorted(cuts):
            forbidden=spread(cut,brushes)
            old=common & ~forbidden
            affected=base & ~cut & spread(forbidden&common,brushes)
            missing=sum(b for b in bits(affected) if not brushes[b]&old)
            loss.append((cut,forbidden,missing))
        for more in sorted(x for x in additions if x.bit_count()==k):
            full=base|more
            extra=sum(b for b,v in brushes.items() if not v&~full and not b&common)
            possible=spread(extra,brushes)
            for cut,forbidden,missing in loss:
                if missing & ~possible:
                    continue
                valid=extra&~forbidden
                if all(brushes[x]&valid for x in bits(more|missing)):
                    yield k,cut,more


def evaluate(model,parent,observations,seen):
    base=int(parent['key'],16)
    B,raw,adjusted=terms(model,parent,observations)
    tasks={i:[] for i in range(1,5)}
    for k,cut,more in generate(base,B):
        key=keystr(base^cut^more)
        if key in seen:
            continue
        change=list(bits(cut|more))
        f,g=[round(float(sum(coef[b] for b in change)),9) for coef in (raw,adjusted)]
        tasks[k].append((f,g,key))
    # Direct check of the additive decomposition on *every* fresh single.
    if tasks[1]:
        direct=score(model,parent['key'],B,[r[2] for r in tasks[1]])
        check(np.max(np.abs(direct-[r[0] for r in tasks[1]]))<1e-9,'Score mismatch')
    return tasks


def hedge():
    d,e,f=bit(12,23),bit(11,23),bit(11,5)
    a,b,c=bit(14,8),bit(8,22),bit(8,21)
    return [d|e|a|b,d|f|a|b,e|f|a|b,d|e|f|a|b|c]


def best(rows):
    return min(rows,key=lambda r:(-float(r['force_N']),int(r['call'])))


def select(model,history,blocked,anchor,results,wave):
    """Within-wave order is fixed before any force or candidate field is available."""
    leader=best([anchor]+results)
    parents=[leader]
    if results:
        parents.append(best([r for r in results[-49:] if r['key']!=leader['key']]))
    seen=blocked|{r['key'] for r in results}
    observations=history+[(r['key'],float(r['force_N'])) for r in results]
    selected=[]
    logs=[]
    for j,parent in enumerate(parents):
        tasks=evaluate(model,parent,observations,seen)
        def append(k,item,method):
            f,g,key=item
            if key in seen:
                return False
            actions=witness(key)
            if actions is None:
                return False
            replay(dict(key=key,actions=actions))
            check(int(key,16).bit_count()==180,'Volume')
            seen.add(key)
            selected.append(dict(call=1+len(results)+len(selected),group=wave,key=key,
                                 actions=actions,parent=int(parent['call']),k=k,method=method,
                                 score_N=f,adjusted_N=g))
            return True

        logs.append(dict(wave=wave,parent=int(parent['call']),covered_fresh=[len(t) for t in tasks.values()]))
        if wave==1:
            singles=[item for item in tasks[1] if witness(item[2]) is not None]
            check(len(singles)==245 and sum(r[0]>0 for r in singles)==8,'Incumbent count')
            logs[-1].update(certified_singles=len(singles),positive_singles=8)
            for flip in hedge():
                key=keystr(int(leader['key'],16)^flip)
                k=flip.bit_count()//2
                check(append(k,next(t for t in tasks[k] if t[2]==key),'joint'),'Joint fixture')
        # Wave 1 has four predeclared joint tests, 24 frozen and 21 adjusted.
        # Later waves split 25/24 between the global and latest wave parents.
        if wave==1:
            quotas=((12,6,4,2),(3,8,6,4))
        elif j==0:
            quotas=((6,3,2,1),(2,5,4,2))
        else:
            quotas=((6,3,2,1),(2,5,3,2))
        for col,method in enumerate(('frozen','adjusted')):
            for k,n in enumerate(quotas[col],1):
                pool=sorted(tasks[k],key=lambda r:(-r[col],r[2]))
                for item in pool:
                    if append(k,item,method):
                        n-=1
                    if not n:
                        break
                # A narrow parent can run out of a class. Backfill deterministically.
                if n:
                    for other in (2,3,1,4):
                        for item in sorted(tasks[other],key=lambda r:(-r[col],r[2])):
                            if append(other,item,method):
                                n-=1
                            if not n:
                                break
                        if not n:
                            break
                check(not n,'Insufficient legal candidates')
    check(len(selected)==49,'Incorrect wave size')
    return selected,logs

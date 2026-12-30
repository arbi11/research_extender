"""Bounded local proposal search for one wave. All forces used for screening are predictions."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
import math

from plan8 import best_per_group, e_distance, key, check, replay
from plan7 import coord,midranks
from neighbor import grid,bits,witness,candidates
from select_local import predict


def singles(base):
    """Include holes in addition to boundary cuts."""
    start,_,brushes,_=grid()
    additions={b & ~base for b in brushes.values() if (b & ~base).bit_count()==1}
    for add in sorted(additions):
        full=base|add
        clipped=[b for b in brushes.values() if not b & ~full]
        for remove in bits(base & ~start):
            target=full^remove
            covered=0
            for b in clipped:
                if not b & remove:
                    covered|=b
            if target==covered:
                yield format(target,'0158x')


def sample(pool,cap):
    """Balance added patches, reserving a quarter of slots for unstratified hash order."""
    parts=defaultdict(list)
    for r in pool:
        parts[r['added']].append(r)
    groups=[sorted(parts[k],key=lambda r:(r['flux_T'],r['hash'])) for k in sorted(parts)]
    by_field=(r for step in zip_longest(*groups) for r in sorted(
        (t for t in step if t),key=lambda x:(x['flux_T'],x['hash'])))
    by_hash=iter(sorted(pool,key=lambda r:r['hash']))
    picked=set()
    for i in range(min(cap,len(pool))):
        order=by_hash if (i+1)%4==0 else by_field
        row=next(r for r in order if r['key'] not in picked)
        picked.add(row['key'])
        yield row


def neighbors_for(anchor,blocked):
    from ccore_femm import flux_from_b64
    base=key(anchor)
    field=2*flux_from_b64(anchor['flux16'])
    B={b:float(field[coord(b)]) for b in bits(base)}
    outcomes=[]
    for radius,cap in [(1,320),(2,320),(3,384)]:
        raw=singles(base) if radius==1 else candidates(anchor['key'],(radius,))
        choices=[]
        for k in raw:
            if k in blocked:
                continue
            target=int(k,16)
            peak=max(B[b] for b in bits(base & ~target))
            choices.append(dict(key=k,added=target & ~base,flux_T=peak,
                                hash=sha256(bytes.fromhex(k)).digest()))
        for c in sample(choices,cap):
            path=witness(c['key'])
            if path:
                outcomes.append(dict(group=int(anchor['group']),parent=int(anchor['call']),
                                     radius=radius,key=c['key'],actions=path,flux_T=c['flux_T']))
    check(len({key(r) for r in outcomes})==len(outcomes)>=19,'Pool too small or duplicate')
    return outcomes


def rank(rows):
    forces=midranks(float(r['pred_N']) for r in rows)
    fields=midranks((float(r['flux_T']) for r in rows),reverse=True)
    scored=[]
    for r in rows:
        f,b=float(r['pred_N']),float(r['flux_T'])
        check(math.isfinite(f) and 0<=b<=2,'Invalid rank inputs')
        score=(4*forces[f]+fields[b])/(10*(len(rows)-1))
        scored.append(dict(r,score=score))
    order=sorted(scored,key=lambda r:(-r['score'],-float(r['pred_N']),r['key']))
    return [dict(r,rank=i) for i,r in enumerate(order,1)]


def select(rows,anchor,blocked,offset):
    selected=[]
    used=set()
    donor=Counter()
    def take(options,quota,rule,cap=2):
        for r in options:
            k=r['key']
            cut=key(anchor) & ~key(r)
            if k in blocked or k in used or donor[cut]>=cap:
                continue
            if quota<=0 or len(selected)==19:
                break
            selected.append(dict(r,call=offset+len(selected)+1,rule=rule))
            used.add(k)
            donor[cut]+=1
            quota-=1
    take(rows,8,'combined')
    take(sorted(rows,key=lambda r:(-float(r['pred_N']),r['key'])),4,'force')
    for radius in (1,2,3):
        take([r for r in rows if int(r['radius'])==radius],2,'size'+str(radius))
    take(rows,19,'fill')
    take(rows,19,'relax',19)
    check(len(selected)==19,'Budget unavailable')
    return selected


def propose(a,paid):
    blocked=a.blocked|{r['key'] for r in paid}
    choices=[]
    pool=[]
    for anchor in best_per_group(paid):
        group=anchor['group']
        print('Screening group',group,'from call',anchor['call'],flush=True)
        rows=neighbors_for(anchor,blocked)
        estimate=predict(a,sorted(r['key'] for r in rows))
        ranked=rank([dict(r,pred_N=estimate[r['key']]) for r in rows])
        chosen=select(ranked,anchor,blocked,len(paid)+len(choices))
        for r in chosen:
            check(e_distance(key(anchor),key(r))==r['radius'],'Invalid distance')
            replay(r)
            blocked.add(r['key'])
        choices.extend(chosen)
        pool.extend(ranked)
        print('Group',group,'legal proposals',len(rows),'picked',len(chosen),flush=True)
    return pool,choices

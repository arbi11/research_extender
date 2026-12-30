"""Geometry-only 2 x 2 factorial. Every endpoint is locked before FEMM."""
import sys
from pathlib import Path
import random
from collections import defaultdict
from functools import lru_cache
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exp13'))
from search13 import (initialize as init13, check, read, write, digest, grid, bits,
                      bit, keystr, menus, pick, witness, distance, singles, replay)

SEED = 2026123014
N = 28
TAGS = ('notch_A','cavity_A','notch_B','cavity_B')
PIN = {'paired':'e23f4ca01b3f2e653408bec8a8196db8e136de88f8119be7699c39cccbe3f851',
       'choices':'473159c6a82a59c8f845af7bb78b0ad012a5f25ae053746f91c7decf63160c7d'}

def setup(a):
    model,history,blocked,anchor = init13(a)
    for name,sha in PIN.items():
        check(digest(a.base/'thirteen'/(name+'.csv'))==sha,'Changed history')
    blocked.update(r['key'] for r in read(a.base/'thirteen/paired.csv'))
    check(len(blocked)==244777,'Unexpected history size')
    return model,blocked,anchor

def cell(x):
    return 632-x.bit_length()

def around(x):
    u=(x<<35)|(x>>35)
    return u | (u<<1) | (u>>1) | (x<<1) | (x>>1)

def patches(base):
    # Neighbor count uses empty cells outside the design window, as in E13.
    out={'row':[],'column':[],'cavity':[]}
    for x in bits(sum(grid()[2])&~base):
        miss=around(x)&~base
        if not miss:
            out['cavity'].append(x)
        elif miss.bit_count()==1:
            if miss&((x<<35)|(x>>35)):
                out['row'].append(x)
            if miss&((x<<1)|(x>>1)):
                out['column'].append(x)
    return out

def nearby_candidates(key,orient,rng):
    # A second interior cut adds the cavity to a previously proposed notch.
    v=int(key,16)
    if not patches(v)[orient]:
        return
    start,_,brushes,_=grid()
    holes=[x for x in bits(v&~start) if not around(x)&~v]
    additions=sorted({b&~v for b in brushes.values() if (b&~v).bit_count()==1})
    rng.shuffle(holes)
    rng.shuffle(additions)
    for h in holes:
        for j in additions[:4]:
            z=v^h^j
            if all(any(not (brushes[b]&~z) for b in bits(brushes[x])) for x in bits(around(h)|j)):
                yield keystr(z)

def build(a,blocked,anchor):
    pool=menus(anchor,blocked)
    near=sorted(set(pool[2]+pool[3]+pool[4]))
    far=sorted({r['key'] for name in ('wave1','wave2')
                for r in read(a.prior/(name+'_pool.csv')) if r['key'] not in blocked
                and distance(r['key'],anchor['key'])>=4})
    used=set(blocked)
    parents,children=[],[]
    path=lru_cache(maxsize=10000)(witness)
    def try_key(k,cohort,orient):
        if k in used or any(distance(k,r['key'])<3 for r in parents):
            return False
        v=int(k,16)
        cells=patches(v)
        if not (cells[orient] and cells['cavity'] and path(k)):
            return False
        notch,cavity=cells[orient][0],cells['cavity'][0]
        # Avoid changing either recipient's immediate neighborhood with the donor.
        candidates=[]
        for donor in bits(v&~(grid()[0]|around(notch)|around(cavity))):
            edits=[keystr(v^donor^r) for r in (notch,cavity)]
            if all(e not in used and path(e) for e in edits):
                candidates.append((donor,edits))
        if len(candidates)<2:
            return False
        rng.shuffle(candidates)
        first=candidates[0]
        other=next((x for x in candidates[1:] if not around(first[0])&x[0]),None)
        if not other:
            return False
        pid=len(parents)+1
        pairs=first[1]+other[1]
        label=cohort+'_'+orient
        parents.append(pick(pid,1,k,path(k),'parent',cohort=label))
        for tag,target in zip(TAGS,pairs):
            children.append(pick(N+len(children)+1,2,target,path(target),tag,pid,label))
        used.update([k]+pairs)
        return True
    for j,(cohort,orient) in enumerate([('local','row'),('local','column'),
                                        ('family','row'),('family','column')]):
        rng=random.Random(SEED+j)
        source=list(near if cohort=='local' else far)
        rng.shuffle(source)
        count=0
        for raw in source:
            options=nearby_candidates(raw,orient,rng) if cohort=='local' else [raw]
            if any(try_key(k,cohort,orient) for k in options):
                count+=1
                if count==N//4:
                    break
        print(cohort,orient,count,flush=True)
        check(count==N//4,'Insufficient matched starts')
    check(len(used)==len(blocked)+5*N,'Duplicate')
    return parents,children

if __name__=='__main__':
    from types import SimpleNamespace
    a=SimpleNamespace(inputs=Path('inputs').resolve(),base=Path.cwd())
    model,blocked,anchor=setup(a)
    pa,ch=build(a,blocked,anchor)
    print(len(pa),len(ch))

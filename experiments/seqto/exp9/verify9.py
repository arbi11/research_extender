"""Verify the frozen 200 calls and calculate the paired, fixed-population summaries."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from math import comb,isfinite
from pathlib import Path
from statistics import mean,median
import struct
from plan9 import (HERE, COUNTS, QUOTAS, NAMES, FILES, DELTA, SOURCE, traits, read, write,
                   digest, check, sample, validate_frame, hashes)
from solve7 import check_saved, model, metrics

TOL=0.00001
RECORD=73.79336957338529
MESH='1e4dfc19dc2f7761a1b121cb3e593c050171559a76edcb705325680b433f576a'


def classify(x):
    return 'win' if x>TOL else 'loss' if x<-TOL else 'tie'


def interval(N,n,w):
    """Invert both hypergeometric tails at 1/160 each, exact integer arithmetic.

    Four strata have sampling uncertainty. 2 tails x 4 strata / 160 = 0.05.
    Return simultaneous bounds on the number of positive effects.
    """
    check(0<=w<=n<=N and n>0,'Invalid sample')
    if n==N:
        return w,w
    denom=comb(N,n)
    def lower(x):
        lo,hi=x,N-n+x
        while lo<hi:
            m=(lo+hi)//2
            tail=sum(comb(m,i)*comb(N-m,n-i) for i in range(x,min(n,m)+1))
            if 160*tail>=denom:
                hi=m
            else:
                lo=m+1
        return lo
    return lower(w),N-lower(n-w)


def summary(name,subset):
    d=[float(p['delta_N']) for p in subset]
    return dict(group=name,n=len(d),wins=sum(v>TOL for v in d),ties=sum(abs(v)<=TOL for v in d),
                losses=sum(v<-TOL for v in d),above_001=sum(v>.01 for v in d),
                above_01=sum(v>.1 for v in d),mean_N=mean(d),median_N=median(d),
                min_N=min(d),max_N=max(d),mean_before_N=mean(float(p['before_N']) for p in subset),
                mean_after_N=mean(float(p['after_N']) for p in subset))


def public(pairs):
    check(len(pairs)==100,'Pair count')
    check(Counter(p['group'] for p in pairs)==dict(zip(NAMES,QUOTAS)),'Group allocations')
    for i,p in enumerate(pairs,1):
        b,a,d=map(float,(p['before_N'],p['after_N'],p['delta_N']))
        check(int(p['pair'])==i and {int(p[t+'_call']) for t in ('before','after')}=={2*i-1,2*i},
              'Pair ordering')
        check(all(isfinite(x) and x>0 for x in (b,a)) and a-b==d and p['outcome']==classify(d),
              'Inconsistent force change')
        check(all(1<=int(p[t+'_moves'])<=75 for t in ('before','after')),'Illegal steps')
        check(0<=float(p['donor_T'])<=2 and 0<=float(p['recipient_T'])<=2,'Field range')
    check(sum(int(p['before_call'])%2 for p in pairs)==50,'Order balance')
    overall=summary('all',pairs)
    groups=[]
    for g,N,n in zip(NAMES,COUNTS,QUOTAS):
        r=summary(g,[p for p in pairs if p['group']==g])
        lo,hi=interval(N,n,r['wins'])
        groups.append(dict(r,population=N,lower_wins=lo,upper_wins=hi))
    pop=sum(COUNTS)
    rate=sum(r['population']*r['wins']/r['n'] for r in groups)/pop
    estimate=sum(r['population']*r['mean_N'] for r in groups)/pop
    weighted=dict(population=pop,estimated_win_fraction=rate,
                  lower_95=sum(r['lower_wins'] for r in groups)/pop,
                  upper_95=sum(r['upper_wins'] for r in groups)/pop,estimated_mean_N=estimate)
    neighbors=[]
    for label in ('donor_neighbors','recipient_neighbors'):
        for x in sorted({int(r[label]) for r in pairs}):
            neighbors.append(summary(label+'_'+str(x),[r for r in pairs if int(r[label])==x]))
    best=max((float(p[side+'_N']),int(p['pair']),side) for p in pairs for side in ('before','after'))
    decision=dict(calls=2*len(pairs),all_positive=overall['wins']==100,
                  worst_pair=min(pairs,key=lambda r:float(r['delta_N']))['pair'],
                  best_pair=max(pairs,key=lambda r:float(r['delta_N']))['pair'],
                  strongest_N=best[0],strongest_pair=best[1],strongest_side=best[2],
                  above_record=best[0]>RECORD+TOL,above_74=best[0]>74)
    return dict(overall=[overall],groups=groups,neighbors=neighbors,weighted=[weighted],decision=[decision])


def mesh_parts(ans,fem):
    """Check all element lines and all node positions against the first solution.

    Only the third node column (magnetic vector potential) may vary.
    """
    prefix=fem+b'[Solution]\n56457\n'
    check(ans.startswith(prefix),'Solution header or node count')
    nodes=ans[len(prefix):].split(b'\n',56457)
    elems,sep,_=nodes.pop().partition(b'\n631\n')
    check(len(nodes)==56457 and sep and elems.startswith(b'112092\n') and
          elems.count(b'\n')==112092,'Element count')
    h=sha256()
    for line in nodes:
        x,y,v,suffix=line.split(b'\t',3)
        h.update(x+b'\t'+y+b'\t'+suffix+b'\n')
    h.update(elems)
    return h.hexdigest()


def verify(work,prior):
    for name,sha in FILES.items():
        check(digest(prior/name)==sha,'Prior inputs')
    check(hashes(work)==json.loads((HERE/'lock.json').read_text()),'Lock changed')
    frame=read(work/'frame.csv')
    validate_frame(frame,prior)
    choices=read(work/'choices.csv')
    check(choices==[{k:str(v) for k,v in r.items()} for r in sample(frame)],'Different draw')
    labels=read(work/'paired.csv')
    root=work/'paired'
    check(len(labels)==len(list(root.glob('*/result.json')))==len(list(root.glob('*/charge.json')))==200,
          'Incomplete charge or readings')
    template=(prior/'native3/1/design.fem').read_text()
    packed=(work/'fields').is_dir()
    if packed:
        from fields9 import solutions
        source=iter(solutions(work))
    else:
        source=((i,(root/f'{i:03d}/design.ans').read_bytes()) for i in range(1,201))
        check(metrics(root/'001/design.ans')['mesh_sha256']==MESH,'Unexpected original mesh')
    merged={}
    common=None
    for i,(pick,row) in enumerate(zip(choices,labels),1):
        folder=root/f'{i:03d}'
        path=folder/'design.fem'
        model(path,pick['key'])
        stamp=check_saved(path,template,pick['key'],.5)
        request=dict(call=i,group=int(pick['group']),key=pick['key'],model=stamp)
        check(json.loads((folder/'charge.json').read_text())==request,'Charge')
        result=json.loads((folder/'result.json').read_text())
        check(all(result[k]==v for k,v in request.items()) and
              {k:str(v) for k,v in result.items()}==row,'Solver record')
        idx,ans=next(source)
        check(idx==i and sha256(ans).hexdigest()==row['solution'],'Different answer')
        mesh=mesh_parts(ans,path.read_bytes())
        if common is None:
            common=mesh
        check(mesh==common,'Mesh mismatch')
        field=struct.unpack('=630e',base64.b64decode(row['flux16'],validate=True))
        check(max(field)>0 and all(0<=v<=1 for v in field),'Bad field')
        merged.setdefault(int(pick['pair']),{})[pick['side']]=dict(pick,force_N=float(row['force_N']),B=field)
    check(next(source,None) is None,'Extra solution')
    data=[]
    for pair,both in merged.items():
        b,a=both['before'],both['after']
        k=int(b['key'],16)
        check((k&DELTA)==SOURCE and int(a['key'],16)==k^DELTA and b['group']==a['group'],'Not matched')
        d=a['force_N']-b['force_N']
        data.append(dict(pair=pair,group=NAMES[int(b['group'])-1],before_call=int(b['call']),
                         after_call=int(a['call']),before_moves=len(b['actions']),after_moves=len(a['actions']),
                         before_N=b['force_N'],after_N=a['force_N'],delta_N=d,outcome=classify(d),
                         **traits(k),donor_T=2*b['B'][14*35+8],recipient_T=2*b['B'][8*35+23]))
    print('Matched model, raw force, field and solution hashes for 200 calls. Mesh',common,flush=True)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','prior','out'):
        p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Use all three directories')
        data=verify(a.work,a.prior)
        tables=public(data)
        a.out.mkdir(parents=True)
        for name,rows in dict(pairs=data,**tables).items():
            write(a.out/f'{name}.csv',rows)
    else:
        base=HERE/'results'
        tables=public(read(base/'pairs.csv'))
        for name,rows in tables.items():
            check([{k:str(v) for k,v in r.items()} for r in rows]==read(base/f'{name}.csv'),'Mismatch '+name)
    print(tables['overall'][0])
    print(tables['weighted'][0])
    print(tables['decision'][0])


if __name__=='__main__':
    main()

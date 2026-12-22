"""Stress the fixed signed policies on separate archived candidate pools."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import numpy as np
from folds import archive, undirected, read, masks, check, HERE
from metric import labels, write
from direction import predict


def blocks(n,he):
    graph=[[] for _ in range(n)]
    for i,j in he:
        graph[i].append(j)
    comp={}
    for i in range(n):
        if i in comp:
            continue
        todo={i}
        while todo:
            x=todo.pop()
            comp[x]=i
            todo.update(j for j in graph[x] if j not in comp)
    return comp


def run(data,out,paths):
    for name,h in json.loads((HERE/'stress_inputs.json').read_text()).items():
        check(sha256((data/name).read_bytes()).hexdigest()==h,'Stress input drift')
    rows,_=archive(data)
    base=json.loads((data/'record.jsonl').read_text())
    base['key']=base['key'].split('@')[0]
    old=sorted(read(data/'challengers.csv'),key=lambda r:r['key'])
    pools={n:read(data/f'cache{n}.csv') for n in (625,500,375)}
    blocked=sorted({r['key'] for group in [*pools.values(),old,[base]] for r in group})
    keys=sorted(rows)
    train=[k for k,z in zip(keys,(masks(keys)@masks(blocked).T).max(1)) if z<179]
    te=undirected(train)
    check((len(blocked),len(train),len(te))==(1108,523,1028),'Wrong training data')
    te=np.vstack([te,te[:,::-1]])
    B,y=labels([rows[k] for k in train])
    tables=[]
    decisions=[]
    for exc,pool in pools.items():
        keys=[r['key'] for r in pool]
        he=undirected(keys)
        he=np.vstack([he,he[:,::-1]])
        fields,_=labels([dict(flux16=r['flux16'],force_N=1.) for r in pool])
        preds=predict(train,keys,te,he,B,y,fields)
        options=defaultdict(list)
        for r,(i,j) in enumerate(he):
            options[i].append(r)
        starts=sorted(i for i in options if len(options[i])>=2)
        comp=blocks(len(keys),he)
        f=np.array([float(r['force_N']) for r in pool])
        a,b=he.T
        for m,s in {**preds,'oracle':f[b]-f[a]}.items():
            groups=defaultdict(list)
            gains=[]
            for i in starts:
                r=max(options[i],key=lambda r:(s[r],-he[r,1]))
                j=he[r,1] if s[r]>0 else i
                gain=float(f[j]-f[i])
                groups[comp[i]].append(gain)
                gains.append(gain)
                decisions.append(dict(AT=exc,method=m,source=keys[i],choice=keys[j],gain_N=gain))
            tables.append(dict(AT=exc,method=m,layouts=len(keys),edges=len(he)//2,starts=len(starts),
                               components=len(groups),mean_N=mean(gains),
                               mean_component_N=mean(mean(g) for g in groups.values()),
                               improved=sum(v>1e-5 for v in gains),lost=sum(v< -1e-5 for v in gains),
                               sign_acc=float((np.sign(s)==np.sign(f[b]-f[a])).mean())))
    # Deliberately supply no field values for any challenger. They never serve as starts.
    keys=[base['key']]+[r['key'] for r in old]
    check(len(keys)==189 and all((int(keys[0],16)^int(k,16)).bit_count()==2 for k in keys[1:]),
          'Unexpected challenger')
    he=np.array([(0,j) for j in range(1,len(keys))])
    initial=labels([base])[0]
    predictions=predict(train,keys,te,he,B,y,initial)
    target=np.array([float(r['force_N']) for r in old])
    record=float(base['force_N'])
    check(record>max(target),'Unexpected new record')
    elite=[]
    for m,s in predictions.items():
        order=np.argsort(-s,kind='stable')
        vals=target[order]
        elite.append(dict(method=m,record_N=record,best_challenger_N=float(vals.max()),
                     false_positives=int((s>0).sum()),first_N=float(vals[0]),
                     selected_N=float(vals[0]) if s.max()>0 else record,
                     rank_of_best=int(vals.argmax()+1),best5_N=float(vals[:5].max())))
    write(out/'stress.csv',tables)
    write(out/'elite.csv',elite)
    write(paths,decisions)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','out','paths'):
        p.add_argument('--'+name,type=Path,required=True)
    run(**vars(p.parse_args()))

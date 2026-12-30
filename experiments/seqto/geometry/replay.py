"""Score frozen geometry-only policies. Unseal the evaluation labels only here."""
from collections import defaultdict,Counter
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import numpy as np
from designs import HERE, SEEDS, SWAP, read, edges, check


def write(file,rows):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def choose(s,neighbors,score,steps=3):
    path=[s]
    for _ in range(steps):
        p=path[-1]
        options=[t for t in neighbors[p] if t not in path and score[p,t]>0]
        if not options:
            break
        path.append(max(options,key=lambda t:(score[p,t],-t)))
    return path


def summary(task,method,gains,upper):
    return dict(task=task,method=method,n=len(gains),
                better=sum(int(x>1e-5) for x in gains),
                equal=sum(int(abs(x)<=1e-5) for x in gains),
                worse=sum(int(x< -1e-5) for x in gains),mean_gain_N=mean(gains),
                regret_N=mean(upper)-mean(gains),worst_N=min(gains),best_N=max(gains))


def graph_info(keys,nb,starts,split):
    seen=set()
    components=[]
    for i in keys:
        if i in seen:
            continue
        todo={i}
        nodes=set()
        while todo:
            j=todo.pop()
            nodes.add(j)
            todo.update(set(nb[j])-nodes)
        seen.update(nodes)
        components.append(nodes)
    return dict(graph=split,undirected=sum(map(len,nb.values()))//2,
                distinct_swaps=len({keys[i]^keys[j] for i in nb for j in nb[i]}),
                active=sum(bool(nb[i]) for i in keys),starts=len(starts),
                components_with_starts=sum(bool(set(starts)&c) for c in components),
                largest_component=max(map(len,components)),degree_counts=dict(Counter(len(nb[i]) for i in keys)))


def run(choices,scores,pairs,out,details):
    lock=json.loads((HERE/'inputs.json').read_text())
    check(sha256(choices.read_bytes()).hexdigest()==lock['choices.csv'],'Wrong choices')
    keys={int(r['call']):int(r['key'],16) for r in read(choices)}
    predicted=read(scores)
    methods=list(predicted[0])[2:]
    endpoints=[(int(r['source']),int(r['target'])) for r in predicted]
    truth={(i,j) for i in keys for j in keys if (keys[i]^keys[j]).bit_count()==2}
    check(len(predicted)==len(truth) and set(endpoints)==truth,'Incomplete graph')
    matrices={m:{e:float(r[m]) for e,r in zip(endpoints,predicted)} for m in methods}
    check(all(np.isfinite(list(mat.values())).all() for mat in matrices.values()), 'Bad outputs')
    # The decision functions use only the matrices and mask graph. Never update on observed test force.
    graphs=[]
    paths={}
    for split in ('full','other'):
        nb={i:sorted(j for j in keys if (i,j) in truth and (split=='full' or keys[i]^keys[j]!=SWAP))
            for i in keys}
        starts=[i for i in keys if len(nb[i])>=2]
        graphs.append((nb,starts,graph_info(keys,nb,starts,split)))
        for m,mat in matrices.items():
            for i in starts:
                paths[split,m,i]=choose(i,nb,mat)
    results=read(pairs)
    force={}
    pair_edges=[]
    for i,(a,b) in enumerate(zip(read(choices)[::2],read(choices)[1::2]),1):
        r=results[i-1]
        ids={s['side']:int(s['call']) for s in (a,b)}
        check(int(r['pair'])==i and all(int(r[k+'_call'])==v for k,v in ids.items()),'Pair identity')
        for side,idx in ids.items():
            force[idx]=float(r[side+'_N'])
        pair_edges.append((ids['before'],ids['after']))
    check(len(force)==200 and all(keys[i]^keys[j]==SWAP for i,j in pair_edges),'Pair geometry')
    decisions=[]
    table=[]
    for nb,starts,info in graphs:
        split=info['graph']
        best1=[]
        best3=[]
        for i in starts:
            reach={i}
            for t in range(3):
                reach=reach|{j for k in reach for j in nb[k]}
                if t==0:
                    best1.append(max(force[j] for j in reach)-force[i])
            best3.append(max(force[j] for j in reach)-force[i])
        for m in methods:
            g1,g3=[],[]
            for i in starts:
                path=paths[split,m,i]
                first=path[1] if len(path)>1 else i
                g1.append(force[first]-force[i])
                g3.append(force[path[-1]]-force[i])
                decisions.append(dict(graph=split,method=m,start=i,degree=len(nb[i]),
                                      path=' '.join(map(str,path)),gain1_N=g1[-1],gain3_N=g3[-1]))
            table.append(summary(split+'_1',m,g1,best1))
            table.append(summary(split+'_3',m,g3,best3))
        table.append(summary(split+'_1','oracle',best1,best1))
        table.append(summary(split+'_3','oracle',best3,best3))
    delta=[force[j]-force[i] for i,j in pair_edges]
    upper=[max(x,0.) for x in delta]
    for m in methods:
        table.append(summary('pairs',m,[d if matrices[m][e]>0 else 0. for d,e in zip(delta,pair_edges)],upper))
    table.extend([summary('pairs','always',delta,upper),
                  summary('pairs','field_1T',[d if float(r['donor_T'])<1 else 0.
                                              for d,r in zip(delta,results)],upper),
                  summary('pairs','oracle',upper,upper)])
    out.mkdir(parents=True)
    (out/'graphs.json').write_text(json.dumps([g[2] for g in graphs],indent=2)+'\n')
    write(out/'navigation.csv',[r for r in table if not r['method'].split('_')[-1].isdigit()])
    write(out/'seeds.csv',[r for r in table if r['method'].split('_')[-1].isdigit()])
    write(details,decisions)
    print(*[g[2] for g in graphs],sep='\n')
    for r in table:
        if r['task']=='full_1' and not r['method'].split('_')[-1].isdigit():
            print(r['method'],round(r['mean_gain_N'],6))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('choices','scores','pairs','out','details'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(**vars(a))

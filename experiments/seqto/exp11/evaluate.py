"""Evaluate held-out force and field changes only after committing to each move."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
from folds import FAMILIES, SWAP, checked, read, check, archive
from metric import METHODS, labels, write
from audit11 import audit

DIST=METHODS+('jepa_11','jepa_23','jepa_47')
MODELS=DIST+('direct',)


def ranks(a):
    _,inv,counts=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts+1.)/2.)[inv]


def rho(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(np.corrcoef(ranks(a),ranks(b))[0,1])


def choose(keys,edges,rows,graph):
    adj=[[] for _ in keys]
    for idx,(i,j) in enumerate(edges):
        if graph=='other' and int(keys[i],16)^int(keys[j],16)==SWAP:
            continue
        adj[i].append((j,idx,1))
        adj[j].append((i,idx,-1))
    paths={}
    for i,options in enumerate(adj):
        if len(options)<2:
            continue
        targets={}
        for m in MODELS:
            candidates=[(s*float(rows[r][m]),-j,j) for j,r,s in options]
            val,_,j=max(candidates)
            targets[m]=int(j) if val>0 else i
        paths[i]=dict(chosen=targets,legal=[j for j,r,s in options],
                      positive=[j for j,r,s in options if s*float(rows[r]['raw'])>0])
    return paths


def compare(data,scores,fine,out,private):
    book,_=archive(data)
    family=[]
    corr=[]
    precision=[]
    paths=[]
    for g in FAMILIES:
        d=checked(data,g)
        keys=d['test']
        edges=d['test_edges']
        rows=read(scores/(g+'.csv'))
        high=read(fine/(g+'.csv'))
        for tab in (rows,high):
            check([(r['source'],r['target']) for r in tab]==[(keys[i],keys[j]) for i,j in edges],
                  'Missing or duplicated edge')
        picks={name:choose(keys,edges,rows,name) for name in ('full','other')}
        precise={name:choose(keys,edges,high,name) for name in ('full','other')}
        B,y=labels([book[k] for k in keys])
        i,j=edges.T
        df=np.abs(y[j]-y[i])
        db=np.sqrt(np.mean((B[j]-B[i])**2,axis=1))
        for m in DIST:
            L=np.array([float(r['len_'+m]) for r in rows])
            L2=np.array([float(r['len_'+m]) for r in high])
            corr.append(dict(family=g,method=m,n=len(L),force_rho=rho(L,df),field_rho=rho(L,db)))
            precision.append(dict(family=g,method=m,max_abs_length_change=float(np.abs(L2-L).max()),
                changed_full=sum(v['chosen'][m]!=precise['full'][k]['chosen'][m] for k,v in picks['full'].items()),
                changed_other=sum(v['chosen'][m]!=precise['other'][k]['chosen'][m] for k,v in picks['other'].items())))
        for name,decisions in picks.items():
            nodes=list(decisions)
            for k,r in decisions.items():
                # Hindsight controls use actual force to expose separate ranking and direction limits.
                r['chosen']['oracle']=max([k]+r['legal'],key=lambda j:y[j])
                r['chosen']['sign_ceiling']=max(r['positive'],key=lambda j:y[j]) if r['positive'] else k
                r['chosen']['sign_or_stay']=max([k]+r['positive'],key=lambda j:y[j])
            u=np.array(nodes)
            base=np.array([decisions[k]['chosen']['raw'] for k in nodes])
            for m in (*MODELS,'sign_ceiling','sign_or_stay','oracle'):
                v=np.array([decisions[k]['chosen'][m] for k in nodes])
                gain=y[v]-y[u]
                change=y[v]-y[base]
                for k,l,x in zip(u,v,gain):
                    paths.append(dict(graph=name,family=g,method=m,source=keys[k],choice=keys[l],
                                      gain_N=float(x)))
                family.append(dict(graph=name,family=g,method=m,n=len(nodes),gain_N=float(gain.mean()),
                    better=int((gain>1e-5).sum()),worse=int((gain< -1e-5).sum()),stays=int((u==v).sum()),
                    vs_raw_N=float(change.mean()),switched=int((v!=base).sum()),
                    beat_raw=int((change>1e-5).sum()),lost_raw=int((change< -1e-5).sum())))
    oracle_check=audit(data,scores)
    for r in oracle_check:
        [p]=[q for q in family if all(r[k]==q[k] for k in ['graph','family','method','n'])]
        check(abs(p['gain_N']-r['gain_N'])<1e-12,'Independent audit failed')
    check(len(oracle_check)==80,'Incomplete audit')
    main=[]
    for a in family:
        graph,m=a['graph'],a['method']
        if a['family']!='A':
            continue
        fs=[r for r in family if r['graph']==graph and r['method']==m]
        n=sum(r['n'] for r in fs)
        dif=[r['vs_raw_N'] for r in fs]
        omit=[mean(dif[:i]+dif[i+1:]) for i in range(5)]
        main.append(dict(graph=graph,method=m,n=n,macro_N=mean(r['gain_N'] for r in fs),
            pooled_N=sum(r['n']*r['gain_N'] for r in fs)/n,vs_raw_N=mean(dif),
            omit_min_N=min(omit),omit_max_N=max(omit),families_ahead=sum(x>1e-5 for x in dif),
            **{k:sum(r[k] for r in fs) for k in ['better','worse','stays','switched','beat_raw','lost_raw']}))
    for m in DIST:
        entries=[r for r in corr if r['method']==m]
        corr.append(dict(family='equal_family',method=m,n=sum(r['n'] for r in entries),
            **{k:mean(r[k] for r in entries) if all(r[k] is not None for r in entries) else None
               for k in ('force_rho','field_rho')}))
    out.mkdir(parents=True)
    for name,tbl in [('families',family),('summary',main),('correlations',corr),('quadrature',precision)]:
        write(out/(name+'.csv'),tbl)
    write(private,paths)
    print('Replayed',len(paths),'choices. Independent replay agrees on all 80 main family cells.')
    for r in main:
        if r['graph']=='full':
            print(r['method'],'equal family',round(r['macro_N'],6),'pooled',round(r['pooled_N'],6))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','scores','fine','out','private'):
        p.add_argument('--'+k,required=True,type=Path)
    compare(**vars(p.parse_args()))

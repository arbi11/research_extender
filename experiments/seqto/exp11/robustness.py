"""Post-hoc numerical ties, component sensitivity and large-gain influence."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import argparse
from folds import checked, read, archive, FAMILIES, undirected,check
from metric import write, METHODS
from stress import blocks


def sensitivity(data,pilot,out):
    tables=[]
    records,_=archive(data)
    for g in FAMILIES:
        d=checked(data,g)
        keys=d['test']
        y=[float(records[k]['force_N']) for k in keys]
        for order,name in [(5,'scores'),(15,'order15'),(31,'order31')]:
            scores=read(pilot/name/(g+'.csv'))
            options=defaultdict(list)
            for r,(i,j) in zip(scores,d['test_edges']):
                check(keys[i]==r['source'] and keys[j]==r['target'],'Orientation changed')
                options[i].append((j,1,r))
                options[j].append((i,-1,r))
            for m in (*METHODS,'direct'):
                exact,rounded,averaged=[],[],[]
                tied=0
                for i,v in options.items():
                    if len(v)<2:
                        continue
                    values=[(s*float(r[m]),j) for j,s,r in v]
                    best=max(a for a,b in values)
                    exact.append(y[min(b for a,b in values if a==best)]-y[i] if best>0 else 0.)
                    top=[j for s,j in values if best-s<=1e-10]
                    tied+=int(len(top)>1 and best>1e-10)
                    rounded.append(y[min(top)]-y[i] if best>1e-10 else 0.)
                    averaged.append(mean(y[j]-y[i] for j in top) if best>1e-10 else 0.)
                tables.append(dict(family=g,method=m,order=order,n=len(exact),ties=tied,
                                  strict_N=mean(exact),tolerant_N=mean(rounded),uniform_ties_N=mean(averaged)))
    for order in (5,15,31):
        for m in (*METHODS,'direct'):
            fs=[r for r in tables if r['method']==m and r['order']==order and r['family'] in FAMILIES]
            tables.append(dict(family='equal_family',method=m,order=order,n=sum(r['n'] for r in fs),
                        ties=sum(r['ties'] for r in fs),
                        **{k:mean(r[k] for r in fs) for k in ('strict_N','tolerant_N','uniform_ties_N')}))
    write(out/'ties.csv',tables)
    differences=[]
    for exc in (625,500,375):
        keys=[r['key'] for r in read(data/f'cache{exc}.csv')]
        e=undirected(keys)
        import numpy as np
        comp=blocks(len(keys),np.vstack([e,e[:,::-1]]))
        moves={(r['source'],r['method']):float(r['gain_N']) for r in read(pilot/'stress.csv')
               if int(r['AT'])==exc}
        groups=defaultdict(list)
        for i,k in enumerate(keys):
            if (k,'raw') in moves:
                groups[comp[i]].append(moves[k,'patch_B']-moves[k,'raw'])
        all_d=[x for g in groups.values() for x in g]
        omit=[mean(x for h,ds in groups.items() if h!=b for x in ds) for b in groups]
        differences.append(dict(AT=exc,n=len(all_d),mean_N=mean(all_d),median_N=median(all_d),
                    improved=sum(x>1e-5 for x in all_d),worse=sum(x< -1e-5 for x in all_d),
                    min_N=min(all_d),max_N=max(all_d),without_best_N=mean(sorted(all_d)[:-1]),
                    without_top5_N=mean(sorted(all_d)[:-5]),components=len(groups),
                    omit_component_min_N=min(omit),omit_component_max_N=max(omit)))
    write(out/'influence.csv',differences)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','pilot','out'):
        p.add_argument('--'+k,type=Path,required=True)
    sensitivity(**vars(p.parse_args()))

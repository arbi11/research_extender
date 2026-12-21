"""Score directed edits without access to either test forces or test fields."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from designs import load, SEEDS, check
from learn import network, embed


def dot(x,y):
    return np.sum(x*y,axis=-1,keepdims=True)


def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    check(np.min(n)>1e-9,'Degenerate center or embedding')
    return x/n


def logmap(x,y):
    c=dot(x,y).clip(-1.,1.)
    check(np.min(c)>-1+1e-8,'Antipodal edit')
    v=y-c*x
    s=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*np.arctan2(s,c)/np.maximum(s,1e-15)


def transport(x,m,v):
    """Exact parallel transport along the short great circle from x to m."""
    d=1+dot(x,m)
    check(np.min(d)>1e-8,'Antipodal center')
    return v-(dot(v,m)/d)*(x+m)


def coordinates(z,edges,m):
    i,j=edges.T
    x,y=z[i],z[j]
    v=logmap(x,y)
    pt=transport(x,m,v)
    check(np.max(np.abs(dot(pt,m)))<1e-9,'Not tangent')
    check(np.max(np.abs(dot(pt,pt)-dot(v,v)))<1e-9,'Length drift')
    return {'chord':y-x, 'log':v, 'transport':pt}


def diff(z,e):
    i,j=e.T
    return z[j]-z[i]


def ridge(x,y,q):
    # A single scale-invariant penalty across representations, no intercept.
    gram=x.T@x
    penalty=.01*np.trace(gram)/64
    check(penalty>0, 'Collapsed regression')
    w=np.linalg.solve(gram+np.eye(gram.shape[0])*penalty,x.T@y)
    return q@w


def kernel(x,y):
    # For 180 occupied sites, 180 minus the dot product is relocation distance.
    return np.exp(-(180.-x@y.T)/4.)


def controls(d):
    x,q,y,e,h=[d[k] for k in ('train','test','force','train_edges','test_edges')]
    k=kernel(x,x)
    w=np.linalg.solve(k+.01*np.eye(len(k)),y-y.mean())
    return dict(mask_ridge=ridge(diff(x,e),diff(y,e),diff(q,h)),
                mask_kernel=diff(kernel(q,x)@w,h))


@torch.no_grad()
def encode(d,fit,seed):
    state=torch.load(fit/f'jepa_{seed}.pt',map_location='cpu',weights_only=True)
    check(state['seed']==seed,'Mismatched seed')
    net=network()
    x=torch.tensor(np.vstack((d['train'],d['test'])),dtype=torch.float32)-state['center']
    n=len(d['train'])
    out={}
    for which in ('initial','online'):
        net.load_state_dict(state[which])
        z=unit(embed(net,x).numpy().astype('float64'))
        out[which]=(z[:n],z[n:])
    # Held-out transition diagnostic uses endpoint geometries and no FEMM values.
    teacher=network()
    teacher.load_state_dict(state['target'])
    pred=nn.Sequential(nn.Linear(64+288,128),nn.GELU(),nn.Linear(128,64))
    pred.load_state_dict(state['predictor'])
    i,j=torch.as_tensor(d['test_edges']).T
    xi,xj=x[n:][i],x[n:][j]
    z=embed(net,xi)
    y=embed(teacher,xj)
    action=xj-xi
    def error(a):
        nxt=F.normalize(z+pred(torch.cat([z,a],dim=1)),dim=1)
        return float((nxt-y).square().sum(1).mean())
    diagnostic=dict(true_action=error(action),zero_action=error(torch.zeros_like(action)),
                    reversed_action=error(-action),identity=float((z-y).square().sum(1).mean()))
    return out,diagnostic


def predict(d,fit):
    torch.set_num_threads(1)
    scores=controls(d)
    details={}
    logs=[]
    e,h=d['train_edges'],d['test_edges']
    for seed in SEEDS:
        z,stats=encode(d,fit,seed)
        row={}
        for which,(train,test) in z.items():
            m=unit(train.mean(axis=0))
            A=coordinates(train,e,m)
            B=coordinates(test,h,m)
            prefix='random' if which=='initial' else 'jepa'
            for space in A:
                row[prefix+'_'+space]=ridge(A[space],diff(d['force'],e),B[space])
            s=np.linalg.svd(train-train.mean(0),compute_uv=False)
            p=s**2/(s@s)
            stats[prefix+'_effective_rank']=float(np.exp(-np.sum(p*np.log(np.maximum(p,1e-15)))))
            stats[prefix+'_min_cos_center']=float(np.min(train@m))
            stats[prefix+'_test_angle_rad']=float(np.mean(np.linalg.norm(B['log'],axis=1)))
        details[seed]=row
        logs.append(dict(seed=seed,**stats))
    for name in details[SEEDS[0]]:
        scores[name]=np.mean([details[s][name] for s in SEEDS],axis=0)
    for seed,row in details.items():
        for k,v in row.items():
            scores[k+'_'+str(seed)]=v
    return scores,logs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('data','fits','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    d=load(a.data)
    scores,logs=predict(d,a.fits)
    check(all(np.isfinite(x).all() for x in scores.values()), 'Invalid edge score')
    a.out.mkdir(parents=True)
    # Only publish aggregate metrics. Directed scores stay in the private archive.
    with (a.out/'scores.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['source','target',*scores])
        for r,(i,j) in enumerate(d['test_edges']):
            w.writerow([i+1,j+1,*[format(v[r],'.12g') for v in scores.values()]])
    counts={k:len(v) for k,v in d.items()}
    (a.out/'diagnostics.json').write_text(json.dumps(dict(counts=counts,seeds=logs),indent=2)+'\n')
    print(counts,flush=True)


if __name__=='__main__':
    main()

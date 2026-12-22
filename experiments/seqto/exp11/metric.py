"""Lengths induced by smooth field, force and JEPA maps on relaxed occupancies."""
import argparse
import base64
import csv
import json
from pathlib import Path
import numpy as np
import torch
from folds import FAMILIES, SEEDS, checked, masks, check
from learn import network, embed
from rank import ridge

METHODS=('raw','jepa','field','joint','force_only','hybrid')
FLOOR=.05


def labels(records):
    B=np.stack([np.frombuffer(base64.b64decode(r['flux16'],validate=True),dtype='<f2')
                for r in records]).astype('float64')*2.
    y=np.array([float(r['force_N']) for r in records])
    check(B.shape==(len(y),630) and np.isfinite(B).all() and np.all((B>=0)&(B<=2))
          and np.all(np.isfinite(y)&(y>0)),'Invalid observations')
    return B,y


def kernel(x,c):
    sq=np.sum(x*x,axis=1)[:,None]+np.sum(c*c,axis=1)[None,:]-2*x@c.T
    return np.exp(-sq/8.)


class Response:
    def __init__(self,x,B,y):
        self.centers=x
        targets=np.column_stack((B,y))
        self.mu=targets.mean(0)
        self.weights=np.linalg.solve(kernel(x,x)+.01*np.eye(len(x)),targets-self.mu)

    def __call__(self,x):
        return self.mu+kernel(x,self.centers)@self.weights

    def derivative(self,x,u):
        # d exp(-||x-c||^2/8)[u] = exp(-||x-c||^2/8) * ((c-x) dot u)/4
        slope=(u@self.centers.T-np.sum(u*x,axis=1)[:,None])/4.
        return (slope*kernel(x,self.centers))@self.weights


def read_models(fits,pool):
    models=[]
    for seed in SEEDS:
        state=torch.load(fits/f'jepa_{seed}.pt',map_location='cpu',weights_only=True)
        check(state['seed']==seed and torch.equal(state['center'],torch.tensor(pool,dtype=torch.float32).mean(0)),
              'Wrong pretraining center')
        net=network()
        net.load_state_dict(state['online'])
        net=net.double().eval().requires_grad_(False)
        models.append((net,state['center'].double()))
    return models


def speed2(response,models,x,u):
    deriv=response.derivative(x,u)
    out=[np.mean(deriv[:,:-1]**2,axis=1),deriv[:,-1]**2]
    tx,tu=torch.from_numpy(x),torch.from_numpy(u)
    for net,mu in models:
        _,v=torch.func.jvp(lambda z:embed(net,z-mu),(tx,),(tu,))
        out.append(v.square().sum(1).numpy())
    return np.stack(out,axis=1)


def quadrature(q):
    t,w=np.polynomial.legendre.leggauss(q)
    return (1+t)/2,w/2


def grid_speed(x,edges,response,models,t):
    i,j=edges.T
    u=x[j]-x[i]
    check(np.all((u*u).sum(1)==2),'Expected one relocation')
    return np.stack([speed2(response,models,x[i]+p*u,u) for p in t],axis=0)


def lengths(speeds,scale,w):
    # Squared raw speed is 1 along a one-cell relocation. Each output block
    # is normalized by its own training mean squared speed.
    normalized=speeds/scale
    b,f=normalized[:,:,0],normalized[:,:,1]
    z=normalized[:,:,2:].mean(2)
    def length(x):
        return w@np.sqrt(FLOOR+(1-FLOOR)*x)
    out=dict(raw=np.ones(len(b.T)),jepa=length(z),field=length(b),joint=length((b+f)/2),
             force_only=length(f),hybrid=length((b+f+z)/3))
    for j,seed in enumerate(SEEDS):
        out['jepa_'+str(seed)]=length(normalized[:,:,j+2])
    return out


def predict(fold,fits,order=5):
    # Only training labels are supplied to this function. Targets are hex masks.
    x,q=masks(fold['train']),masks(fold['test'])
    B,y=labels(fold['records'])
    fit=Response(x,B,y)
    models=read_models(fits,masks(fold['pool']))
    a,b=fold['train_edges'].T
    i,j=fold['test_edges'].T
    raw=ridge(x[b]-x[a],y[b]-y[a],q[j]-q[i])
    t,w=quadrature(order)
    train=grid_speed(x,fold['train_edges'],fit,models,t)
    scale=w@train.mean(axis=1)
    check(np.isfinite(scale).all() and np.all(scale>0),'Degenerate metric')
    held=grid_speed(q,fold['test_edges'],fit,models,t)
    distances=lengths(held,scale,w)
    scores={k:v*raw for k,v in distances.items()}
    predicted=fit(q)[:,-1]
    scores['direct']=predicted[j]-predicted[i]
    check(all(np.isfinite(r).all() for r in scores.values()),'Bad score')
    check(all(np.min(r)>0 for r in distances.values()),'Nonpositive length')
    check(all(np.array_equal(np.sign(s),np.sign(raw)) for k,s in scores.items() if k!='direct'),
          'Metric scale changed decision sign')
    rows=[]
    keys=fold['test']
    for r,(u,v) in enumerate(zip(i,j)):
        rows.append(dict(source=keys[u],target=keys[v],
                         **{k:float(s[r]) for k,s in scores.items()},
                         **{'len_'+k:float(s[r]) for k,s in distances.items()}))
    return rows,dict(order=order,scales=scale.tolist(),train_force_mean=float(y.mean()))


def write(path,rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(data,fits,out,order=5):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True)
    norms={}
    for g in FAMILIES:
        info=checked(data,g)
        rows,norms[g]=predict(info,fits/g,order)
        write(out/(g+'.csv'),rows)
        print(g,len(rows),'edges scored',flush=True)
    (out/'scales.json').write_text(json.dumps(norms,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','fits','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--order',type=int,default=5)
    run(**vars(p.parse_args()))

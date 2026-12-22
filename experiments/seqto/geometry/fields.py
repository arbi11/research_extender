"""Exploratory follow-up after the first replay. Reuses the same test set."""
import argparse
import base64
import csv
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from designs import load, masks, read, check, SEEDS
from learn import network, embed
from rank import unit, coordinates, ridge, diff


def field_data(root):
    rows=[r for name in ['starts','wave1','wave2','nine'] for r in read(root/(name+'.csv'))]
    y=np.stack([np.frombuffer(base64.b64decode(r['flux16'],validate=True),dtype='<f2')
                for r in rows]).astype('float32')*2.
    check(y.shape==(395,630) and np.isfinite(y).all(),'Fields')
    keys=[r['key'] for r in rows]
    check(len(set(keys))==395 and not set(keys)&{r['key'] for r in read(root/'choices.csv')},'Overlap')
    return torch.tensor(masks(keys),dtype=torch.float32),torch.from_numpy(y)


def fit(state,which,seed,X,Y):
    torch.manual_seed(seed+700)
    model=network()
    model.load_state_dict(state[which])
    head=nn.Linear(64,630)
    mu=Y.mean(0)
    sigma=Y.std(0).clamp(min=.05)
    y=(Y-mu)/sigma
    x=X-state['center']
    optimizer=torch.optim.AdamW([dict(params=model.parameters(),lr=.0005),
                                 dict(params=head.parameters(),lr=.005)],weight_decay=.0001)
    for _ in range(60):
        for i in torch.randperm(len(x)).split(64):
            z=embed(model,x[i])
            mse=(head(z)-y[i]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            mse.backward()
            optimizer.step()
    with torch.no_grad():
        yhat=head(embed(model,x))*sigma+mu
        rmse=float((yhat-Y).square().mean().sqrt())
    return model,dict(encoder=model.state_dict(),head=head.state_dict(),field_mean=mu,scale=sigma,
                      center=state['center'],train_rmse_T=rmse)


def run(data,fits,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=load(data)
    X,Y=field_data(data)
    out.mkdir(parents=True)
    e,h=d['train_edges'],d['test_edges']
    y=diff(d['force'],e)
    x=torch.tensor(np.vstack([d['train'],d['test']]),dtype=torch.float32)
    n=len(d['train'])
    predictions={}
    diagnostics=[]
    for seed in SEEDS:
        state=torch.load(fits/f'jepa_{seed}.pt',weights_only=True,map_location='cpu')
        for which,prefix in [('initial','field'),('online','jepa_field')]:
            m,model=fit(state,which,seed,X,Y)
            torch.save(model,out/f'{prefix}_{seed}.pt')
            diagnostics.append(dict(seed=seed,method=prefix,train_rmse_T=model['train_rmse_T']))
            with torch.no_grad():
                z=unit(embed(m,x-state['center']).numpy().astype('float64'))
            center=unit(z[:n].mean(0))
            train=coordinates(z[:n],e,center)
            test=coordinates(z[n:],h,center)
            for k in train:
                predictions.setdefault(prefix+'_'+k,[]).append(ridge(train[k],y,test[k]))
    scores={k:np.mean(v,axis=0) for k,v in predictions.items()}
    scores.update({k+'_'+str(seed):arr for k,v in predictions.items() for seed,arr in zip(SEEDS,v)})
    with (out/'scores.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['source','target',*scores])
        for r,(i,j) in enumerate(h):
            w.writerow([i+1,j+1,*[format(v[r],'.12g') for v in scores.values()]])
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','fits','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(**vars(p.parse_args()))

"""Train an action-conditioned JEPA using only the masks in designs.load()['pool']."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from designs import SEEDS, load, check


def network():
    return nn.Sequential(nn.Linear(288,128),nn.GELU(),nn.Linear(128,64))


def embed(net,x):
    return F.normalize(net(x),dim=-1)


def learn(pool,moves,seed,out):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    X=torch.tensor(pool,dtype=torch.float32)
    center=X.mean(0)
    X=X-center
    edges=torch.as_tensor(moves)
    online=network()
    target=deepcopy(online).requires_grad_(False)
    init=deepcopy(online.state_dict())
    predict=nn.Sequential(nn.Linear(64+288,128),nn.GELU(),nn.Linear(128,64))
    opt=torch.optim.AdamW([*online.parameters(),*predict.parameters()],lr=.002,weight_decay=.0001)
    diagnostics=[]
    for epoch in range(24):
        terms=[]
        for batch in edges[torch.randperm(len(edges))].split(512):
            i,j=batch.T
            z=embed(online,X[i])
            action=X[j]-X[i]
            next_z=F.normalize(z+predict(torch.cat([z,action],1)),dim=1)
            with torch.no_grad():
                goal=embed(target,X[j])
            mismatch=(next_z-goal).square().sum(1).mean()
            centered=8*(z-z.mean(0))
            cov=centered.T@centered/(len(batch)-1)
            spread=F.relu(.85-torch.sqrt(cov.diagonal()+1e-5)).mean()
            off=(cov-torch.diag(cov.diagonal())).square().sum()/64
            loss=mismatch+spread+.0125*off
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for s,t in zip(online.parameters(),target.parameters()):
                    t.lerp_(s,.01)
            terms.append([float(x.detach()) for x in (mismatch,spread,off)])
        diag=torch.tensor(terms).mean(0).tolist()
        check(all(math.isfinite(v) for v in diag),'Non-finite objective')
        diagnostics.append(dict(epoch=epoch+1,latent_mse=diag[0],spread_penalty=diag[1],cov_penalty=diag[2]))
    torch.save(dict(seed=seed,center=center,online=online.state_dict(),target=target.state_dict(),
                    initial=init,predictor=predict.state_dict()), out/f'jepa_{seed}.pt')
    (out/f'train_{seed}.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(seed,diagnostics[0],diagnostics[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',choices=SEEDS,required=True,type=int)
    a=p.parse_args()
    d=load(a.data)
    a.out.mkdir(parents=True,exist_ok=True)
    learn(d['pool'],d['moves'],a.seed,a.out)

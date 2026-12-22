"""Rank 1,000 s2 trajectories using predicted fields and forces only, preserving action paths."""
import argparse, csv, hashlib, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs',required=True,type=Path,help='Unpacked offline kit inputs')
p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
t=a.inputs.resolve()
assets=t/'assets'
c5=t/'book/C5'
sys.path[:0]=[str(c5/'thesis_redo'),str(c5),str(assets)]
for f in (Path(__file__).parent/'sha256_inputs.txt').read_text().splitlines():
    h,rel=f.split()
    if hashlib.sha256((assets/rel).read_bytes()).hexdigest()!=h:
        raise ValueError(rel)
from net_seqto import ActorCritic
from ccore_femm import mask_key
import c5_v3_ppo as runner
from exp2_what_if import build_guesser_classes

torch.set_num_threads(1)
torch.set_grad_enabled(False)
at=625
u=at/1000
cfg=json.loads((assets/'rebuilt/config.json').read_text())
mu=cfg['norm']
enc,head=build_guesser_classes(torch,nn,F,18,35)
ensemble=[]
for i in range(3):
    st=torch.load(assets/f'rebuilt/member_{i}.pt',weights_only=True,map_location='cpu')
    nets=(enc(2,48,(1,2,4,1,2,4)),head(48,1,8,True),nn.Sequential(nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,1,1)))
    for n,k in zip(nets,['enc','head','dec']):
        n.load_state_dict(st[k])
        n.eval()
    ensemble.append(nets)
policy=ActorCritic(in_channels=9,action_size=8)
policy.load_state_dict(torch.load(assets/'s2.pt',map_location='cpu',weights_only=True))
policy.eval()
_,curve=runner.parse_bh_curve(str(c5/'ccore_seqto_dqn.fem'))
args=SimpleNamespace(max_steps=75,reward='delta_force',flip_aug=False,seed=2,
                     sat_plane=True,mu_table=runner.MuTable(curve),penalty_norm=0.01)
cache={}
def predict(mask,excitation):
    assert excitation==at
    k=mask_key(mask)
    if k not in cache:
        force,field=[],[]
        x=torch.tensor(np.stack([mask,np.full(mask.shape,u)]),dtype=torch.float32)[None]
        for e,h,d in ensemble:
            features=e(x)
            force.append(h(features,torch.tensor([u])))
            field.append(d(features))
        f=max(0,math.exp(torch.stack(force).mean().item()*mu['force_sd']+mu['force_mu']+2*math.log(u))-.01)
        flux=(torch.stack(field).mean(0)[0,0]*mu['field_sd']+mu['field_mu']).div(2).clamp(0,1).numpy()
        cache[k]=(0.,f,flux)
    return cache[k]

env=runner.ExcEnv(args,predict,0)
env.configure(next(s for s in runner.ORDER if runner.SCEN[s]['ampere_turns']==at),1.)
finals={}
memo={}
with torch.inference_mode():
    for i in range(1000):
        noise=np.random.default_rng([2,at,i,7]).gumbel(size=(75,8)) if i else np.zeros((75,8))
        moves=[]
        obs=env.reset()
        for step in range(75):
            st=env.env
            # No allowed continuation can change the geometry once all 180 cells are used.
            if st.iron_mask.sum()==180: break
            k=(mask_key(st.iron_mask),st.pos,st.prev,step)
            if k not in memo:
                memo[k]=(env.allowed(),policy(torch.from_numpy(obs[None]))[0][0].numpy().astype(float))
            legal,logits=memo[k]
            if not legal: break
            move=legal[np.argmax((logits+noise[step])[legal])]
            moves.append(str(move))
            obs,_,done,_=env.step(move)
            if done: break
        key=mask_key(env.env.iron_mask)
        row=finals.setdefault(key,dict(key=key,pred_N=env.env.force,first_play=i,count=0,actions="".join(moves)))
        row['count']+=1
        if (i+1)%200==0: print(i+1,"plays",len(finals),"unique endings",flush=True)
ranked=sorted(finals.values(),key=lambda row:(-row['pred_N'],row['key']))
with a.out.open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(ranked[0]))
    w.writeheader()
    w.writerows(ranked)

"""Generate 3,000 s0, 3,000 s1 and 4,000 s2 trajectories using predicted fields and forces only, preserving action paths."""
import argparse, csv, hashlib, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs',required=True,type=Path,help='Unpacked offline kit inputs')
p.add_argument('--work',required=True,type=Path)
p.add_argument('--policy',type=int,choices=(0,1,2),required=True)
a=p.parse_args()
t=a.inputs.resolve()
assets=t/'assets'
c5=t/'book/C5'
sys.path[:0]=[str(c5/'thesis_redo'),str(c5),str(assets)]
for name,digest in json.loads((Path(__file__).resolve().parents[1]/'completions/kit_files.json').read_text()).items():
    if name.startswith(('assets/','book/')) and hashlib.sha256((t/name).read_bytes()).hexdigest()!=digest:
        raise ValueError(name)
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
policy.load_state_dict(torch.load(assets/f's{a.policy}.pt',map_location='cpu',weights_only=True))
policy.eval()
_,curve=runner.parse_bh_curve(str(c5/'ccore_seqto_dqn.fem'))
args=SimpleNamespace(max_steps=75,reward='delta_force',flip_aug=False,seed=a.policy,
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
memo={}
a.work.mkdir(exist_ok=True,parents=True)
nplays=(3000,3000,4000)[a.policy]
with torch.inference_mode(), (a.work/f'plays{a.policy}.csv').open('x') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['policy','play','key','iron','pred_N','actions'])
    for i in range(nplays):
        noise=np.random.default_rng([a.policy,at,i,8]).gumbel(size=(75,8)) if i else np.zeros((75,8))
        moves=[]
        obs=env.reset()
        for step in range(75):
            st=env.env
            if st.iron_mask.sum()==180:
                break
            k=(mask_key(st.iron_mask),st.pos,st.prev,step)
            if k not in memo:
                memo[k]=(env.allowed(),policy(torch.from_numpy(obs[None]))[0][0].numpy().astype(float))
            legal,logits=memo[k]
            if not legal:
                break
            move=legal[np.argmax((logits+noise[step])[legal])]
            moves.append(str(move))
            obs,_,done,_=env.step(move)
            if done:
                break
        key=mask_key(env.env.iron_mask)
        w.writerow([a.policy,i,key,int(env.env.iron_mask.sum()),env.env.force,''.join(moves)])
        if (i+1)%200==0:
            out.flush()
            print(a.policy,i+1,'plays',len(cache),'cached states',flush=True)

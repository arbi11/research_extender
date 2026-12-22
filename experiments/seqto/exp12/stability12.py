"""After E12, remove each training mask in turn. See sensitivity.md for the locked veto rule."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from diagnose12 import TRAINING
from search12 import score, occupancy, decode, WINDOW
from frame9 import check, digest, read, write

PINS={625:'5450adbd3d61f6fc5a9f7d8b441d65fce5715c2edd19433fff9790b8ff37d883',
      500:'0265661c30c8e809fcd58bdd246b0f3acdfcc21306cdf6abd3ddbab2858f58bd',
      375:'4afa288fa5234d34417a2aa0911b344de45b0eeb72f8dcaf4bf51e71fe697b57'}
OLD={625:(88,.5114109302224751),500:(110,.32054377859307603),375:(79,.26589081441623263)}


def neighbors(rows):
    keys=[int(r['key'],16) for r in rows]
    return [(i,j) for i,a in enumerate(keys) for j,b in enumerate(keys) if (a^b).bit_count()==2]


def features(src,key):
    m=occupancy(src['key'])
    d=occupancy(key)-m
    check(np.abs(d).sum()==2,'Single edits only')
    pos=(d.argmin(),d.argmax())
    def parts(x):
        z=np.pad(x.reshape(18,35),1)
        return np.hstack([z[p//35:p//35+3,p%35:p%35+3].ravel() for p in pos])
    return np.concatenate([d[WINDOW],parts(m),parts(decode(src)**2)])


def fits(train):
    pairs=neighbors(train)
    i,j=np.array(pairs).T
    x=np.stack([features(train[s],train[t]['key']) for s,t in pairs])
    y=np.array([float(r['force_N']) for r in train])
    g=x.T@x
    f=x.T@(y[j]-y[i])
    total=x.sum(0)
    # Both directions are always retained or removed together, so sum(delta F)=0.
    check(len(i)==2056 and len(y)==523,'Training data changed')
    for drop in range(-1,len(y)):
        omit=(i==drop)|(j==drop)
        z=x[omit]
        n=len(i)-len(z)
        center=(total-z.sum(0))/n
        center[:288]=0.
        gram=g-z.T@z-n*np.outer(center,center)
        rhs=f-z.T@(y[j[omit]]-y[i[omit]])
        scale=np.ones(len(center))
        for sl in [slice(288,306),slice(306,324)]:
            scale[sl]=np.sqrt(np.trace(gram[sl,sl])/(2*n))
        gram/=np.outer(scale,scale)
        gram.flat[::len(center)+1]+=.01*np.trace(gram)/64
        w=np.linalg.solve(gram,rhs/scale)/scale
        yield np.r_[w,-w@center]


def main(base,work,out):
    check(digest(base/'training.csv')==TRAINING,'Training data changed')
    W=np.stack(list(fits(read(base/'training.csv'))))
    model=json.loads((base/'policy.json').read_text())
    decisions=[]
    def evaluate(group,idx,src,dst):
        f=np.r_[features(src,dst['key']),1.]
        p=W@f
        original=score(model,src['key'],decode(src),[dst['key']])[0]
        check(abs(p[0]-original)<1e-9,'Original fit does not match')
        changes=int((p[1:]<=0).sum())
        realized=float(dst['force_N'])-float(src['force_N'])
        decisions.append(dict(group=group,idx=idx,original_N=float(original),min_N=float(p[1:].min()),
                              max_N=float(p[1:].max()),nonpositive_refits=changes,
                              original_gain_N=realized if original>0 else 0.,
                              stable_gain_N=realized if original>0 and not changes else 0.))
    paid=read(work/'paired.csv')
    for r in read(work/'choices.csv')[:196]:
        if int(r['k'])==1 and float(r['score_N'])>0:
            p,c=int(r['parent']),int(r['call'])
            evaluate('E12',c,paid[p-1 if p else 196],paid[c-1])
    for at,h in PINS.items():
        path=base/f'cache{at}.csv'
        check(digest(path)==h,'Cache changed')
        rows=read(path)
        options=defaultdict(list)
        for i,j in neighbors(rows):
            options[i].append(j)
        for i,js in sorted(options.items()):
            if len(js)<2:
                continue
            src=rows[i]
            scores=score(model,src['key'],decode(src),[rows[j]['key'] for j in js])
            best=max(range(len(js)),key=lambda z:(scores[z],-int(rows[js[z]]['key'],16)))
            evaluate(str(at),i,src,rows[js[best]])
    summary=[]
    for group in ('initial','E12','625','500','375'):
        subset=[r for r in decisions if r['group']==group or
                (group=='initial' and r['group']=='E12' and r['idx']<=49)]
        pre=np.array([r['original_gain_N'] for r in subset])
        post=np.array([r['stable_gain_N'] for r in subset])
        vetoed=[r for r in subset if r['original_N']>0 and r['nonpositive_refits']]
        if group.isdigit():
            n,old=OLD[int(group)]
            check(len(subset)==n and abs(pre.mean()-old)<1e-10,'Historical decision drift')
        summary.append(dict(group=group,n=len(subset),acted=sum(r['original_N']>0 for r in subset),
                            vetoes=len(vetoed),good_blocked=sum(r['original_gain_N']>1e-5 for r in vetoed),
                            bad_blocked=sum(r['original_gain_N']< -1e-5 for r in vetoed),
                            original_N=float(pre.mean()),stable_N=float(post.mean())))
    out.mkdir(exist_ok=True,parents=True)
    write(out/'refits.csv',decisions)
    write(out/'stability.csv',summary)
    for r in summary:
        print(r)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','work','out'):
        p.add_argument('--'+name,required=True,type=Path)
    main(**vars(p.parse_args()))

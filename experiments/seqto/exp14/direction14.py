"""Frozen local edit scores. No solver calls. All field inputs belong to parents."""
import json
from hashlib import sha256
import numpy as np
from frame14 import check, read, N, TAGS
from search12 import occupancy, WINDOW, decode, score
from stability12 import fits, features
from flux14 import _verify

ARCHIVES = [
    ('twelve', 'flux12', '1a0fdffca4076aa69515c4625aede13ef2067bbad4e9ad6d6ea43f68a1b9e044'),
    ('thirteen','flux13', '53e84db421c3896b9c7e12e3e6418dd293697173aaef5786d31ea4fac48805b3')]
METHODS = ('scalar','direction','topology','original','veto','fallback')
# Every column in blocks 0..2 is shared by both primary fits.
BLOCKS = {'topology':2, 'scalar':3, 'direction':5}


def design_features(mask, B, dst):
    """3 x 3 patches around each changed cell. Row axis x, column axis y.

    The traceless quadratic tensor does not change if the field reverses.
    Across opposite faces, use products of the normal components in iron.
    These center samples are descriptors, not surface integrals.
    """
    delta=dst-mask
    check(abs(delta).sum()==2 and not delta.sum(),'Need a single relocation')
    ids=(int(delta.argmin()),int(delta.argmax()))
    z=mask.reshape(18,35)
    def patch(a):
        pad=np.pad(a,1)
        return np.stack([pad[i//35:i//35+3,i%35:i%35+3] for i in ids])
    m=patch(z)
    x,y=patch(B[...,0]),patch(B[...,1])
    q=x*x+y*y
    orientation=np.stack((x*x-y*y,2*x*y))
    # Product keeps aligned and opposing components distinct. Also describe
    # normal field on each side, including if exactly one neighbor is air.
    bx,by=x*m,y*m
    v=np.column_stack([bx[:,0,1], bx[:,2,1], by[:,1,0],by[:,1,2]])
    bridge=np.column_stack([v[:,0]*v[:,1], v[:,2]*v[:,3],v*v])
    return [delta[WINDOW],m.ravel(),q.ravel(),orientation.ravel(),bridge.ravel()]


def train(base):
    # No use of any Experiment 14 force or geometry.
    prior={}
    for folder,fdir,stamp in ARCHIVES:
        rows=read(base/folder/'paired.csv')
        all_b=np.stack([np.load(base/fdir/f'{i:03d}.npy',allow_pickle=False)
                        for i in range(1,201)])
        check(sha256(all_b.tobytes()).hexdigest()==stamp,'Directional archive changed')
        for r,b in zip(rows,all_b):
            _verify(b, r['call'],r)
            k=r['key']
            if k in prior:
                check(np.array_equal(b,prior[k][1]) and prior[k][2]==float(r['force_N']),'Conflicting data')
            prior[k]=(occupancy(k),b,float(r['force_N']))
    check(len(prior)==393,'Training size')
    codes=[int(k,16) for k in prior]
    data=list(prior.values())
    X,Y=[],[]
    for i,(mask,B,F) in enumerate(data):
        for j,k in enumerate(codes):
            if (codes[i]^k).bit_count()==2:
                X.append(design_features(mask,B,data[j][0]))
                Y.append(data[j][2]-F)
    check(len(X)==1730 and abs(sum(Y))<1e-8,'Training edges')
    centered=[]
    config=[]
    for i,block in enumerate(zip(*X)):
        b=np.array(block)
        mu=np.zeros(b.shape[1]) if i==0 else b.mean(0)
        scale=1. if i==0 else np.sqrt(((b-mu)**2).sum()/len(b)/2)
        centered.append((b-mu)/scale)
        config.append((mu,scale))
    models={}
    # Freeze regularization to the E11 convention on the magnitude baseline.
    # Adding two directional feature groups does not change that penalty.
    penalty=.01*sum((x*x).sum() for x in centered[:3])/64
    for name,n in BLOCKS.items():
        a=np.hstack(centered[:n])
        coef=np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@Y)
        w=coef/np.hstack([np.full(len(mu),s) for mu,s in config[:n]])
        models[name]=np.r_[w, -w@np.hstack([mu for mu,_ in config[:n]])]
    return models


def freeze(models):
    return {k:[round(float(v),11) for v in a] for k,a in models.items()}


def decide(a,model,models,parents,children):
    """Use parent measurements only. children contains locked geometry and no measured forces."""
    W=np.stack(list(fits(read(a.base/'training.csv'))))
    check(W.shape==(524,325),'Refits changed')
    rows=[]
    for i,parent in enumerate(parents,1):
        check(i==int(parent['call']),'Parent order')
        field=np.load(a.work/'flux'/f'{i:03d}.npy',allow_pickle=False)
        _verify(field,i,parent)
        mask=occupancy(parent['key'])
        edits=children[4*(i-1):4*i]
        keys=[r['key'] for r in edits]
        old=score(model,parent['key'],decode(parent),keys)
        for j,r in enumerate(edits):
            check(r['method']==TAGS[j] and int(r['parent'])==i and 'force_N' not in r,'Bad decision menu')
            x=design_features(mask,field,occupancy(r['key']))
            preds={k:round(float(models[k]@np.r_[np.hstack(x[:n]),1.]),9) for k,n in BLOCKS.items()}
            vals=W@np.r_[features(parent,r['key']),1.]
            check(abs(vals[0]-old[j])<1e-9,'Reference mismatch')
            rows.append(dict(parent=i,call=int(r['call']),cohort=r['cohort'],edit=r['method'],
                             **preds,original=round(float(old[j]),9),stable=int(min(vals)>0)))
    check(len(rows)==4*N,'Missing edits')
    return rows


def selected(rows,method):
    """Return call ID, zero for stay. Lower call number breaks positive ties."""
    check(method in METHODS and len(rows)==4,'Policy or menu')
    col='original' if method in ('veto','fallback') else method
    options=[r for r in rows if float(r[col])>0 and (method!='fallback' or int(r['stable']))]
    if not options:
        return 0
    r=min(options,key=lambda r:(-float(r[col]),int(r['call'])))
    if method=='veto' and not int(r['stable']):
        return 0
    return int(r['call'])

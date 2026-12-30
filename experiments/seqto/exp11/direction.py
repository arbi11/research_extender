"""Exploratory signed, context-dependent scores with baseline-only field measurements."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
from folds import FAMILIES, SWAP, archive, checked, masks, read, check
from metric import labels, write
from rank import ridge

BLOCKS={'raw':(), 'patch':(1,), 'source_B':(2,), 'patch_B':(1,2)}


def blocks(source,target,source_B):
    # No target-field argument. Each row uses just its own initial field.
    def unpack(keys):
        buf=np.frombuffer(b''.join(bytes.fromhex(k) for k in keys),dtype='uint8')
        return np.unpackbits(buf.reshape(-1,79),axis=1)[:,:630].astype('float64')
    s,t=unpack(source),unpack(target)
    diff=t-s
    check(np.all(np.sum(np.abs(diff),axis=1)==2),'Expected one relocation')
    ij=np.stack([diff.argmin(1),diff.argmax(1)],axis=1)
    dr,dc=np.mgrid[-1:2,-1:2]
    pos=(ij[:,:,None]//35+1+dr.ravel())*37+ij[:,:,None]%35+1+dc.ravel()
    def patch(grid):
        pad=np.pad(grid.reshape(-1,18,35),((0,0),(1,1),(1,1)))
        return pad.reshape(len(grid),-1)[np.arange(len(grid))[:,None,None],pos].reshape(-1,18)
    return masks(target)-masks(source),patch(s),patch(source_B**2)


def features(keys,e,B):
    i,j=e.T
    return blocks([keys[k] for k in i],[keys[k] for k in j],B[i])


def predict(train,test,te,he,B,y,initial):
    train_parts=features(train,te,B)
    test_parts=features(test,he,initial)
    a,b=te.T
    X=[train_parts[0]]
    Q=[test_parts[0]]
    for x,q in zip(train_parts[1:],test_parts[1:]):
        m=x.mean(0)
        scale=np.sqrt(np.mean(np.sum((x-m)**2,axis=1))/2.)
        check(scale>0,'Degenerate block')
        X.append((x-m)/scale)
        Q.append((q-m)/scale)
    return {name:ridge(np.hstack([X[i] for i in (0,*idx)]),y[b]-y[a],
                       np.hstack([Q[i] for i in (0,*idx)])) for name,idx in BLOCKS.items()}


def replay(data,scores,out,detail):
    results=[]
    paths=[]
    book,_=archive(data)
    for family in FAMILIES:
        d=checked(data,family)
        train,test=d['train'],d['test']
        te,he=[np.concatenate([e,e[:,::-1]]) for e in (d['train_edges'],d['test_edges'])]
        B,y=labels(d['records'])
        # The field for a destination can only enter a different decision that starts there.
        initial,_=labels([dict(flux16=book[k]['flux16'],force_N=1.) for k in test])
        pred=predict(train,test,te,he,B,y,initial)
        ref=np.array([float(r['raw']) for r in read(scores/(family+'.csv'))])
        check(np.allclose(pred['raw'],np.r_[ref,-ref],rtol=0,atol=1e-10),'Baseline drift')
        for graph in ('full','other'):
            options=[[] for _ in test]
            for r,(i,j) in enumerate(he):
                if graph=='other' and (int(test[i],16)^int(test[j],16))==SWAP:
                    continue
                options[i].append(r)
            starts=[i for i,items in enumerate(options) if len(items)>=2]
            active=[r for items in options for r in items]
            choices={}
            for m,s in pred.items():
                picks=[]
                for i in starts:
                    r=max(options[i],key=lambda k:(s[k],-he[k,1]))
                    picks.append(int(he[r,1]) if s[r]>0 else i)
                choices[m]=np.array(picks)
            f=np.array([float(book[k]['force_N']) for k in test])
            for m,v in choices.items():
                gains=f[v]-f[starts]
                advantage=f[v]-f[choices['raw']]
                a,b=he[active].T
                sign_ok=np.sign(f[b]-f[a])==np.sign(pred[m][active])
                for i,j,value in zip(starts,v,gains):
                    paths.append(dict(family=family,graph=graph,method=m,source=test[i],
                                      target=test[j],gain_N=float(value)))
                results.append(dict(graph=graph,family=family,method=m,n=len(v),gain_N=float(gains.mean()),
                                    vs_raw_N=float(advantage.mean()),switched=int((v!=choices['raw']).sum()),
                                    beat_raw=int((advantage>1e-5).sum()),lost_raw=int((advantage< -1e-5).sum()),
                                    better=int((gains>1e-5).sum()),worse=int((gains< -1e-5).sum()),
                                    stays=int((v==starts).sum()),directed=len(active),sign_acc=float(sign_ok.mean())))
    for graph in ('full','other'):
        for m in BLOCKS:
            fs=[r for r in results if r['method']==m and r['graph']==graph]
            results.append(dict(graph=graph,family='equal_family',method=m,
                          **{k:(mean(r[k] for r in fs) if k in ('gain_N','vs_raw_N','sign_acc')
                                else sum(r[k] for r in fs)) for k in fs[0] if k not in ('graph','family','method')}))
    write(out,results)
    write(detail,paths)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','scores','out','detail'):
        p.add_argument('--'+k,type=Path,required=True)
    replay(**vars(p.parse_args()))

"""Rank previously certified one-cell alternatives with the frozen source-field model.

The command needs NumPy, a JSON model, the current mask and field, and candidate
keys. Only the current mask requires a measured field. It never calls a solver.
"""
import argparse
from base64 import b64decode
import json
from pathlib import Path
import numpy as np

WINDOW=np.array([35*i+j for i in range(15) for j in range(5,26) if not (i<9 and 11<=j<=13)])


def occupancy(key):
    raw=bytes.fromhex(key)
    bits=np.unpackbits(np.frombuffer(raw,dtype='uint8'))
    if len(raw)!=79 or raw.hex()!=key or bits.sum()!=180 or bits[WINDOW].sum()!=180:
        raise ValueError('Expected an original 180-cell C-core mask')
    return bits[:630].astype(float)


def score(model,source,field,alternatives):
    if model['schema']!='seqto11-patch-B-v1':
        raise ValueError('Unknown model')
    B=np.asarray(field,dtype=float).reshape(18,35)
    if not np.all(np.isfinite(B)&(B>=0)&(B<=2)):
        raise ValueError('Use field magnitude in tesla with the 2 T cap')
    mask=occupancy(source)
    if not alternatives or len(set(alternatives))!=len(alternatives):
        raise ValueError('Need distinct alternatives')
    delta=np.stack([occupancy(k)-mask for k in alternatives])
    if not np.all(np.abs(delta).sum(1)==2):
        raise ValueError('Every proposed change must relocate one cell')
    positions=np.column_stack([delta.argmin(1),delta.argmax(1)])
    def sample(x):
        a=np.pad(x.reshape(18,35),1)
        return np.array([np.concatenate([a[p//35:p//35+3,p%35:p%35+3].ravel()
                                         for p in loc]) for loc in positions])
    X=[delta[:,WINDOW]]
    for k,a in [('iron',mask),('field',B**2)]:
        X.append((sample(a)-np.asarray(model[k]['mean']))/model[k]['scale'])
    return np.hstack(X)@np.asarray(model['weights'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','request'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.request.read_text())
    B=2*np.frombuffer(b64decode(r['flux16'],validate=True),dtype='<f2').astype(float)
    candidates=r['candidates']
    pred=score(json.loads(a.model.read_text()),r['source'],B,candidates)
    ranked=sorted(zip(candidates,pred),key=lambda t:(-t[1],t[0]))
    print(json.dumps(dict(stay=bool(ranked[0][1]<=0),choice=r['source'] if ranked[0][1]<=0 else ranked[0][0],
        ranking=[dict(key=k,predicted_change_N=float(s)) for k,s in ranked]),indent=2))


if __name__=='__main__':
    main()

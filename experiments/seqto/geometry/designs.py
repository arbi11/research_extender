"""Load geometry-only transitions and past labels. No Experiment 10 outcomes here."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(11,23,47)
SWAP=(1<<(631-14*35-8)) | (1<<(631-8*35-23))


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def edges(keys):
    k=[int(x,16) for x in keys]
    a=np.asarray([(i,j) for i,x in enumerate(k) for j,y in enumerate(k[:i])
                  if (x^y).bit_count()==2],dtype=np.int64).reshape(-1,2)
    return np.concatenate((a,a[:,::-1]))


def masks(keys):
    data=np.frombuffer(b''.join(bytes.fromhex(k) for k in keys), np.uint8)
    bits=np.unpackbits(data.reshape(-1,79),axis=1)
    cols=[i*35+j for i in range(15) for j in range(5,26) if not (i<9 and 11<=j<=13)]
    x=bits[:,cols].astype(np.float64)
    check(np.all(x.sum(1)==180) and np.all(bits.sum(1)==180), 'Invalid iron or padding')
    return x


def load(root):
    lock=json.loads((HERE/'inputs.json').read_text())
    for name,h in lock.items():
        check(sha256((root/name).read_bytes()).hexdigest()==h,'Unexpected '+name)
    check(lock['choices.csv']==json.loads((HERE.parent/'exp10/lock.json').read_text())['choices.csv'],
          'Mismatched holdout')
    choices=read(root/'choices.csv')
    check([int(r['call']) for r in choices]==list(range(1,201)), 'Call ordering')
    test=[r['key'] for r in choices]
    omit=set(test)
    check(len(omit)==200,'Duplicate evaluation mask')
    labels={}
    parents={}
    for file in ['labels0','labels1','labels2','exp7','starts','wave1','wave2','nine']:
        for r in read(root/(file+'.csv')):
            k=r['key']
            if int(k,16).bit_count()!=180:
                continue
            check(k not in labels and k not in omit and float(r.get('mm','.5'))==.5, 'Overlap or mesh')
            if file in ('starts','wave1'):
                parents[r['call']]=k
            labels[k]=float(r.get('N',r.get('force_N')))
    train=sorted(labels)
    check(len(train)==778,'Changed training set')
    te=edges(train)
    # Symmetrize each historical one-relocation edge and pool parent-child example.
    moves={(train[i],train[j]) for i,j in te}
    for wave in ('wave1_pool.csv','wave2_pool.csv'):
        for r in read(root/wave):
            u,v=parents[r['parent']],r['key']
            if u in omit or v in omit or u==v:
                continue
            check((int(u,16)^int(v,16)).bit_count()==2*int(r['radius']), 'Parent edit distance')
            moves.update([(u,v),(v,u)])
    pool=sorted(set(train)|{k for uv in moves for k in uv})
    check(not omit.intersection(pool),'Unlabeled overlap')
    idx={k:i for i,k in enumerate(pool)}
    return dict(pool=masks(pool),train=masks(train),test=masks(test),train_edges=te,
                test_edges=edges(test),force=np.array([labels[k] for k in train]),
                moves=np.asarray([(idx[u],idx[v]) for u,v in sorted(moves)],dtype=np.int64))

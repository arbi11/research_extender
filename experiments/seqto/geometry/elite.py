"""Retrospective, held-out ranking near the record. No new FEMM calls.

Remove all Experiment 7 challengers from training and the unlabeled pool.
The reference design is known. Historical results were already public.
"""
import argparse
from pathlib import Path
import numpy as np
from designs import load, read, edges, check, masks, SEEDS
from learn import learn
from rank import predict
from replay import write


def data(root):
    # Validate all input hashes first, then rebuild both training sets without E7.
    original=load(root)
    del original
    test=sorted(r['key'] for r in read(root/'exp7.csv'))
    omit=set(test)|{r['key'] for r in read(root/'choices.csv')}
    check(len(omit)==388,'Duplicate challenge')
    labels,parents={},{}
    for f in ('labels0','labels1','labels2','starts','wave1','wave2','nine'):
        for row in read(root/(f+'.csv')):
            k=row['key']
            if int(k,16).bit_count()!=180:
                continue
            check(k not in omit,'Labeled collision')
            labels[k]=float(row.get('N',row.get('force_N')))
            if f in ('starts','wave1'):
                parents[row['call']]=k
    base=max(labels,key=labels.get)
    check(len(labels)==590 and labels[base]==73.79336957338529 and
          all((int(k,16)^int(base,16)).bit_count()==2 for k in test), 'Reference or challenger')
    train=sorted(labels)
    te=edges(train)
    moves={(train[i],train[j]) for i,j in te}
    for wave in ('wave1_pool.csv','wave2_pool.csv'):
        for row in read(root/wave):
            u,v=parents[row['parent']],row['key']
            if u not in omit and v not in omit and u!=v:
                moves.update([(u,v),(v,u)])
    pool=sorted(set(train)|{k for uv in moves for k in uv})
    check(not omit.intersection(pool),'Unlabeled collision')
    idx={k:i for i,k in enumerate(pool)}
    return test,labels[base],dict(pool=masks(pool),train=masks(train),test=masks([base]+test),
        train_edges=te,test_edges=np.array([(0,i+1) for i in range(len(test))]),
        force=np.array([labels[k] for k in train]),
        moves=np.asarray([(idx[u],idx[v]) for u,v in sorted(moves)],dtype=np.int64))


def evaluate(root,fit,out):
    test,base,d=data(root)
    scores,_=predict(d,fit)
    orders={k:np.argsort(-s,kind='stable') for k,s in scores.items()}
    # Join forces after ranking. The lexicographic tie breaker never uses historical order.
    y={r['key']:float(r['force_N']) for r in read(root/'exp7.csv')}
    target=np.array([y[k] for k in test])
    rows=[]
    for name,order in orders.items():
        values=target[order]
        first=float(values[0])
        rows.append(dict(method=name,positive=int((scores[name]>0).sum()),
            recommended_N=first if scores[name].max()>0 else base,first_N=first,
            first_rank=1+int((target>first).sum()),best5_N=float(values[:5].max()),
            best10_N=float(values[:10].max()),rank_of_best=int(values.argmax()+1),
            best_N=float(target.max()),record_N=base,reference_training_size=len(d['train']),
            training_pool=len(d['pool']),challenge_size=len(target)))
    write(out,rows)
    print(*rows[:8],sep='\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--fits',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seed',type=int,choices=SEEDS)
    mode.add_argument('--evaluate',type=Path)
    a=p.parse_args()
    if a.seed:
        _,_,d=data(a.data)
        a.fits.mkdir(parents=True,exist_ok=True)
        learn(d['pool'],d['moves'],a.seed,a.fits)
    else:
        evaluate(a.data,a.fits,a.evaluate)

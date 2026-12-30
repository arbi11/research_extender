"""Post-hoc checks that explicitly use both held-out endpoints. No deployable policy."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
from folds import FAMILIES, SWAP, archive, checked, masks, read, check
from metric import Response, labels, write
from evaluate import choose, rho


def diagnose(data,scores,out):
    book,_=archive(data)
    table=[]
    for g in FAMILIES:
        d=checked(data,g)
        rows=read(scores/(g+'.csv'))
        keys=d['test']
        x=masks(d['train'])
        t=masks(keys)
        B,y=labels(d['records'])
        model=Response(x,B,y)
        fields,f=labels([book[k] for k in keys])
        pred=model(t)
        edges=d['test_edges']
        a,b=edges.T
        check(all(keys[i]==r['source'] and keys[j]==r['target']
                  for (i,j),r in zip(edges,rows)) and len(rows)==len(edges),'Edge drift')
        change=np.abs(f[b]-f[a])
        field_delta=np.sqrt(np.mean((fields[b]-fields[a])**2,axis=1))
        est_delta=np.sqrt(np.mean((pred[b,:-1]-pred[a,:-1])**2,axis=1))
        estimate=np.abs(pred[b,-1]-pred[a,-1])
        gap=(180-(t@x.T).max(1))
        train_gap=(gap[a]+gap[b])/2
        lengths=np.array([float(r['len_field']) for r in rows])
        # Exact signs and magnitudes are privileged information. Keep them separate.
        actual_field=[dict(r,raw=float(r['raw'])*l) for r,l in zip(rows,field_delta)]
        actual_force=[dict(r,raw=float(r['raw'])*l) for r,l in zip(rows,change)]
        exact_sign=[dict(r,raw=abs(float(r['raw']))*np.sign(f[j]-f[i]))
                    for r,(i,j) in zip(rows,edges)]
        def gain(edgescores):
            choices=choose(keys,edges,edgescores,'full')
            return mean(float(f[v['chosen']['raw']]-f[i]) for i,v in choices.items())
        table.append(dict(family=g,measured_field_vs_force=rho(field_delta,change),
                    predicted_field_vs_measured=rho(est_delta,field_delta),
                    predicted_abs_force_vs_measured=rho(estimate,change),
                    field_length_vs_train_gap=rho(lengths,train_gap),
                    true_field_reweight_N=gain(actual_field),
                    true_abs_force_reweight_N=gain(actual_force),true_sign_N=gain(exact_sign)))
    table.append(dict(family='equal_family',**{k:mean(r[k] for r in table)
                for k in table[0] if k!='family'}))
    write(out,table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','scores','out'):
        p.add_argument('--'+k,type=Path,required=True)
    diagnose(**vars(p.parse_args()))

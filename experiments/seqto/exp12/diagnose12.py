"""Post-search sensitivity of the eight positive initial scores. Never used in selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from search12 import score, decode, occupancy, WINDOW, check
from frame9 import read, write, digest

TRAINING='172bc0a2c13f975c9e8d46b4e7ecedc68337508157237fac4eb9f19d164f7710'


def refit(rows):
    keys=[int(r['key'],16) for r in rows]
    pairs=[(j,i) for i,k in enumerate(keys) for j,v in enumerate(keys[:i]) if (k^v).bit_count()==2]
    i,j=np.array(pairs+[(b,a) for a,b in pairs]).T
    M=np.stack([occupancy(r['key']) for r in rows])
    B=np.stack([decode(r) for r in rows])
    F=np.array([float(r['force_N']) for r in rows])
    delta=M[j]-M[i]
    positions=np.stack([delta.argmin(1),delta.argmax(1)],axis=1)
    X=[delta[:,WINDOW]]
    model=dict(schema='seqto11-patch-B-v1')
    for name,vals in [('iron',M),('field',B**2)]:
        grid=np.pad(vals.reshape(-1,18,35),((0,0),(1,1),(1,1)))
        Z=np.array([np.concatenate([grid[src,p//35:p//35+3,p%35:p%35+3].ravel() for p in cells])
                    for src,cells in zip(i,positions)])
        m=Z.mean(0)
        scale=np.sqrt(np.mean(np.sum((Z-m)**2,axis=1))/2.)
        model[name]=dict(mean=m,scale=scale)
        X.append((Z-m)/scale)
    X=np.hstack(X)
    gram=X.T@X
    model['weights']=np.linalg.solve(gram+.01*np.trace(gram)/64*np.eye(gram.shape[0]),X.T@(F[j]-F[i]))
    return model,len(pairs),positions,M


def diagnose(base,work,out):
    check(digest(base/'training.csv')==TRAINING,'Training inputs changed')
    rows=read(base/'training.csv')
    original=json.loads((base/'policy.json').read_text())
    check(sha256('\n'.join(r['key'] for r in rows).encode()).hexdigest()==original['training_sha256'],
          'Training mask fingerprint')
    model,n,sites,train=refit(rows)
    check(len(rows)==523 and n==1028 and np.max(abs(model['weights']-original['weights']))<1e-10,
          'Original fit failed to reproduce')
    observed=read(work/'paired.csv')
    src=observed[196]
    B=decode(src)
    selected=[r for r in read(work/'choices.csv') if int(r['group'])==1 and int(r['k'])==1
              and float(r['score_N'])>0]
    targets=[r['key'] for r in selected]
    check(len(targets)==8 and all(r['parent']=='0' for r in selected),'Positive initial singles')
    original_scores=score(model,src['key'],B,targets)
    check(max(abs(original_scores-[float(r['score_N']) for r in selected]))<1e-9,'Original scores')
    change=np.stack([occupancy(k)-occupancy(src['key']) for k in targets])
    donors=change.argmin(1)
    # Only remove the rare, previously identified configurations. No new labels
    # enter training. This diagnostic is conditioned on the eight failed edits.
    keep=train[:,np.unique(donors)].min(1)>0
    reduced,remaining,_,_=refit([r for r,yes in zip(rows,keep) if yes])
    sensitivity=score(reduced,src['key'],B,targets)
    data=[]
    for q,(r,d,s,t) in enumerate(zip(selected,donors,original_scores,sensitivity)):
        obs=observed[int(r['call'])-1]
        check(obs['key']==r['key'],'Observation mismatch')
        w=model['weights']
        terms=[float(change[q,WINDOW]@w[:288])]
        for name,grid,wt in [('iron',occupancy(src['key']),w[288:306]),('field',B**2,w[306:])]:
            padded=np.pad(grid.reshape(18,35),1)
            v=np.hstack([padded[z//35:z//35+3,z%35:z%35+3].ravel() for z in (d,change[q].argmax())])
            terms.append(float((v-model[name]['mean'])@wt/model[name]['scale']))
        check(abs(sum(terms)-s)<1e-10,'Feature decomposition')
        data.append(dict(call=int(r['call']),donor_id=int(np.searchsorted(np.unique(donors),d))+1,
                         absent_training_masks=int((train[:,d]==0).sum()),
                         deletion_edges=int((sites[:,0]==d).sum()),donor_field_T=float(B[d]),
                         position_N=terms[0],iron_patch_N=terms[1],field_patch_N=terms[2],
                         predicted_N=float(s),refit_N=float(t),
                         measured_N=float(obs['force_N'])-float(src['force_N'])))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'support.csv',data)
    print(json.dumps(dict(masks=len(rows),edges=n,donors=len(set(donors)),
                          removed_masks=int((~keep).sum()),remaining_edges=remaining,
                          positive_after_refit=int((sensitivity>0).sum()),
                          mean_refit_N=float(sensitivity.mean())),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','work','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    diagnose(**vars(parser.parse_args()))

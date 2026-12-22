"""Save the single 625 AT stress-test fit in a portable JSON file and replay it."""
import json
from hashlib import sha256
from pathlib import Path
import argparse
from collections import defaultdict
import numpy as np
from folds import HERE, check, masks, archive, read, undirected
from metric import labels
from direction import features
from recommend import score


def export(data,paths,out):
    for f,h in json.loads((HERE/'stress_inputs.json').read_text()).items():
        check(sha256((data/f).read_bytes()).hexdigest()==h,'Archive mismatch')
    book,_=archive(data)
    caches={n:read(data/f'cache{n}.csv') for n in (625,500,375)}
    record=json.loads((data/'record.jsonl').read_text())
    ref=record['key'].split('@')[0]
    elite=sorted(r['key'] for r in read(data/'challengers.csv'))
    reserved={r['key'] for group in caches.values() for r in group}|set(elite)|{ref}
    keys=sorted(book)
    train=[k for k,h in zip(keys,(masks(keys)@masks(sorted(reserved)).T).max(1)) if h<179]
    e=undirected(train)
    check(len(train)==523 and len(e)==1028,'Training size')
    te=np.vstack([e,e[:,::-1]])
    B,y=labels([book[k] for k in train])
    model=dict(schema='seqto11-patch-B-v1',training_AT=625,training_masks=len(train),
               training_edges=len(e),training_sha256=sha256('\n'.join(train).encode()).hexdigest())
    raw,iron,field=features(train,te,B)
    parts=[raw]
    for name,x in [('iron',iron),('field',field)]:
        m=x.mean(0)
        scale=np.sqrt(((x-m)**2).sum(1).mean()/2)
        model[name]=dict(mean=m.tolist(),scale=float(scale))
        parts.append((x-m)/scale)
    X=np.hstack(parts)
    gram=X.T@X
    weights=np.linalg.solve(gram+.01*np.trace(gram)/64*np.eye(gram.shape[0]),X.T@(y[te[:,1]]-y[te[:,0]]))
    model['weights']=weights.tolist()
    out.mkdir(parents=True)
    (out/'policy.json').write_text(json.dumps(model,indent=2)+'\n')
    model=json.loads((out/'policy.json').read_text())
    targets={(int(r['AT']),r['source']):r['choice'] for r in read(paths) if r['method']=='patch_B'}
    for n,rows in caches.items():
        keys=[r['key'] for r in rows]
        B,_=labels(rows)
        options=defaultdict(list)
        for i,j in undirected(keys):
            options[i].append(keys[j])
            options[j].append(keys[i])
        for i,candidates in options.items():
            if len(candidates)<2:
                continue
            s=score(model,keys[i],B[i],candidates)
            best=max(range(len(s)),key=lambda z:(s[z],-int(candidates[z],16)))
            pick=candidates[best] if s[best]>0 else keys[i]
            check(pick==targets.pop((n,keys[i])),'Different portable recommendation')
    check(not targets,'Missing decisions')
    request=dict(source=ref,flux16=record['flux16'],candidates=elite)
    check(score(model,ref,labels([record])[0][0],elite).max()<=0,'Different elite decision')
    (out/'example.json').write_text(json.dumps(request,indent=2)+'\n')
    print('Portable scorer matched 277 archived decisions and the reference stay.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','paths','out'):
        p.add_argument('--'+k,type=Path,required=True)
    export(**vars(p.parse_args()))

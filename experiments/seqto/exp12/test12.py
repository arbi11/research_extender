"""Recompute public results. With --base/--work, independently test the E11 score extension and refits."""
import argparse
import json
from pathlib import Path
import numpy as np
from verify12 import HERE, read, check, summarize
from search12 import score, decode, bits, keystr
from diagnose12 import refit
from stability12 import fits, features


def public():
    results=HERE/'results'
    rows=read(results/'calls.csv')
    check(summarize(rows)==json.loads((results/'report.json').read_text()),'Incorrect report')
    check(json.loads((results/'readback.json').read_text())==
          dict(calls=200,new_solves=0,centers_per_call=630,force_exact=200,max_abs_delta_N=0.,field_exact=200),
          'Readback mismatch')
    log=read(results/'refits.csv')
    initial=read(results/'support.csv')
    check(len(initial)==8,'Size')
    for r in initial:
        ref=rows[int(r['call'])-1]
        check(float(r['measured_N'])==float(ref['delta_parent_N']) and
              abs(float(r['predicted_N'])-float(ref['score_N']))<1e-9,'Diagnosis mismatch')
    for r in read(results/'stability.csv'):
        group=r['group']
        s=[a for a in log if a['group']==group or
           (group=='initial' and a['group']=='E12' and int(a['idx'])<=49)]
        check(len(s)==int(r['n']),'Wrong stability size')
        before=np.array([float(a['original_gain_N']) for a in s])
        after=np.array([float(a['stable_gain_N']) for a in s])
        moved=np.array([float(a['original_N'])>0 for a in s])
        veto=moved & np.array([int(a['nonpositive_refits'])>0 for a in s])
        check(moved.sum()==int(r['acted']) and veto.sum()==int(r['vetoes']),'Wrong action counts')
        check(np.array_equal(after,np.where(veto,0.,before)),'Wrong veto')
        check(abs(before.mean()-float(r['original_N']))<1e-12 and
              abs(after.mean()-float(r['stable_N']))<1e-12,'Mean gain')
        check((before[veto]>1e-5).sum()==int(r['good_blocked']) and
              (before[veto]<-1e-5).sum()==int(r['bad_blocked']),'Gain count')
    print('Public checks passed')


def private(base,work):
    paid=read(work/'paired.csv')
    model=json.loads((base/'policy.json').read_text())
    for r in read(work/'choices.csv')[:196]:
        src=paid[int(r['parent'])-1] if int(r['parent']) else paid[196]
        a,b=int(src['key'],16),int(r['key'],16)
        remove=list(bits(a&~b))
        add=list(bits(b&~a))
        for order in (add,add[::-1]):
            keys=[keystr(a^i^j) for i,j in zip(remove,order)]
            pred=score(model,src['key'],decode(src),keys).sum()
            check(abs(pred-float(r['score_N']))<1e-9,'Score extension')
    train=read(base/'training.csv')
    src=paid[196]
    targets=[r['key'] for r in paid[4:12]]
    X=np.stack([np.r_[features(src,k),1.] for k in targets])
    for index,w in enumerate(fits(train),-1):
        if index in [-1,0,87,211,522] or (X@w<0).any():
            subset=[r for j,r in enumerate(train) if j!=index]
            trial=refit(subset)[0]
            direct=score(trial,src['key'],decode(src),targets)
            check(np.max(abs(direct-X@w))<1e-9,'Leave-one-out calculation')
    print('All E12 score decompositions and selected direct refits passed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','work'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    public()
    if a.base or a.work:
        check(a.base and a.work,'Supply both private paths')
        private(a.base,a.work)

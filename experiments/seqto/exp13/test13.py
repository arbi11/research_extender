"""Recompute all 80 decisions, direct influential refits, and the leave-one-start-out range."""
import argparse
from pathlib import Path
import json
from statistics import mean
import numpy as np

from verify13 import HERE,check,summarize,read
from search13 import fits,features,decode,score
from diagnose12 import refit


def public():
    root=HERE/'results'
    decisions=read(root/'paired.csv')
    calls=read(root/'calls.csv')
    report=json.loads((root/'report.json').read_text())
    check(summarize(calls,decisions)==report,'Changed summary')
    adv=[float(d['advantage_N']) for d in decisions]
    omitted=[mean(adv[:i]+adv[i+1:]) for i in range(len(adv))]
    print('Omitting one start',min(omitted),max(omitted),'negative',sum(y<0 for y in omitted))
    contexts=read(root/'context.csv')
    check(len(contexts)==80,'Missing edit')
    for c,d in zip(contexts,decisions):
        check(c['parent']==d['parent'] and c['child']==d['child'] and
              c['delta_N']==d['original_gain_N'] and int(c['veto'])==1-int(d['gated_move']),'Context change')
    print('Original and checked gains',report['paired']['original_N'],report['paired']['gated_N'])
    for method in ('joint','conservative','explore'):
        sub=[float(r['force_N']) for r in calls if r['method']==method]
        print(method,len(sub),max(sub))


def private(base,work):
    obs=read(work/'paired.csv')
    decisions=read(work/'decisions.csv')
    train=read(base/'training.csv')
    X=np.stack([np.r_[features(obs[i],d['top_key']),1.] for i,d in enumerate(decisions)])
    W=np.stack(list(fits(train)))
    scores=X@W.T
    checked=set([-1,0,127,522])
    for i,d in enumerate(decisions):
        s=scores[i]
        check(max(abs(s[0]-float(d['original_N'])),abs(s[1:].min()-float(d['lowest_N'])),
                  abs(s[1:].max()-float(d['highest_N'])))<1e-9,'Refit range')
        checked.update(np.flatnonzero(s[1:]<=0).tolist())
        check(int(d['nonpositive'])==int((s[1:]<=0).sum()),'Veto count')
    # Rebuild the design matrix and normalization directly for every influential
    # deletion and three controls. Compare with the sufficient-statistics method.
    for j in sorted(checked):
        model=refit([r for k,r in enumerate(train) if k!=j])[0]
        for i,d in enumerate(decisions):
            src=obs[i]
            direct=score(model,src['key'],decode(src),[d['top_key']])[0]
            check(abs(direct-scores[i,j+1])<1e-9,'Direct fit mismatch')
    print('Directly reconstructed',len(checked),'fits for 80 choices, including every veto.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','work'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    public()
    if a.base or a.work:
        check(a.base and a.work,'Specify both private paths')
        private(a.base,a.work)

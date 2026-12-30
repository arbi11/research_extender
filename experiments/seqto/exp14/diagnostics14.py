"""Exploratory comparisons. These were designed after the prospective results.

Default mode uses public tables and the standard library. Private export mode
needs the saved fields plus NumPy. Neither mode invokes the solver.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from report14 import HERE, TAGS, TOL, RECORD, load, require, summarize, evaluate


def extract(a):
    from frame14 import read, write, digest
    from search12 import occupancy
    from flux14 import _verify
    import numpy as np
    w=a.work
    ds=read(w/'paired.csv')
    choices=read(w/'choices.csv')
    saved=read(w/'decisions.csv')
    paired,_=evaluate(a.folder)
    ranks=[]
    for i,summary in enumerate(paired,1):
        src=ds[i-1]
        m=occupancy(src['key'])
        v=np.load(w/'flux'/f'{i:03d}.npy',allow_pickle=False)
        b=np.hypot(v[...,0],v[...,1]).ravel()
        edits=ds[28+4*(i-1):28+4*i]
        diffs=[occupancy(x['key'])-m for x in edits]
        d=[b[x.argmin()] for x in diffs]
        r=[b[x.argmax()] for x in diffs]
        require(d[0]==d[1] and d[2]==d[3] and r[0]==r[2] and r[1]==r[3],'Incomplete cross')
        ranks.append(dict(parent=i,lower_donor='A' if d[0]<=d[2] else 'B',
                          higher_recipient='notch' if r[0]>=r[1] else 'cavity'))
        require(all(summary[k+'_call']==int(c) for k,c in saved[i-1].items()
                    if k!='parent'),'Decision mismatch')
    write(a.folder/'ranks.csv',ranks)
    reference=read(a.base/'thirteen/paired.csv')[196]
    hist=[]
    for n,folder in [(12,'twelve'),(13,'thirteen')]:
        for x in read(a.base/folder/'paired.csv')[:196]:
            if (int(x['key'],16)^int(reference['key'],16)).bit_count()==2:
                hist.append(dict(experiment=n,call=x['call'],delta_N=float(x['force_N'])-RECORD))
    write(a.folder/'historical_singles.csv',hist)
    for i,x in enumerate(ds,1):
        field=w/'flux'/f'{i:03d}.npy'
        v=np.load(field,allow_pickle=False)
        _verify(v,i,x)
        info=json.loads(field.with_suffix('.json').read_text())
        require(digest(field)==info['bxby_sha256'] and info['call']==i
                and info['force_N']==float(x['force_N']) and info['solution']==x['solution']
                and info['model']==x['model'],'Readback mismatch')
        if i>196:
            j=int(choices[i-1]['parent'])
            old=w/'flux'/f'{j:03d}.npy' if j else a.base/'flux13/197.npy'
            require(old.read_bytes()==field.read_bytes(),'Repeat vector mismatch')
    with (a.folder/'readback.json').open('x') as f:
        json.dump(dict(forces_exact=len(ds),quantized_magnitudes_exact=630*len(ds),
                       vector_arrays_exact_repeats=len(ds)-196,additional_analyses=0),f,indent=2)
        f.write('\n')


def diagnose(folder):
    rows,_=evaluate(folder)
    ranks=load(folder/'ranks.csv')
    require(len(ranks)==len(rows),'Rank count')
    changes={'recipient':[],'donor':[],'both_or_stay':[]}
    for i,(x,r) in enumerate(zip(rows,ranks),1):
        require(i==int(r['parent']),'Row id')
        tag=r['higher_recipient']+'_'+r['lower_donor']
        x['rule_N']=x[tag+'_N']
        x['rule_call']=29+4*(i-1)+TAGS.index(tag)
        x['rule_minus_direction_N']=x['rule_N']-x['direction_N']
        a,b=x['scalar_call'],x['direction_call']
        if a!=b:
            k={1:'recipient',2:'donor'}.get(abs(a-b),'both_or_stay')
            if not min(a,b) or (a-29)//2!=(b-29)//2 and abs(a-b)==1:
                k='both_or_stay'
            changes[k].append(x['direction_minus_scalar_N'])
    diffs=[x['direction_minus_scalar_N'] for x in rows]
    strongest=sorted(rows,key=lambda x:-x['start_N'])[:7]
    peak=sorted(rows,key=lambda x:-x['rule_minus_direction_N'])[0]
    hist=load(folder/'historical_singles.csv')
    a=[x['rule_N'] for x in rows]
    return dict(
        decomposition={k:dict(count=len(v),net_N=sum(v),share=sum(v)/sum(diffs)) for k,v in changes.items()},
        top_two_share=sum(sorted(diffs)[-2:])/sum(diffs),without_top_two_N=mean(sorted(diffs)[:-2]),
        strongest_seven=dict(ids=[x['parent'] for x in strongest],
                             mean_N={k:mean(x[k+'_N'] for x in strongest)
                                     for k in ('rule','direction','scalar','oracle','direction_minus_scalar')}),
        start_range_N=[min(x['start_N'] for x in rows),max(x['start_N'] for x in rows)],
        heuristic=dict(**summarize(a),oracle_ties=sum(x['oracle_N']-x['rule_N']<=TOL for x in rows),
                       regret_N=mean(x['oracle_N']-x['rule_N'] for x in rows),
                       relative=summarize([x['rule_minus_direction_N'] for x in rows]),
                       largest_advantage_parent=peak['parent'],
                       largest_share=peak['rule_minus_direction_N']/sum(x['rule_minus_direction_N'] for x in rows),
                       without_largest_N=mean(x['rule_minus_direction_N'] for x in rows if x!=peak)),
        selected_historical_singles=summarize([float(x['delta_N']) for x in hist]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE/'results')
    p.add_argument('--base',type=Path)
    p.add_argument('--work',type=Path)
    p.add_argument('--export',action='store_true')
    a=p.parse_args()
    if a.export:
        require(a.base and a.work,'Provide base and work directories')
        extract(a)
    d=diagnose(a.folder)
    path=a.folder/'diagnostics.json'
    if a.export:
        with path.open('x') as f:
            json.dump(d,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        require(json.loads(path.read_text())==d,'Diagnostic mismatch')
    print('Exploratory rule mean (N)',d['heuristic']['mean_N'])

"""Verify the original mesh, action traces, paid calls and confirmations. No solves."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from plan12 import HERE, initialize, check, read, write, replay, digest
from search12 import decode
from verify9 import mesh_parts, RECORD, TOL
from solve7 import model, check_saved
from fields9 import solutions

MESH='baf392d049a927723f421b5eb314b169772fc59b6b6b45af0b7cfe7a5d568b63'


def verified(a):
    _,_,seen,anchor=initialize(a)
    work=a.work
    picks,labels=read(work/'choices.csv'),read(work/'paired.csv')
    check(len(labels)==len(picks)==len(list(work.rglob('charge.json')))==
          len(list(work.rglob('result.json')))==200,'Call count')
    check(len({r['key'] for r in picks[:196]})==196 and not (seen&{r['key'] for r in picks[:196]}),
          'Duplicate or historical key')
    template=(a.prior/'native3/1/design.fem').read_text()
    root=work/'paired'
    data=iter(solutions(work)) if (work/'fields').is_dir() else (
         (i,(root/f'{i:03d}/design.ans').read_bytes()) for i in range(1,201))
    previous=[anchor]
    ledger=[]
    for i,(p,row) in enumerate(zip(picks,labels),1):
        folder=root/f'{i:03d}'
        path=folder/'design.fem'
        wave=min(5,(i-1)//49+1)
        check(i==int(p['call']) and int(p['group'])==wave,'Selection order')
        replay(p)
        model(path,p['key'])
        stamp=check_saved(path,template,p['key'],.5)
        request=dict(call=i,group=wave,key=p['key'],model=stamp)
        check(json.loads((folder/'charge.json').read_text())==request,'Wrong charge')
        raw=json.loads((folder/'result.json').read_text())
        check(all(raw[k]==v for k,v in request.items()) and
              {k:str(v) for k,v in raw.items()}==row,'Saved result mismatch')
        idx,ans=next(data)
        check(idx==i and sha256(ans).hexdigest()==row['solution'],'Solution hash')
        check(mesh_parts(ans,path.read_bytes())==MESH,'Mesh or model drift')
        field=decode(row)
        force=raw['force_N']
        check(len(field)==630 and all(0<=x<=2 for x in field) and max(field)>0
              and math.isfinite(force) and force>0,'Invalid field or force')
        parent=int(p['parent'])
        check(0<=parent<=49*(wave-1),'Lookahead')
        src=previous[parent]
        delta=force-src['force_N']
        k=int(p['k'])
        check((int(src['key'],16)^int(row['key'],16)).bit_count()==2*k,'Wrong edit size')
        if wave==5:
            check(k==0 and abs(delta)<=TOL and row['flux16']==src['flux16'],'Repeat mismatch')
            if parent:
                check(all(row[k]==src[k] for k in ('model','solution')),'Nonidentical solution')
        else:
            check(1<=k<=4,'Wrong search edit')
        previous.append(raw)
        ledger.append(dict(call=i,wave=wave,method=p['method'],parent=parent,k=k,
                           steps=len(p['actions']),score_N=p['score_N'],adjusted_N=p['adjusted_N'],
                           force_N=force,delta_parent_N=delta,delta_record_N=force-RECORD))
    check(next(data,None) is None,'Extra solution')
    print('Verified 200 charges, original models, mesh, field ranges and solutions.',flush=True)
    return ledger


def summarize(rows):
    check([int(r['call']) for r in rows]==list(range(1,201)),'Wrong call numbers')
    search=rows[:196]
    check(Counter(int(r['wave']) for r in search)=={i:49 for i in range(1,5)},'Wave sizes')
    leaders=sorted(search,key=lambda r:(-float(r['force_N']),int(r['call'])))[:3]
    check([int(r['parent']) for r in rows[196:]]==[0]+[int(r['call']) for r in leaders],'Repeat order')
    forces=[RECORD]+[float(r['force_N']) for r in rows]
    for r in rows:
        i=int(r['call'])
        check(forces[i]-forces[int(r['parent'])]==float(r['delta_parent_N']) and
              forces[i]-RECORD==float(r['delta_record_N']),'Wrong delta')
    def stats(part):
        top=max(part,key=lambda r:float(r['force_N']))
        d=[float(r['delta_parent_N']) for r in part]
        predicted=[r for r in part if float(r['score_N'])>0]
        return dict(n=len(part),best_call=int(top['call']),best_N=float(top['force_N']),
                    parent_wins=sum(v>TOL for v in d),median_delta_N=median(d),
                    frozen_positive=len(predicted),positive_wins=sum(
                    float(r['delta_parent_N'])>TOL for r in predicted))
    def subset(field,key):
        return [r for r in search if str(r[field])==str(key)]
    gain=forces[int(leaders[0]['call'])]-RECORD
    confirmed=forces[198]-forces[197]
    check(max(abs(float(r['delta_parent_N'])) for r in rows[196:])<=TOL,'Repeat errors')
    first=[r for r in search if int(r['wave'])==1 and int(r['k'])==1 and float(r['score_N'])>0]
    check(len(first)==8,'Incorrect initial challenges')
    return dict(calls=200,record_N=RECORD,baseline_check_N=forces[197],
                search=stats(search),gain_N=gain,confirmed_gain_N=confirmed,
                new_record=gain>TOL and confirmed>TOL,reached_74=forces[198]>=74,
                over_record=sum(v>RECORD+TOL for v in forces[1:197]),
                repeats=[dict(search_call=int(r['parent']),repeat_call=int(r['call']),
                              force_N=float(r['force_N']),difference_N=float(r['delta_parent_N']))
                         for r in rows[197:]],
                first_positive_singles=dict(**stats(first),mean_predicted_N=mean(float(r['score_N']) for r in first),
                                            mean_actual_N=mean(float(r['delta_parent_N']) for r in first)),
                waves=[stats(subset('wave',i)) for i in range(1,5)],
                by_size={str(i):stats(subset('k',i)) for i in range(1,5)},
                methods={m:stats(subset('method',m)) for m in ('frozen','adjusted','joint')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','base','work','out'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Supply all four options for a full verification')
        rows=verified(a)
        report=summarize(rows)
        a.out.mkdir(parents=True)
        write(a.out/'calls.csv',rows)
        (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    else:
        report=summarize(read(HERE/'results/calls.csv'))
        check(report==json.loads((HERE/'results/report.json').read_text()),'Public report changed')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

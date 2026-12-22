"""Verify the original mesh, action traces, paid calls and confirmations. No solves."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from search13 import HERE, initialize, check, read, write, replay, digest, distance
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
        wave=int(p["group"])
        check(i==int(p['call']) and 1<=wave<=5,'Selection order')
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
        check(0<=parent<i,'Future parent')
        if wave==5:
            src=previous[parent]
            check(row['key']==src['key'] and abs(force-src['force_N'])<=TOL and
                  row['flux16']==src['flux16'],'Repeat mismatch')
            if parent:
                check(all(row[k]==src[k] for k in ('model','solution')),'Nonidentical solution')
        previous.append(raw)
        ledger.append(dict(call=i,stage=wave,method=p['method'],parent=parent,cohort=p['cohort'],
                           steps=len(p['actions']),from_record=distance(row['key'],anchor['key']),
                           model_delta_N=p['mean_N'],model_sd_N=p['sd_N'],
                           force_N=force,delta_record_N=force-RECORD))
    check(next(data,None) is None,'Extra solution')
    decisions=[]
    seen_children=set()
    for i,d in enumerate(read(work/'decisions.csv'),1):
        child=int(d['child'])
        check(i==int(d['parent']) and i<=80 and d['cohort']==picks[i-1]['cohort'],'Parent mismatch')
        check(distance(labels[i-1]['key'],d['top_key'])==1,'Invalid relocation')
        replay(dict(key=d['top_key'],actions=d['top_actions']))
        if child:
            check(child>80 and previous[child]['group']==2 and previous[child]['key']==d['top_key'],
                  'Child not measured')
            seen_children.add(child)
        u=float(previous[i]['force_N'])
        v=float(previous[child]['force_N']) if child else u
        decisions.append(dict(parent=i,cohort=d['cohort'],child=child,raw_move=int(d['raw_move']),
                              gated_move=int(d['gated_move']),original_N=d['original_N'],
                              lowest_N=d['lowest_N'],highest_N=d['highest_N'],
                              nonpositive=int(d['nonpositive']),start_N=u,original_gain_N=v-u,
                              gated_gain_N=(v-u)*int(d['gated_move']),
                              advantage_N=(u-v) if child and not int(d['gated_move']) else 0.))
    check(seen_children=={r['call'] for r in previous[1:] if r['group']==2},'Unmatched child')
    print('Verified all charges, paths, models, field ranges, meshes and answers.',flush=True)
    return ledger,decisions


def stats(rows):
    raw=[float(d['original_gain_N']) for d in rows]
    checked=[float(d['gated_gain_N']) for d in rows]
    diff=[g-b for g,b in zip(checked,raw)]
    j=max(range(len(rows)),key=lambda j:abs(diff[j]-mean(diff)))
    return dict(n=len(rows),start_mean_N=mean(float(d['start_N']) for d in rows),
                original_moves=sum(int(d['raw_move']) for d in rows),
                gated_moves=sum(int(d['gated_move']) for d in rows),
                original_N=mean(raw),gated_N=mean(checked),advantage_N=mean(diff),
                median_advantage_N=median(diff),
                original_wins=sum(v>TOL for v in raw),original_losses=sum(v< -TOL for v in raw),
                gated_wins=sum(v>TOL for v in checked),gated_losses=sum(v< -TOL for v in checked),
                losses_avoided=sum(v>TOL for v in diff),gains_missed=sum(v< -TOL for v in diff),
                saved_N=sum(v for v in diff if v>TOL),forgone_N=-sum(v for v in diff if v< -TOL),
                most_influential=int(rows[j]['parent']),without_most_influential_N=mean(diff[:j]+diff[j+1:]))


def summarize(calls,decisions):
    check([int(r['call']) for r in calls]==list(range(1,201)),'Budget')
    check([int(r['parent']) for r in decisions]==list(range(1,81)),'Missing decision')
    f=[RECORD]+[float(r['force_N']) for r in calls]
    u=len({int(r['child']) for r in decisions}-{0})
    check([int(c['stage']) for c in calls]==[1]*80+[2]*u+[3]*((116-u)//2)+[4]*((117-u)//2)+[5]*4,
          'Phase budget')
    check(Counter(d['cohort'] for d in decisions)==dict(local2=20,local3=20,**{'family'+str(i):8 for i in range(1,6)}),
          'Cohort sizes')
    for d in decisions:
        i,j=int(d['parent']),int(d['child'])
        move,gate=int(d['raw_move']),int(d['gated_move'])
        check(move==int(j!=0)==int(float(d['original_N'])>0) and gate==int(move and not int(d['nonpositive'])),
              'Wrong decision')
        check(0<=int(d['nonpositive'])<=523 and (float(d['lowest_N'])>0)==(int(d['nonpositive'])==0),
              'Sign count')
        delta=f[j]-f[i] if j else 0.
        check(f[i]==float(d['start_N']) and delta==float(d['original_gain_N']) and
              delta*gate==float(d['gated_gain_N']) and delta*(gate-1)==float(d['advantage_N']),
              'Policy force mismatch')
    top=sorted(range(1,197),key=lambda i:(-f[i],i))[:3]
    check([int(c['parent']) for c in calls[196:]]==[0]+top,'Wrong repeats')
    check(all(abs(f[i]-f[j])<=TOL for i,j in enumerate([0]+top,197)),'Repeat mismatch')
    def peak(indices):
        i=max(indices,key=lambda i:f[i])
        return dict(call=i,force_N=f[i],gap_N=f[i]-RECORD)
    cohorts={c:stats([r for r in decisions if r['cohort'].startswith(c)]) for c in
             ['local','family','local2','local3']+['family'+str(i) for i in range(1,6)]}
    def chosen(flag):
        return peak([int(r['child']) if int(r[flag]) else int(r['parent']) for r in decisions])
    return dict(calls=200,unique_fresh=196,unique_children=u,search_calls=116-u,
                record_N=RECORD,record_check_N=f[197],best=peak(range(1,197)),
                best_parent=peak(range(1,81)),best_raw_choice=chosen('raw_move'),
                best_gated_choice=chosen('gated_move'),best_search=peak(range(81+u,197)),
                record_beaten=f[top[0]]>RECORD+TOL and f[198]>f[197]+TOL,reached_74=f[198]>=74,
                confirmations=[dict(original=i,repeat=j,force_N=f[j],difference_N=f[j]-f[i])
                               for j,i in enumerate([0]+top,197)],
                paired=stats(decisions),cohorts=cohorts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','base','work','out'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Supply all four paths')
        ledger,rows=verified(a)
        result=summarize(ledger,rows)
        a.out.mkdir(parents=True)
        write(a.out/'calls.csv',ledger)
        write(a.out/'paired.csv',rows)
        (a.out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        out=HERE/'results'
        result=summarize(read(out/'calls.csv'),read(out/'paired.csv'))
        check(result==json.loads((out/'report.json').read_text()),'Public statistics changed')
    print(json.dumps({k:v for k,v in result.items() if k!='cohorts'},indent=2))


if __name__=='__main__':
    main()

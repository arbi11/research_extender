"""Reconcile the 200 force readings. Without options, audit the public tables."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from solve7 import HERE, LEVELS, jobs, check_saved, metrics, model
from study import check, digest, read, write
from validate import cells

TOL=1e-5
PHASES=('initial','search','final')


def reconcile(prior,work):
    template=(prior/'native3/1/design.fem').read_text()
    picks=read(work/'picks.csv')
    anchor=cells(read(prior/'labels3.csv')[1]['key'])
    donors={}
    paths=set()
    for r in picks:
        state=cells(r['key'])
        i,j=int(r['remove_r']),int(r['remove_c'])
        check(len(state)==180 and anchor-state=={(i,j)} and
              state-anchor=={(int(r['add_r']),int(r['add_c']))},'Wrong exchange')
        kind='interior' if {(i+1,j),(i-1,j),(i,j+1),(i,j-1)}<=anchor else 'boundary'
        check(kind==r['kind'] and 1<=len(r['actions'])<=75,'Removal type or controller length')
        paths.add(r['key'])
    check(len(paths)==188,'Repeated layout')
    output=[]
    for phase in PHASES:
        tasks=jobs(prior,work,phase)
        raw=read(work/(phase+'.csv'))
        root=work/phase
        check(len(tasks)==len(raw)==len(list(root.glob('*/charge.json')))==
              len(list(root.glob('*/result.json'))),'Call count')
        for task,data in zip(tasks,raw):
            n,tag,key,h=task
            folder=root/f'{n:03d}'
            charge=json.loads((folder/'charge.json').read_text())
            result=json.loads((folder/'result.json').read_text())
            path=folder/'design.fem'
            ans=folder/'design.ans'
            input_hash=check_saved(path,template,key,h)
            model(path,key)
            check(charge==dict(call=n,tag=tag,key=key,mm=h,model=input_hash) and
                  all(result[k]==v for k,v in charge.items()),'Charge discrepancy')
            check(data=={k:str(v) for k,v in result.items()},'Raw result discrepancy')
            if ans.exists():
                check(digest(ans)==result['solution'],'Changed solution')
            if phase!='search':
                check(ans.exists() and all(result[k]==v for k,v in metrics(ans).items()),'Mesh audit')
            row={k:result[k] for k in ('call','tag','mm','force_N')}
            choice=picks[n-7] if phase=='search' else {}
            row['rank']=choice.get('rank','')
            if choice:
                rc=(choice['remove_r'],choice['remove_c'])
                row['donor_id']=donors.setdefault(rc,len(donors)+1)
            else:
                row['donor_id']=''
            row['moves']=len(choice['actions']) if choice else ''
            for k in ('pred_N','flux_T','score'):
                row[k]=choice.get(k,'')
            for k in ('nodes','triangles','gap_nodes','gap_triangles','mesh_sha256'):
                row[k]=result.get(k,'')
            output.append(row)
    return output


def paired(rows,phase):
    check(len(rows)==6,'Incomplete mesh comparison')
    expected=('previous','incumbent') if phase=='initial' else ('incumbent','challenger')
    table=[]
    for h,left,right in zip(LEVELS,rows[::2],rows[1::2]):
        check((left['tag'],right['tag'])==expected and float(left['mm'])==float(right['mm'])==h,
              'Wrong mesh order')
        for k in ('nodes','triangles','gap_nodes','gap_triangles','mesh_sha256'):
            check(left[k]==right[k] and len(str(left[k]))>0,'Unmatched pair')
        a,b=float(left['force_N']),float(right['force_N'])
        table.append(dict(phase=phase,mm=h,triangles=int(left['triangles']),
                          gap_triangles=int(left['gap_triangles']),left=left['tag'],right=right['tag'],
                          left_N=a,right_N=b,right_minus_left_N=b-a))
    d=[r['right_minus_left_N'] for r in table]
    drift=abs(d[2]-d[1])
    refined=all(table[0][k]<table[1][k]<table[2][k] for k in ('triangles','gap_triangles'))
    stable=refined and (min(d)>0 or max(d)<0) and drift<.01
    for r in table:
        r.update(finer_drift_N=drift,stable=stable)
    return table


def public(rows):
    check(len(rows)==200,'Budget')
    for i,r in enumerate(rows,1):
        f=float(r['force_N'])
        check(int(r['call'])==i and math.isfinite(f) and f>0,'Invalid reading')
        if 7<=i<=194:
            kind='interior' if i<=100 else 'boundary'
            check(r['tag']==kind and int(r['rank'])==(i-7)%94+1 and float(r['mm'])==.5 and
                  1<=int(r['moves'])<=75 and 0<=float(r['flux_T'])<=2 and 0<=float(r['score'])<=1
                  and math.isfinite(float(r['pred_N'])),'Shortlist order')
    ref=paired(rows[:6],'initial')
    end=paired(rows[-6:],'final')
    for a,b in zip(ref,end):
        check(abs(a['right_N']-b['left_N'])<=.001,'Incumbent repeat')
    for left,right in zip(rows[1:6:2],rows[-6::2]):
        check(left['mesh_sha256']==right['mesh_sha256'],'Mesh changed across stages')
    anchor=ref[0]['right_N']
    check(abs(anchor-73.79336957338529)<=.001 and abs(ref[0]['left_N']-73.73560229915084)<=.001,
          'Original-mesh references')
    summary=[]
    for name,subset in [('interior',rows[6:100]),('boundary',rows[100:194]),('all',rows[6:194])]:
        vals=[float(r['force_N']) for r in subset]
        best=subset[vals.index(max(vals))]
        summary.append(dict(group=name,n=len(vals),best_call=int(best['call']),best_rank=int(best['rank']),
                            best_N=max(vals),median_N=median(vals),best_minus_incumbent_N=max(vals)-anchor,
                            above_incumbent=sum(v>anchor+TOL for v in vals),above_74=sum(v>74 for v in vals)))
    # Descriptive diagnostics restricted to measured proposals.
    ranks=[]
    for group,subset in [('interior',rows[6:100]),('boundary',rows[100:194])]:
        prediction=sorted(subset,key=lambda r:-float(r['pred_N']))
        for method,ordered in [('force_only',prediction),('force_and_field',subset)]:
            one=ordered[0]
            top=ordered[:5]
            ranks.append(dict(group=group,order=method,first_call=int(one['call']),
                              first_N=float(one['force_N']),first_prediction_N=float(one['pred_N']),
                              top_five_donors=len({r['donor_id'] for r in top}),
                              top_five_median_N=median(float(r['force_N']) for r in top),
                              top_five_best_N=max(float(r['force_N']) for r in top)))
    best=summary[-1]['best_N']
    check(abs(best-end[0]['right_N'])<=.001,'Challenger repeat')
    gain=best>anchor+TOL and end[0]['right_minus_left_N']>TOL
    selected=best if gain else anchor
    decision=[dict(charged=200,new_designs=188,incumbent_N=anchor,challenger_N=best,
                   retained_N=selected,record_improved=gain,target_beaten=selected>74,
                   initial_screen=ref[0]['stable'],final_screen=end[0]['stable'])]
    return {'mesh':ref+end,'groups':summary,'ranking':ranks,'decision':decision}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','work','out'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Supply all three directories')
        rows=reconcile(a.prior,a.work)
        tables=public(rows)
        a.out.mkdir(parents=True)
        for name,values in dict(calls=rows,**tables).items():
            write(a.out/(name+'.csv'),values)
    else:
        tables=public(read(HERE/'results/calls.csv'))
        for name,values in tables.items():
            check([{k:str(v) for k,v in r.items()} for r in values]==read(HERE/f'results/{name}.csv'),
                  'Published mismatch for '+name)
    print(tables['decision'][0])


if __name__=='__main__':
    main()

"""Check archived solver calls, reconstruct the public tables and audit repeats."""
import argparse
import base64
import json
import math
from pathlib import Path
import struct

from plan8 import (BLOCK,GROUPS,HERE,PHASES,SIZES,RECORD,read,write,check,key,digest,
                   choose_start,e_distance,best_per_group,fingerprint,paid_before)
from refine8 import rank,select
from solve7 import check_saved,metrics,model
from validate import cells

MESH='1e4dfc19dc2f7761a1b121cb3e593c050171559a76edcb705325680b433f576a'
TOL=1e-5


def group_name(g):
    return 'ABCDE'[int(g)-1]


def check_pool(w,phase,paid,picks):
    """Recreate ranking from archived predictions and measured parent fields."""
    pool=read(w/f'{phase}_pool.csv')
    blocked={r['key'] for r in paid}
    chosen=[]
    stats=[]
    for g,anchor in enumerate(best_per_group(paid),1):
        subset=[r for r in pool if int(r['group'])==g]
        field=struct.unpack('=630e',base64.b64decode(anchor['flux16'],validate=True))
        old=cells(anchor['key'])
        for row in subset:
            new=cells(row['key'])
            check(row['key'] not in blocked and row['parent']==anchor['call']
                  and len(new)==180 and 1<=len(old-new)==int(row['radius'])<=3,
                  'Unexpected candidate or parent')
            peak=max(2*field[35*i+j] for i,j in old-new)
            check(peak==float(row['flux_T']),'Wrong field sample')
        ordered=rank(subset)
        check([{k:str(v) for k,v in r.items()} for r in ordered]==subset,'Score mismatch')
        group=select(ordered,anchor,blocked,len(paid)+len(chosen))
        chosen+=group
        blocked.update(r['key'] for r in group)
        stats.append(dict(phase=phase,group=group_name(g),parent=int(anchor['call']),
                          eligible=len(subset),unique=len(set(r['key'] for r in subset)),
                          picked=len(group),one=sum(r['radius']=='1' for r in group),
                          two=sum(r['radius']=='2' for r in group),three=sum(r['radius']=='3' for r in group)))
    check([{k:str(v) for k,v in r.items()} for r in chosen]==picks,'Changed selection')
    return stats


def reconcile(prior,work):
    for name,sha in BLOCK.items():
        check(digest(prior/name)==sha,'Prior input changed')
    template=(prior/'native3/1/design.fem').read_text()
    incumbent=key(read(prior/'labels3.csv')[1])
    seeds=read(work/'starts_picks.csv')
    rows=[]
    masks=[]
    pools=[]
    for i,(phase,n) in enumerate(zip(PHASES,SIZES)):
        check(fingerprint(work,i)==json.loads((HERE/(phase+'_lock.json')).read_text()),'Changed lock')
        picks=read(work/(phase+'_picks.csv'))
        labels=read(work/(phase+'.csv'))
        root=work/phase
        check(len(labels)==len(picks)==n==len(list(root.glob('*/charge.json')))==
              len(list(root.glob('*/result.json'))),'Ledger count')
        if i:
            paid=paid_before(work,i)
            check(paid==read(work/(phase+'_inputs.csv')),'Inputs differ')
            if i<3:
                pools+=check_pool(work,phase,paid,picks)
            else:
                best=best_per_group(paid)
        for p,r in zip(picks,labels):
            idx=len(rows)+1
            g=int(r['group'])
            check(idx==int(r['call']) and all(r[k]==p[k] for k in ('group','call','key')),'Call mismatch')
            folder=root/f'{idx:03d}'
            model_path=folder/'design.fem'
            model(model_path,r['key'])
            model_hash=check_saved(model_path,template,r['key'],.5)
            charge=json.loads((folder/'charge.json').read_text())
            check(charge==dict(call=idx,group=g,key=r['key'],model=model_hash) and model_hash==r['model'],
                  'Charge or model mismatch')
            result=json.loads((folder/'result.json').read_text())
            check({k:str(v) for k,v in result.items()}==r,'Changed raw result')
            ans=folder/'design.ans'
            if ans.exists():
                check(digest(ans)==r['solution'],'Changed field solution')
            flux=struct.unpack('=630e',base64.b64decode(r['flux16'],validate=True))
            check(max(flux)>0 and all(0<=x<=1 for x in flux),'Field range')
            if i==3:
                src=best[g-1]
                check(p['source_call']==src['call'] and p['key']==src['key'] and
                      p['actions']==src['actions'] and r['flux16']==src['flux16'],'Wrong repeat')
                check(ans.is_file() and metrics(ans)['mesh_sha256']==MESH,'Different finalist mesh')
            check(len(cells(r['key']))==180,'Iron count')
            masks.append(key(r))
            rows.append(dict(call=idx,phase=phase,group=group_name(g),moves=len(p['actions']),
                             parent=p.get('parent',p.get('source_call','')),rule=p.get('rule',phase),
                             rank=p.get('rank',''),radius=p.get('radius',''),pred_N=p.get('pred_N',''),
                             flux_T=p.get('flux_T',''),force_N=float(r['force_N']),
                             from_start=e_distance(key(r),key(seeds[g-1])),
                             from_record=e_distance(key(r),incumbent)))
    check(len(set(masks))==195 and incumbent not in masks,'Novel layouts or charge count')
    distances=[]
    mid=[key(r) for r in best_per_group(paid_before(work,2))]
    for stage,group_masks in [('starts',masks[:5]),('after_20',mid),('finalists',masks[-5:])]:
        for i,k in enumerate(group_masks):
            for j,other in enumerate(group_masks[:i]):
                distances.append(dict(stage=stage,first=group_name(j+1),second=group_name(i+1),
                                      relocations=e_distance(k,other)))
    old,new=map(key,read(prior/'labels3.csv'))
    pairs=match_moves(masks[:195],rows[:195],old,new)
    return dict(calls=rows,distances=distances,pools=pools,imagination=read(work/'imagination.csv'),pairs=pairs)


def match_moves(masks,rows,old,new):
    """Post-hoc matched contrasts for the previous record's precise exchange."""
    check(len(masks)==len(rows)==len(set(masks)), 'Each search layout must be unique')
    delta=old^new
    check(delta.bit_count()==2 and (old&delta).bit_count()==1,'Expected a relocation')
    lookup=dict(zip(masks,rows))
    pairs=[]
    for mask,left in lookup.items():
        if (mask&delta)!=(old&delta) or (mask^delta) not in lookup:
            continue
        right=lookup[mask^delta]
        before,after=float(left['force_N']),float(right['force_N'])
        pairs.append(dict(before_call=left['call'],after_call=right['call'],before_group=left['group'],
                          after_group=right['group'],before_N=before,after_N=after,gain_N=after-before))
    return pairs


def public(calls,distances,pools,imagination,pairs):
    check(len(calls)==200 and len(distances)==30 and len(pools)==10 and len(imagination)==4,'Counts')
    check([int(r['trajectories']) for r in imagination]==[3000,3000,4000,10000],'Missing trajectories')
    for r in imagination:
        check(int(r['eligible'])+int(r['excluded_full'])==int(r['full'])<=int(r['unique'])<=int(r['trajectories']),
              'Endpoint counts')
    for phase in ('starts','after_20','finalists'):
        d=[r for r in distances if r['stage']==phase]
        check({r['first']+r['second'] for r in d}=={a+b for a in 'ABCDE' for b in 'ABCDE' if a<b}
              and min(int(r['relocations']) for r in d)>=(8 if phase=='starts' else 1),'Distances')
    check({(r['phase'],r['group']) for r in pools}=={(p,g) for p in PHASES[1:3] for g in 'ABCDE'},
          'Pool identities')
    for r in pools:
        check(int(r['eligible'])==int(r['unique'])>=19==int(r['picked'])==
              sum(int(r[k]) for k in ('one','two','three')),'Pool counts')
    for n,row in enumerate(calls,1):
        phase=0 if n<=5 else 1 if n<=100 else 2 if n<=195 else 3
        g=1+(n-sum(SIZES[:phase])-1)//(SIZES[phase]//5)
        f=float(row['force_N'])
        check(int(row['call'])==n and row['phase']==PHASES[phase] and row['group']==group_name(g)
              and 0<f and math.isfinite(f) and 1<=int(row['moves'])<=75 and int(row['from_record'])>0,
              'Ordering or geometry')
        if phase!=3:
            check(math.isfinite(float(row['pred_N'])),'Prediction missing')
        if phase in (1,2):
            check(1<=int(row['radius'])<=3 and 0<=float(row['flux_T'])<=2,'Refinement')
    matched=set()
    for pair in pairs:
        for side in ('before','after'):
            idx=int(pair[side+'_call'])
            check(1<=idx<=195 and idx not in matched,'Invalid matched comparison')
            matched.add(idx)
            r=calls[idx-1]
            check(pair[side+'_group']==r['group'] and float(pair[side+'_N'])==float(r['force_N']),
                  'Mismatched pair identity')
        check(float(pair['gain_N'])==float(pair['after_N'])-float(pair['before_N']),'Wrong contrast')
    groups=[]
    for g in 'ABCDE':
        trial=[r for r in calls if r['group']==g]
        start,confirm=trial[0],trial[-1]
        best=lambda rows:max(rows,key=lambda r:float(r['force_N']))
        val=lambda r:float(r['force_N'])
        first=best(trial[:20])
        top=best(trial[:-1])
        check(all(int(r['parent'])==int(start['call']) for r in trial[1:20]) and
              all(int(r['parent'])==int(first['call']) for r in trial[20:39]),'Wrong center')
        check(int(confirm['parent'])==int(top['call']) and abs(val(top)-val(confirm))<=.001
              and int(top['from_record'])==int(confirm['from_record']),'Confirmation')
        groups.append(dict(group=g,calls=len(trial),start_N=val(start),after_20_N=val(first),
                           best_N=val(top),repeat_N=val(confirm),gain_N=val(top)-val(start),
                           delta_record_N=val(top)-RECORD,best_call=int(top['call']),
                           from_start=int(top['from_start']),from_record=int(top['from_record'])))
    winner=max(groups,key=lambda r:r['best_N'])
    verified=min(winner['best_N'],winner['repeat_N'])
    improved=verified>RECORD+TOL
    decision=[dict(calls=200,distinct=195,confirmations=5,group=winner['group'],best_new_N=winner['best_N'],
                   repeat_N=winner['repeat_N'],incumbent_N=RECORD,record_beaten=improved,above_74=verified>74,
                   retained_N=winner['best_N'] if improved else RECORD)]
    return dict(groups=groups,decision=decision)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','work','out'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Need all three directories')
        core=reconcile(a.prior,a.work)
        report=public(**core)
        a.out.mkdir(parents=True)
        for name,table in {**core,**report}.items():
            write(a.out/f'{name}.csv',table)
    else:
        base=HERE/'results'
        report=public(**{n:read(base/f'{n}.csv') for n in ('calls','distances','pools','imagination','pairs')})
        for name,table in report.items():
            check([{k:str(v) for k,v in r.items()} for r in table]==read(base/f'{name}.csv'),'Public mismatch')
    print(report['decision'][0])


if __name__=='__main__':
    main()

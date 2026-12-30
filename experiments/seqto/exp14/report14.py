"""Recompute public Experiment 14 outcomes with Python's standard library, no solver."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

HERE=Path(__file__).resolve().parent
TOL=1e-5
RECORD=73.79336957338529
MODELS=('topology','scalar','direction','original')
POLICIES=MODELS+('veto','fallback')
TAGS=('notch_A','cavity_A','notch_B','cavity_B')
GROUPS=('local_row','local_column','family_row','family_column')


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(values):
    return dict(n=len(values),mean_N=mean(values),median_N=median(values),
                positive=sum(v>TOL for v in values),negative=sum(v< -TOL for v in values),
                tied=sum(abs(v)<=TOL for v in values),min_N=min(values),max_N=max(values))


def choose(menu,policy):
    col='original' if policy in ('veto','fallback') else policy
    eligible=[x for x in menu if float(x[col])>0 and (policy!='fallback' or int(x['stable']))]
    if not eligible:
        return 0
    top=max(eligible,key=lambda x:float(x[col]))
    return 0 if policy=='veto' and not int(top['stable']) else int(top['call'])


def evaluate(folder):
    calls=load(folder/'calls.csv')
    require([int(x['call']) for x in calls]==list(range(1,201)), 'Call numbers')
    f={int(x['call']):float(x['force_N']) for x in calls}
    require(all(v>0 and v<1e6 for v in f.values()),'Force bounds')
    order=sorted(range(1,197),key=lambda i:(-f[i],i))
    for i,j in enumerate([0]+order[:3],197):
        require(int(calls[i-1]['parent'])==j and abs(f[i]-f.get(j,RECORD))<=TOL,'Repeat target or force')
    preds=load(folder/'predictions.csv')
    require(len(preds)==112, 'Menu count')
    paired=[]
    errors={k:[] for k in MODELS}
    for i in range(1,29):
        group=GROUPS[(i-1)//7]
        x=dict(parent=i,cohort=group,start_N=f[i])
        rows=preds[4*(i-1):4*i]
        g={0:0.}
        for j,(tag,p) in enumerate(zip(TAGS,rows),29+4*(i-1)):
            c=calls[j-1]
            require(int(p['parent'])==int(c['parent'])==i and int(p['call'])==j and
                    p['edit']==c['method']==tag and p['cohort']==c['cohort']==group,'Menu alignment')
            g[j]=x[tag+'_N']=f[j]-f[i]
            for k in MODELS:
                errors[k].append(abs(float(p[k])-g[j]))
        a,b,c,d=list(g.values())[1:]
        x.update(notch_minus_cavity_N=(a-b+c-d)/2,donor_A_minus_B_N=(a+b-c-d)/2,
                 interaction_N=(a-b)-(c-d),oracle_call=max(g,key=g.get),oracle_N=max(g.values()))
        for k in POLICIES:
            call=choose(rows,k)
            x[k+'_call']=call
            x[k+'_N']=g[call]
        x['direction_minus_scalar_N']=x['direction_N']-x['scalar_N']
        paired.append(x)
    loo=[mean(y['direction_minus_scalar_N'] for y in paired if y!=x) for x in paired]
    primary=dict(**summarize([x['direction_minus_scalar_N'] for x in paired]),
                 agreement=sum(x['direction_call']==x['scalar_call'] for x in paired),
                 deletion_min_N=min(loo),deletion_max_N=max(loo),all_deletions_positive=min(loo)>0,
                 differences=[x['parent'] for x in paired if x['direction_call']!=x['scalar_call']])
    results={}
    for k in POLICIES:
        v=[x[k+'_N'] for x in paired]
        regret=[x['oracle_N']-x[k+'_N'] for x in paired]
        results[k]=dict(**summarize(v),stays=sum(x[k+'_call']==0 for x in paired),
                        oracle_ties=sum(y<=TOL for y in regret),regret_N=mean(regret),
                        absolute_error_N=mean(errors[k]) if k in errors else None)
    cohorts={}
    for label in ['all','row','column','local','family',*GROUPS]:
        subset=[x for x in paired if label=='all' or label in x['cohort']]
        cohorts[label]=dict(contrast=summarize([x['direction_minus_scalar_N'] for x in subset]),
                            gains_N={k:mean(x[k+'_N'] for x in subset) for k in (*POLICIES,'oracle')},
                            notch_minus_cavity=summarize([x['notch_minus_cavity_N'] for x in subset]),
                            mean_abs_donor_N=mean(abs(x['donor_A_minus_B_N']) for x in subset),
                            mean_abs_site_N=mean(abs(x['notch_minus_cavity_N']) for x in subset),
                            mean_abs_interaction_N=mean(abs(x['interaction_N']) for x in subset))
    arms={}
    for name in ('flux_guard','flux_fit','flux_rail'):
        ids=[i for i in order if calls[i-1]['method']==name]
        scores={i:float(calls[i-1]['model_delta_N']) for i in ids}
        arms[name]=dict(n=len(ids),best_call=ids[0],best_N=f[ids[0]],median_N=median(map(f.get,ids)),
                        predicted_record=sum(v>TOL for v in scores.values()),
                        measured_record=sum(f[i]>RECORD+TOL for i in ids),
                        mean_overprediction_N=mean(scores[i]-(f[i]-RECORD) for i in ids))
    report=dict(primary=primary,policies=results,cohorts=cohorts,arms=arms,
                oracle=summarize([x['oracle_N'] for x in paired]),calls=200,discovery=196,
                incumbent_N=RECORD,top_three=[dict(call=i,force_N=f[i],method=calls[i-1]['method']) for i in order[:3]],
                record_gain_N=f[order[0]]-RECORD,new_record=f[order[0]]>RECORD+TOL,
                reached_74_N=f[order[0]]>=74,max_steps=max(int(c['steps']) for c in calls),
                best_matched_call=next(i for i in order if i<=140))
    return paired,report


def generate(folder,save):
    paired,report=evaluate(folder)
    if save:
        with (folder/'paired.csv').open('x') as f:
            out=csv.DictWriter(f,fieldnames=paired[0],lineterminator='\n')
            out.writeheader()
            out.writerows(paired)
        with (folder/'report.json').open('x') as f:
            json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
    else:
        require([{k:str(v) for k,v in r.items()} for r in paired]==load(folder/'paired.csv'),'Paired rows')
        require(report==json.loads((folder/'report.json').read_text()),'Summary mismatch')
    print('Checked all 28 menus, 112 predictions per model, 200 forces and four repeat targets.')
    print('Direction minus scalar (N)', report['primary'])
    print('Fresh leaders',report['top_three'])
    return paired


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE/'results')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    generate(a.folder,a.save)

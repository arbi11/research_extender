"""Verify the frozen intervention, original FEMM models and all archived solutions."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from plan10 import HERE, validate, check, read, write, digest, NAMES, QUOTAS, SOURCE, DELTA, traits
from plan9 import FILES
from verify9 import classify, mesh_parts, MESH, RECORD
from solve7 import check_saved, model, metrics
from stats10 import analyze

# Experiment 9 node coordinates, suffixes and ordered element rows, excluding nodal potentials
ORIGINAL='baf392d049a927723f421b5eb314b169772fc59b6b6b45af0b7cfe7a5d568b63'


def verify(a):
    work,prior=a.work,a.prior
    for name,sha in FILES.items():
        check(digest(prior/name)==sha,'Prior inputs')
    choices=validate(a)
    labels=read(work/'paired.csv')
    root=work/'paired'
    check(len(labels)==len(list(root.glob('*/result.json')))==len(list(root.glob('*/charge.json')))==200,
          'Incomplete charge or readings')
    template=(prior/'native3/1/design.fem').read_text()
    packed=(work/'fields').is_dir()
    if packed:
        from fields9 import solutions
        source=iter(solutions(work))
    else:
        source=((i,(root/f'{i:03d}/design.ans').read_bytes()) for i in range(1,201))
        check(metrics(root/'001/design.ans')['mesh_sha256']==MESH,'Unexpected original mesh')
    merged={}
    common=None
    for i,(pick,row) in enumerate(zip(choices,labels),1):
        folder=root/f'{i:03d}'
        path=folder/'design.fem'
        model(path,pick['key'])
        stamp=check_saved(path,template,pick['key'],.5)
        request=dict(call=i,group=int(pick['group']),key=pick['key'],model=stamp)
        check(json.loads((folder/'charge.json').read_text())==request,'Charge')
        result=json.loads((folder/'result.json').read_text())
        check(all(result[k]==v for k,v in request.items()) and
              {k:str(v) for k,v in result.items()}==row,'Solver record')
        idx,ans=next(source)
        check(idx==i and sha256(ans).hexdigest()==row['solution'],'Different answer')
        mesh=mesh_parts(ans,path.read_bytes())
        if common is None:
            check(mesh==ORIGINAL,"Unexpected mesh coordinates or elements")
            common=mesh
        check(mesh==common,'Mesh mismatch')
        field=struct.unpack('=630e',base64.b64decode(row['flux16'],validate=True))
        check(max(field)>0 and all(0<=v<=1 for v in field),'Bad field')
        merged.setdefault(int(pick['pair']),{})[pick['side']]=dict(pick,force_N=float(row['force_N']),B=field)
    check(next(source,None) is None,'Extra solution')
    data=[]
    for pair,both in merged.items():
        b,a=both['before'],both['after']
        k=int(b['key'],16)
        check((k&DELTA)==SOURCE and int(a['key'],16)==k^DELTA and b['group']==a['group'],'Not matched')
        d=a['force_N']-b['force_N']
        data.append(dict(pair=pair,group=NAMES[int(b['group'])-1],before_call=int(b['call']),
                         after_call=int(a['call']),before_moves=len(b['actions']),after_moves=len(a['actions']),
                         before_N=b['force_N'],after_N=a['force_N'],delta_N=d,outcome=classify(d),
                         **traits(k),donor_T=2*b['B'][14*35+8],recipient_T=2*b['B'][8*35+23]))
    print('Matched model, raw force, field and solution hashes for 200 calls. Mesh',common,flush=True)
    return data


def report(data):
    check(Counter(r['group'] for r in data)==Counter(dict(zip(NAMES,QUOTAS))), 'Family sizes')
    check(sum(int(r['before_call'])%2 for r in data)==50, 'Unbalanced order')
    for i,r in enumerate(data,1):
        check(int(r['pair'])==i and {int(r[k+'_call']) for k in ('before','after')}=={2*i-1,2*i},
              'Changed ordering')
        check(all(1<=int(r[k+'_moves'])<=75 for k in ('before','after')), 'Invalid path length')
    result=analyze(data)
    peak,pair,side=max((float(r[s+'_N']),int(r['pair']),s) for r in data for s in ['before','after'])
    result.update(calls=200,peak_N=peak,peak_pair=pair,peak_side=side,
                  beats_record=peak>RECORD+1e-5,
                  largest_loss_pair=int(min(data,key=lambda r:float(r['delta_N']))['pair']),
                  largest_gain_pair=int(max(data,key=lambda r:float(r['delta_N']))['pair']))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','nine','work','out'):
        p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if any(vars(a).values()):
        if not all(vars(a).values()):
            p.error('Specify all four paths to use private data')
        data=verify(a)
        result=report(data)
        a.out.mkdir(parents=True)
        write(a.out/'pairs.csv',data)
        (a.out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        base=HERE/'results'
        result=report(read(base/'pairs.csv'))
        check(result==json.loads((base/'report.json').read_text()), 'Summary changed')
    print(json.dumps({k:v for k,v in result.items() if k!='families'},indent=2))


if __name__=='__main__':
    main()

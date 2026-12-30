"""Exploratory analysis after all measurements. Group recipient patches by orientation."""
from collections import defaultdict
from statistics import mean,median
from pathlib import Path
import argparse
import numpy as np
from search13 import read,write,check,decode
from stability12 import PINS,neighbors
from frame9 import digest


def location(cell):
    return divmod(632-cell.bit_length(),35)


def classify(src,dst):
    a,b=int(src['key'],16),int(dst['key'],16)
    check((a^b).bit_count()==2,'Single relocation')
    x,y=location(b&~a)
    raw=np.unpackbits(np.frombuffer(bytes.fromhex(src['key']),np.uint8))[:630]
    patch=np.pad(raw.reshape(18,35),1)[x:x+3,y:y+3]
    if patch.sum()==7:
        if patch[0,1]==0 or patch[2,1]==0:
            return 'row'
        if patch[1,0]==0 or patch[1,2]==0:
            return 'column'
    return 'other'


def main(base,work,out):
    obs=read(work/'paired.csv')
    choices=read(work/'decisions.csv')
    train=[int(r['key'],16) for r in read(base/'training.csv')]
    details=[]
    groups=defaultdict(list)
    donors=set()
    for d in choices:
        if not int(d['child']):
            continue
        i,j=int(d['parent']),int(d['child'])
        src,dst=obs[i-1],obs[j-1]
        delta=float(dst['force_N'])-float(src['force_N'])
        typ=classify(src,dst)
        veto=1-int(d['gated_move'])
        donor=int(src['key'],16)&~int(dst['key'],16)
        if veto:
            donors.add(donor)
        details.append(dict(parent=i,child=j,orientation=typ,veto=veto,
                            donor_absent=sum(not (donor&key) for key in train),delta_N=delta))
        groups['E13',typ].append(delta)
    for at,sha in PINS.items():
        path=base/f'cache{at}.csv'
        check(digest(path)==sha,'Historical data changed')
        archive=read(path)
        for i,j in neighbors(archive):
            src,dst=archive[i],archive[j]
            key=classify(src,dst)
            groups[str(at),key].append(float(dst['force_N'])-float(src['force_N']))
    summary=[]
    for (data,typ),v in sorted(groups.items()):
        summary.append(dict(sample=data,orientation=typ,n=len(v),wins=sum(x>1e-5 for x in v),
                            mean_gain_N=mean(v),median_gain_N=median(v)))
    out.mkdir(exist_ok=True,parents=True)
    write(out/'context.csv',details)
    write(out/'orientations.csv',summary)
    print('Distinct veto donors',len(donors))
    for key in ['row','column','other']:
        r=[d for d in details if d['orientation']==key and d['veto']]
        print(key,'vetoes',len(r),'sum of rejected changes',sum(d['delta_N'] for d in r))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','work','out'):
        p.add_argument('--'+name,type=Path,required=True)
    main(**vars(p.parse_args()))

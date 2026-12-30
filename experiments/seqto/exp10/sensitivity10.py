"""Additional descriptive uncertainty check. The family mix is fixed as sampled."""
from statistics import mean, variance
from math import sqrt
from plan10 import HERE, COUNTS, NAMES, read


def sensitivity(rows):
    n=len(rows)
    changes={g:[-float(r['delta_N']) if float(r['donor_T'])>=1 else 0.
                for r in rows if r['group']==g] for g in NAMES}
    se=sqrt(sum((len(xs)/n)**2*(1-len(xs)/N)*variance(xs)/len(xs)
                for xs,N in zip(changes.values(),COUNTS) if xs))
    dif=mean(x for xs in changes.values() for x in xs)
    print('Fixed sample weights, design SE with finite population correction',se)
    print('Rule minus always in N, rough normal interval',dif,(dif-1.96*se,dif+1.96*se))
    for g,xs in changes.items():
        if xs:
            other=[x for f,ys in changes.items() if f!=g for x in ys]
            print('Family',g,'effect',mean(xs),'effect if family omitted',mean(other))


if __name__=='__main__':
    sensitivity(read(HERE/'results/pairs.csv'))

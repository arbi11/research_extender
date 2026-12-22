"""Run the 200 frozen choices. One fresh FEMM session per endpoint."""
import argparse
import json
from plan9 import (HERE,args,check,read,hashes,sample,validate_frame,check_prior)
from solver8 import measure

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=8)
    a=args(parser)
    check(hashes(a.work)==json.loads((HERE/'lock.json').read_text()),'Unsealed choices')
    frame=read(a.work/'frame.csv')
    validate_frame(frame,a.prior)
    rows=read(a.work/'choices.csv')
    check([{k:str(v) for k,v in r.items()} for r in sample(frame)]==rows,'Changed choices')
    check_prior(a,rows)
    tasks=[(int(r['call']),int(r['group']),r['key']) for r in rows]
    measure(a.inputs,a.prior,a.work,'paired',tasks,workers=a.workers,port=50500)

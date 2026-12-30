"""Run one budgeted phase in a fresh private directory. Never retry a charged call."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'refine625'))
from study import check, digest, read, write
from validate import cells, model
from grid7 import metrics

LEVELS=(0.5,0.1,0.06)
MODELS=['25a3fefea868aace9fe28cfb86fa7401a55ec9a73b5f799691553fe1d3daf527',
        '8dfe9a53cb140bdfab7cfffcc3e810dca850dc061b0942ac62883312901b7637']


def layout(template, key, h):
    """Keep the exact template outside the design mask and 576 manual size fields."""
    lines=template.splitlines(keepends=True)
    offset=next(i for i,l in enumerate(lines) if l.startswith('[NumBlockLabels]'))+1
    manual=0
    occupied=cells(key)
    check(len(occupied)==180 and h in LEVELS,'Invalid geometry or mesh')
    for i in range(offset,len(lines)):
        values=lines[i].rstrip('\n').split('\t')
        if values[3]!='0.5':
            continue
        manual+=1
        values[3]=str(h)
        if values[6]=='3' or values[2]=='1':
            iron=(int(float(values[0])),int(float(values[1]))) in occupied
            values[2],values[6]=('2','3') if iron else ('1','0')
        lines[i]='\t'.join(values)+'\n'
    check(manual==576,'Unexpected manual sizing')
    return ''.join(lines)


def check_saved(path,template,key,h):
    # FEMM serializes block sizes with 17 significant digits after solving.
    original=layout(template,key,h)
    header,labels=original.split('[NumBlockLabels]')
    labels=labels.replace(f'\t{h}\t0\t0\t',f'\t{h:.17g}\t0\t0\t')
    check(path.read_text() in (original,header+'[NumBlockLabels]'+labels),'Changed model')
    return hashlib.sha256(original.encode()).hexdigest()


def jobs(prior,work,phase):
    from plan7 import PRIOR
    for name,sha in {**PRIOR,**{f'native3/{i}/design.fem':v for i,v in enumerate(MODELS)}}.items():
        check(digest(prior/name)==sha,'Incorrect prior '+name)
    for name,sha in json.loads((HERE/'lock.json').read_text()).items():
        check(digest(work/name)==sha,'Shortlist changed '+name)
    prev,inc=[r['key'] for r in read(prior/'labels3.csv')]
    choices=read(work/'picks.csv')
    check(len(choices)==188 and len({r['key'] for r in choices})==188,'Invalid picks')
    if phase=='initial':
        offset=1
        pair=[('previous',prev),('incumbent',inc)]
    elif phase=='search':
        check(len(read(work/'initial.csv'))==6,'Initial mesh pairs missing')
        return [(i,r['kind'],r['key'],LEVELS[0]) for i,r in enumerate(choices,7)]
    elif phase=='final':
        rows=read(work/'search.csv')
        check([r['key'] for r in rows]==[r['key'] for r in choices],'Incomplete screening')
        best=max(rows,key=lambda r:float(r['force_N']))
        offset=195
        pair=[('incumbent',inc),('challenger',best['key'])]
    else:
        raise ValueError('Phase')
    return [(offset+2*i+j,tag,key,h) for i,h in enumerate(LEVELS) for j,(tag,key) in enumerate(pair)]


def worker(args):
    inputs,root,template,first_port,batch=args
    sys.path.insert(0,str(inputs/'book/vendor/pyfemm-qt'))
    os.environ['FEMM_DIR']=str(inputs/'book/_toolchain/femm-qt/linux-x86_64')
    os.environ['QT_QPA_PLATFORM']='offscreen'
    import femm
    done=[]
    for idx,tag,key,h in batch:
        folder=root/f'{idx:03d}'
        port=first_port+idx-1
        folder.mkdir(exist_ok=True)
        if (folder/'charge.json').exists():
            check((folder/'result.json').exists(),'Incomplete charged call. Do not rerun.')
            done_row=json.loads((folder/'result.json').read_text())
            check((idx,tag,key,h)==tuple(done_row[t] for t in ('call','tag','key','mm'))
                  and digest(folder/'design.ans')==done_row['solution']
                  and check_saved(folder/'design.fem',template,key,h)==done_row['model'],'Different saved result')
            done.append(done_row)
            continue
        path=folder/'design.fem'
        path.write_text(layout(template,key,h))
        model(path,key)
        stamp=digest(path)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',port))
        s=femm.FemmSession(port=port,headless=True)
        process=s._proc
        check(process is not None,'Port already in use')
        try:
            s.opendocument(str(path))
            with (folder/'charge.json').open('x') as out:
                json.dump(dict(call=idx,tag=tag,key=key,mm=h,model=stamp),out)
            start=time.monotonic()
            s.mi_analyse(0)
            s.mi_loadsolution()
            s.mo_groupselectblock(5)
            integral=s.mo_blockintegral(19)
            force=-float(integral[0] if isinstance(integral,(list,tuple)) else integral)
            check(math.isfinite(force) and force>0,'Bad force')
            s.mo_clearblock()
            s.mo_close()
            elapsed=time.monotonic()-start
        finally:
            s.close()
            process.wait(timeout=20)
        ans=path.with_suffix('.ans')
        check(ans.exists(),'No solution')
        model(path,key)
        row=dict(call=idx,tag=tag,key=key,mm=h,force_N=force,model=stamp,
                 solution=digest(ans),seconds=round(elapsed,3))
        if tag not in ('interior','boundary'):
            row.update(metrics(ans))
        with (folder/'result.json').open('x') as out:
            json.dump(row,out)
        print(idx,tag,h,force,row.get('triangles',''),row.get('gap_triangles',''),flush=True)
        done.append(row)
    return done


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior','inputs','work'):
        p.add_argument('--'+name,required=True,type=lambda z:Path(z).resolve())
    p.add_argument('--phase',choices=['initial','search','final'],required=True)
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--port',type=int,default=49740)
    a=p.parse_args()
    os.umask(0o077)
    for name,sha in json.loads((HERE.parent/'completions/kit_files.json').read_text()).items():
        if name.startswith('book/'):
            check(digest(a.inputs/name)==sha,'Kit mismatch '+name)
    tasks=jobs(a.prior,a.work,a.phase)
    template=(a.prior/'native3/1/design.fem').read_text()
    for i,r in enumerate(read(a.prior/'labels3.csv')):
        check(layout(template,r['key'],0.5)==(a.prior/f'native3/{i}/design.fem').read_text(),'Template drift')
    root=a.work/a.phase
    root.mkdir(exist_ok=True)
    n=min(len(tasks),a.workers)
    args=[(a.inputs,root,template,a.port,tasks[i::n]) for i in range(n)]
    with ProcessPoolExecutor(max_workers=n) as executor:
        rows=sorted((r for part in executor.map(worker,args) for r in part),key=lambda r:r['call'])
    check([r['call'] for r in rows]==[t[0] for t in tasks],'Charge mismatch')
    write(a.work/(a.phase+'.csv'),rows)


if __name__=='__main__':
    main()

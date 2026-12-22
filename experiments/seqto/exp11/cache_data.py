"""Rebuild compact, deduplicated stress inputs from the offline kit and E10 archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from folds import HERE,check
from metric import write


def build(kit,data):
    kit_hashes=json.loads((HERE.parent/'completions/kit_files.json').read_text())
    for exc,n in [(625,341),(500,378),(375,364)]:
        nodes={}
        for stage,seed in [('seed',2),('trial',0),('trial',1),('trial',2)]:
            name=f'{stage}/s{seed}_{exc}.jsonl'
            path=kit/name
            check(sha256(path.read_bytes()).hexdigest()==kit_hashes[name], 'Changed kit cache')
            for r in map(json.loads,path.read_text().splitlines()):
                if r['iron']!=180:
                    continue
                k=r['key'].split('@')[0]
                check(float(r['ampere_turns'])==exc and int(k,16).bit_count()==180,'Bad input')
                row=dict(key=k,force_N=r['force_N'],flux16=r['flux16'])
                check(k not in nodes or nodes[k]==row, 'Conflicting duplicate')
                nodes[k]=row
        check(len(nodes)==n,'Changed number of masks')
        write(data/f'cache{exc}.csv',[nodes[k] for k in sorted(nodes)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--kit',required=True,type=Path)
    p.add_argument('--data',required=True,type=Path)
    build(**vars(p.parse_args()))

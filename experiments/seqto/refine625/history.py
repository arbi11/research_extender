"""Derive exclusions from private archives. Only the paid ten receive numerical labels."""
import argparse
import csv
import json
from pathlib import Path
from hashlib import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','old','ledger','cases','out'):
        p.add_argument('--'+k, type=Path, required=True)
    a = p.parse_args()
    before = set((a.inputs / 'historic.txt').read_text().splitlines())
    for folder in ('trial','fresh','verify'):
        files = sorted((a.old/folder).glob('*.jsonl'))
        if not files:
            raise ValueError('Missing earlier study')
        for path in files:
            with path.open() as f:
                before.update(row['key'].split('@')[0] for row in map(json.loads,f))
    with a.ledger.open() as f:
        before.update(row['key'].split('@')[0] for row in map(json.loads,f))
    with a.cases.open() as f:
        before.update(row['key'] for row in csv.DictReader(f))
    if len(before) != 243412:
        raise ValueError('Exclusion archive mismatch')
    extra = before - set((a.inputs / 'historic.txt').read_text().splitlines())
    with a.out.open('x') as f:
        f.writelines(k+'\n' for k in sorted(extra))
    print('Additional masks',len(extra),'SHA256',sha256(a.out.read_bytes()).hexdigest())


if __name__=='__main__':
    main()

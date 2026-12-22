"""Build a private set of possible training geometries without extracting the archives."""
import argparse
import json
import subprocess
import tarfile
from pathlib import Path


def collect(assets, archive):
    keys = set()

    def consume(f):
        for line in f:
            if line.strip():
                key = json.loads(line)['key'].split('@')[0]
                if len(bytes.fromhex(key)) != 79:
                    raise ValueError('Incorrect mask length')
                keys.add(key)

    wanted = {13: {'_runs/c5_stageB_2026-12-11/cache_layouts.jsonl'},
              18: {f'_runs/c5_v3_2026-12-16/cache_s{i}.jsonl' for i in (0, 1)}}
    for version, names in wanted.items():
        path = assets / f'update-{version}.tar.zst'
        with subprocess.Popen(['zstd', '-dc', str(path.resolve())], stdout=subprocess.PIPE) as proc:
            with tarfile.open(mode='r|', fileobj=proc.stdout) as tf:
                for info in tf:
                    if info.isfile() and info.name in names:
                        consume(tf.extractfile(info))
                        names.remove(info.name)
            while proc.stdout.read(65536):
                pass
            if proc.wait() or names:
                raise ValueError(f'Incomplete source set {path.name}')
    for i in (0, 1):
        for path in [assets / f'cache_{i}.jsonl', assets / f'exp2_{i}.jsonl',
                     archive / f'control_s{i}/new_solves_control.jsonl']:
            with path.open('rb') as f:
                consume(f)
    with (assets / 'exp2_D.jsonl').open('rb') as f:
        consume(f)
    return keys


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('assets', 'archive', 'work'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    keys = collect(args.assets, args.archive)
    print(len(keys), 'distinct possible training masks')
    (args.work / 'exposure.txt').write_text(''.join(k + '\n' for k in sorted(keys)))

"""625 AT experiment identity and private working directories."""
import argparse
import json
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = HERE.parent / 'completions'
AT, DESIGNER, N, K = 625, 2, 195, 5
OLD = tuple(range(20261220, 20261224))
NEW = tuple(range(20261224, 20261232))
CASES = OLD + NEW
CACHE = 's2_625.jsonl'
ARMS = ('ppo', 'direct', 'diverse', 'random')


def name(seed):
    return f's2_625_{seed}.json'


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        f.write(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')


def check_ports(numbers):
    for port in numbers:
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', port))
            except OSError as e:
                raise RuntimeError(f'Port {port} unavailable') from e


def configured():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'old'):
        p.add_argument('--' + key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    a = p.parse_args()
    a.src = a.run / 'inputs'
    a.book, a.assets, a.archive = (a.src / d for d in ('book', 'assets', 'archive'))
    a.work = a.run / 'study'
    if a.run.is_relative_to(HERE.parents[2]):
        p.error('Use a private directory outside the checkout')
    os.environ['FEMM_DIR'] = str(a.book / '_toolchain/femm-qt/linux-x86_64')
    sys.path[:0] = [str(C), str(C.parent / 'prospective'), str(a.assets)]
    import generate
    generate.setup(a)
    return a

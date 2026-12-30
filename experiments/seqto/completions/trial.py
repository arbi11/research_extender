"""Trial settings and private file conventions. Run from the completions folder."""
import argparse
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'prospective'
sys.path.insert(0, str(OLD))
ATS = (375, 500, 625)
OLD_SEEDS = (20261220, 20261221, 20261222)
NEW_SEED = 20261223
PAID = 195
K = 5
HORIZON = 75
IRON = 180


def cases(phase='all'):
    for i in (2, 0, 1):
        for at in ATS:
            if phase != 'fresh':
                for stream in OLD_SEEDS:
                    yield i, at, stream
            if phase != 'previous' and i == 2:
                yield i, at, NEW_SEED


def tag(i, at, stream):
    return f's{i}_{at}_{stream}'


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'assets', 'archive', 'work', 'trial'):
        p.add_argument('--' + name, required=True, type=lambda x: Path(x).resolve())
    p.add_argument('--workers', default=3, type=int)
    p.add_argument('--port', default=49000, type=int)
    p.add_argument('--phase', choices=('previous', 'fresh', 'all'), default='all')
    args = p.parse_args()
    from generate import setup
    setup(args)
    sys.path.insert(0, str(args.assets))
    for name in ('fresh', 'first', 'plans', 'verify'):
        (args.work / name).mkdir(exist_ok=True)
    return args

"""Check the trusted local assets and prepare one FEMM cache per case, once."""
from pathlib import Path
import json
from contextlib import ExitStack

from generate import LEVELS, parser, setup, check_file


def prepare(args):
    setup(args)
    hashes = json.loads(Path(__file__).with_name('checksums.json').read_text())
    for group, directory in [('assets', args.assets), ('book', args.book), ('archive', args.archive)]:
        for name, digest in hashes[group].items():
            check_file(directory / name, digest)
    for i in range(3):
        sources = [args.assets / f'cache_{i}.jsonl', args.assets / f'exp2_{i}.jsonl',
                   args.archive / f'control_s{i}/new_solves_control.jsonl']
        with ExitStack() as stack:
            dest = {a: stack.enter_context((args.work / f's{i}_{a}.jsonl').open('xb'))
                    for a in LEVELS}
            seen = set()
            for path in sources:
                with path.open('rb') as f:
                    for line in f:
                        row = json.loads(line)
                        at, key = row['ampere_turns'], row['key']
                        if 'mock' in row:
                            raise ValueError('Mock solver cache')
                        if at not in dest or key in seen:
                            continue
                        if not key.endswith(f'@{at:g}') or not row.get('flux16') or 'mean_b' not in row:
                            raise ValueError('Invalid cached state')
                        seen.add(key)
                        dest[at].write(line.rstrip() + b'\n')
            print(f's{i} prepared {len(seen)} prior solves')


if __name__ == '__main__':
    prepare(parser().parse_args())

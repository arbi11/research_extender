"""Restore the prior full s2 caches from the hashed archives and reduced trial."""
from trial import arguments, ATS
import json


def restore(args):
    for at in ATS:
        name = f's2_{at}.jsonl'
        seen = set()
        with (args.work / 'fresh' / name).open('xb') as out:
            for path in (args.assets / 'cache_2.jsonl', args.assets / 'exp2_2.jsonl',
                         args.archive / 'control_s2/new_solves_control.jsonl', args.trial / name):
                with path.open('rb') as f:
                    for line in f:
                        rec = json.loads(line)
                        key = rec['key']
                        if rec['ampere_turns'] == at and key not in seen:
                            if 'mock' in rec or not key.endswith(f'@{at}'):
                                raise ValueError('Invalid seed cache record')
                            out.write(line.rstrip() + b'\n')
                            seen.add(key)
        print(at, len(seen), 'known layouts')


if __name__ == '__main__':
    restore(arguments())

"""Repack the frozen inputs into a private offline kit. Never publish the contents."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'prospective'
BIN = '_toolchain/femm-qt/linux-x86_64/'


def members(args):
    """Allowlist only. The snapshots are from before the completion study."""
    def verified(path, sha):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f'Input differs from the preceding trial: {path.name}')
        return data

    base = json.loads((OLD / 'checksums.json').read_text())
    for name, digest in base['book'].items():
        yield 'book/' + name, verified(args.book / name, digest)
    for name in ('C5/thesis_redo/c5_stageA.py', 'vendor/pyfemm-qt/LICENSE',
                 BIN + 'matlib.dat', BIN + 'femm.lua'):
        yield 'book/' + name, (args.book / name).read_bytes()
    for name in ['exp2_what_if.py', 's0.pt', 's1.pt', 's2.pt']:
        yield 'assets/' + name, verified(args.assets / name, base['assets'][name])
    for name, digest in json.loads((OLD / 'secondary_checksums.json').read_text()).items():
        if name.startswith('rebuilt/'):
            yield 'assets/' + name, verified(args.assets / name, digest)
    for designer in range(3):
        name = f's{designer}/plays.jsonl'
        yield 'archive/' + name, verified(args.archive / name, base['archive'][name])
        for at in (375, 500, 625):
            stem = f's{designer}_{at}'
            for suffix in ['.jsonl', '_20261220.json', '_20261221.json', '_20261222.json']:
                name = stem + suffix
                yield 'trial/' + name, (args.trial / name).read_bytes()
    yield 'trial/scores.json', (args.trial / 'scores.json').read_bytes()
    yield 'historic.txt', args.historic.read_bytes()
    for at in (375, 500, 625):
        name = f's2_{at}.jsonl'
        # Omit physical worker metadata. Sort by key for deterministic reconstruction.
        with (args.seed / name).open() as f:
            records = sorted(map(json.loads, f), key=lambda r: r['key'])
        if any('mock' in r or r['ampere_turns'] != at for r in records):
            raise ValueError('Unexpected solver record')
        fields = ('key', 'ampere_turns', 'iron', 'mean_b', 'force_N', 'flux16')
        yield 'seed/' + name, ''.join(json.dumps({k: r[k] for k in fields},
                                               separators=(',', ':')) + '\n' for r in records).encode()
    for path in sorted(args.wheels.glob('*.whl')):
        yield 'wheels/' + path.name, path.read_bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('book', 'assets', 'archive', 'trial', 'seed', 'historic', 'wheels', 'out'):
        p.add_argument('--' + key, required=True, type=Path)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(HERE.parents[2]):
        p.error('Keep private artifacts outside the checkout')
    expected = json.loads((HERE / 'kit_files.json').read_text())
    written = set()
    with zipfile.ZipFile(args.out, 'x') as z:
        for name, data in members(args):
            if name in written or expected.get(name) != hashlib.sha256(data).hexdigest():
                raise ValueError(f'Unexpected or changed private input: {name}')
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_STORED if name.endswith('.whl') else zipfile.ZIP_DEFLATED
            z.writestr(info, data)
            written.add(name)
        if written != set(expected):
            raise ValueError('Incomplete kit')
    print(f'Wrote {len(written)} validated files. Keep the kit private.')


if __name__ == '__main__':
    main()

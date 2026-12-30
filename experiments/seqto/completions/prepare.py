"""Isolate legal, paid prefixes and strip all later moves and scores."""
import copy
import json
import multiprocessing as mp
import subprocess
import tarfile

from trial import (PAID, IRON, HORIZON, OLD, NEW_SEED, arguments, cases, load, tag, write)


def historical_masks(args):
    from sources import collect
    from generate import check_file
    for group, checks in load(OLD / 'checksums.json').items():
        for name, digest in checks.items():
            check_file(getattr(args, group) / name, digest)
    for name, digest in load(OLD / 'secondary_checksums.json').items():
        check_file(args.assets / name, digest)
    # Include all potential R2 source masks, even the designer it held out.
    blocked = collect(args.assets, args.archive)

    def read_masks(f):
        for line in f:
            if line.strip():
                blocked.add(json.loads(line)['key'].split('@')[0])

    for path in [args.assets / 'cache_2.jsonl', args.assets / 'exp2_2.jsonl',
                 args.archive / 'control_s2/new_solves_control.jsonl']:
        with path.open('rb') as f:
            read_masks(f)
    with subprocess.Popen(['zstd', '-dc', str((args.assets / 'update-18.tar.zst').resolve())],
                          stdout=subprocess.PIPE) as proc:
        found = False
        with tarfile.open(mode='r|', fileobj=proc.stdout) as tf:
            for info in tf:
                if info.name == '_runs/c5_v3_2026-12-16/cache_s2.jsonl':
                    read_masks(tf.extractfile(info))
                    found = True
        while proc.stdout.read(65536):
            pass
        if proc.wait() or not found:
            raise ValueError('Missing early s2 cache')
    return blocked


def trace(record):
    """Full simulator geometry up to and including the exact 195th distinct mask."""
    from ccore_femm import mask_key
    from seqto_v3 import start_layout, START_POS, START_PREV, apply_move
    seen = {}
    for play, (moves, _, _) in enumerate(record['history']):
        mask, pos, prev = start_layout(), START_POS, START_PREV
        seen.setdefault(mask_key(mask), dict(play=play, actions='', pos=pos, prev=prev, iron=int(mask.sum())))
        for j, action in enumerate(moves):
            a = int(action)
            if not 0 <= a < 8 or j >= HORIZON or mask.sum() >= IRON:
                raise ValueError('Move after termination')
            mask, pos, ok, _ = apply_move(mask, pos, prev, a)
            prev = a
            if not ok or mask.sum() > IRON:
                raise ValueError('Illegal move in PPO history')
            key = mask_key(mask)
            seen.setdefault(key, dict(play=play, actions=moves[:j+1], pos=pos, prev=a, iron=int(mask.sum())))
            if len(seen) == PAID:
                if [[k, v['iron']] for k, v in seen.items()] != record['events'][:PAID]:
                    raise ValueError('Paid mask order differs from trajectory')
                return seen
    raise ValueError('Not enough requests')


def prepare_one(task):
    args, (i, at, stream) = task
    from ccore_femm import mask_from_key
    from generate import evaluator
    source = args.work / 'fresh' if stream == NEW_SEED else args.trial
    name = tag(i, at, stream)
    record = load(source / (name + '.json'))
    if len(record['events']) < 200:
        raise ValueError('Budget shortfall in ' + name)
    paid = trace(record)
    dest = args.work / 'first' / (name + '.json')
    if stream == NEW_SEED:
        cfg = copy.copy(args)
        cfg.work = source
        solver = evaluator(cfg, i, at)
        try:
            for key in paid:
                paid[key]['N'] = solver(mask_from_key(key), at)[1]
        finally:
            solver.close()
        native = solver.n_solved
    else:
        # Only the 195 whitelisted observations are handed to the planner.
        with (source / f's{i}_{at}.jsonl').open() as f:
            for row in map(json.loads, f):
                key = row['key'].split('@')[0]
                if key in paid and row['ampere_turns'] == at and 'mock' not in row:
                    paid[key]['N'] = row['force_N']
        native = 0
    if not all(v['N'] > 0 for v in paid.values()):
        raise ValueError('Bad force in paid prefix')
    write(dest, dict(paid=paid, native_prefix=native))
    return name, native


def main():
    args = arguments()
    block = args.work / 'historic.txt'
    if not block.exists():
        banned = historical_masks(args)
        block.write_text(''.join(k + '\n' for k in sorted(banned)))
        print(len(banned), 'distinct historical masks', flush=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for name, n in pool.imap_unordered(prepare_one, [(args, c) for c in cases(args.phase)]):
            print(name, 'prefix complete, new solves', n, flush=True)


if __name__ == '__main__':
    main()

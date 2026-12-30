"""Make eight ordinary PPO histories with independent caches and simulator ports."""
import copy
import json
import multiprocessing as mp
import shutil

from settings import AT, DESIGNER, CACHE, K, NEW, N, check_ports, configured, load, name, save


def initialize(a):
    # Use the original pre-experiment fields plus already measured s2 results.
    known = {}
    with (a.work / 'initial.jsonl').open('x') as out:
        for f in [a.src / 'seed' / CACHE, a.old / 'verify' / CACHE]:
            with f.open() as records:
                for r in map(json.loads, records):
                    key = r['key']
                    if 'mock' in r or r['ampere_turns'] != AT or not key.endswith('@625'):
                        raise ValueError('Invalid cached solver output')
                    signature = (r['force_N'], r['mean_b'], r['flux16'])
                    if known.setdefault(key, signature) != signature:
                        raise ValueError('Inconsistent prior solutions')
                    if known[key] is signature:
                        out.write(json.dumps(r, separators=(',', ':')) + '\n')
    print(len(known), 'initial cached fields for each rollout', flush=True)


def rollout(task):
    a, seed = task
    import generate
    import prepare
    from ccore_femm import mask_from_key
    cfg = copy.copy(a)
    cfg.port = 49100 + NEW.index(seed)
    cfg.work = a.work / 'rollouts' / str(seed)
    cfg.work.mkdir(parents=True)
    shutil.copyfile(a.work / 'initial.jsonl', cfg.work / CACHE)
    generate.K = generate.BUDGET
    print(generate.generate((cfg, DESIGNER, AT, seed)), flush=True)
    record = load(cfg.work / name(seed))
    if len(record['events']) != N + K:
        raise ValueError('Incomplete PPO arm')
    paid = prepare.trace(record)
    solver = generate.evaluator(cfg, DESIGNER, AT)
    try:
        for key in paid:
            paid[key]['N'] = solver(mask_from_key(key), AT)[1]
    finally:
        solver.close()
    save(a.work / 'first' / name(seed), dict(paid=paid, native_prefix=solver.n_solved))
    return seed, record['native'], solver.n_solved


if __name__ == '__main__':
    args = configured()
    check_ports(range(49108, 49116))
    initialize(args)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for result in pool.imap_unordered(rollout, [(args, s) for s in NEW]):
            print('Stream, rollout solves, additional prefix solves', *result, flush=True)

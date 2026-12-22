"""Commit to the selections, then evaluate the union with FEMM 5.

No model is loaded here. The cache changes elapsed time only. All three
branches and PPO pay for their own five distinct requests after the prefix.
"""
import copy
from hashlib import sha256
import multiprocessing as mp
import shutil

from trial import ATS, K, PAID, NEW_SEED, arguments, cases, load, tag, write

ARMS = ('ppo', 'direct', 'local', 'random')


def plan_hashes(work):
    return {tag(*case): sha256((work / 'plans' / (tag(*case) + '.json')).read_bytes()).hexdigest()
            for case in cases()}


def evaluate(task):
    args, i, at = task
    from ccore_femm import mask_from_key
    from generate import evaluator
    cfg = copy.copy(args)
    cfg.work = args.work / 'verify'
    cache = f's{i}_{at}.jsonl'
    # s2's private fresh cache includes all earlier streams' reference solves.
    source = args.work / 'fresh' if i == 2 else args.trial
    if (cfg.work / cache).exists():
        raise FileExistsError('Verification requires a clean output directory')
    shutil.copyfile(source / cache, cfg.work / cache)
    solver = evaluator(cfg, i, at)
    try:
        for case in cases():
            if case[:2] != (i, at):
                continue
            name = tag(*case)
            plan = load(args.work / 'plans' / (name + '.json'))
            paid = load(args.work / 'first' / (name + '.json'))['paid']
            ledger = source if case[2] == NEW_SEED else args.trial
            record = load(ledger / (name + '.json'))
            ppo = [key for key, _ in record['events'][:PAID + K]]
            if list(paid) != ppo[:PAID] or len(set(ppo)) != PAID + K:
                raise ValueError('Wrong baseline or incomplete run')
            selected = dict(ppo=ppo[PAID:], **plan['picks'])
            if set(selected) != set(ARMS):
                raise ValueError('Wrong arm labels')
            forces, native = {}, {}
            for arm in ARMS:
                keys = selected[arm]
                if len(set(keys)) != K or len(keys) != K or set(keys).intersection(paid):
                    raise ValueError('Invalid post-prefix requests')
                before = solver.n_solved
                for key in keys:
                    if key not in forces:
                        force = solver(mask_from_key(key), at)[1]
                        if not 0 < force < float('inf'):
                            raise ValueError('Invalid force')
                        forces[key] = force
                native[arm] = solver.n_solved - before
            write(cfg.work / (name + '.json'), dict(selected=selected, forces=forces, native=native))
            print(name, 'verified', len(forces), 'distinct,', sum(native.values()), 'new', flush=True)
    finally:
        solver.close()


def main():
    args = arguments()
    locks = plan_hashes(args.work)
    dest = args.work / 'locks.json'
    if dest.exists() and load(dest) != locks:
        raise ValueError('Plan changed')
    write(dest, locks)
    print('Locked', len(locks), 'plans before reading subsequent outcomes', flush=True)
    jobs = [(args, i, at) for i in (2, 0, 1) for at in ATS]
    with mp.get_context('fork').Pool(args.workers) as pool:
        pool.map(evaluate, jobs)
    if plan_hashes(args.work) != locks:
        raise ValueError('Selection changed during verification')


if __name__ == '__main__':
    main()

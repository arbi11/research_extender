"""Read only locked choices. Use separate solver workspaces for unseen designs and confirmations."""
import copy
from hashlib import sha256
import json
import math
import multiprocessing as mp

from settings import (ARMS, AT, CACHE, CASES, DESIGNER, K, NEW, N,
                      check_ports, configured, load, name, save)


def geometry(r):
    k, at = r['key'].split('@')
    if (at != '625' or r['ampere_turns'] != AT or 'mock' in r or
            int(k, 16).bit_count() != r['iron'] or not math.isfinite(r['force_N'])):
        raise ValueError('Invalid FEMM record')
    return k


def extract(r):
    return {k: r[k] for k in ('key', 'ampere_turns', 'iron', 'force_N', 'mean_b', 'flux16')}


def read_cache(path):
    with path.open() as f:
        return [extract(row) for row in map(json.loads, f)]


def charged(work):
    locks = load(work / 'locks.json')
    paid, requests = {}, {}
    for s in CASES:
        path = work / 'plans' / name(s)
        if sha256(path.read_bytes()).hexdigest() != locks[path.stem]:
            raise ValueError('Broken selection lock')
        paid[s] = load(work / 'first' / name(s))['paid']
        picks = load(path)['picks']
        events = load(work / 'histories' / name(s))['events']
        baseline = [k for k, _ in events[:N + K]]
        if list(paid[s]) != baseline[:N] or len(set(baseline)) != N + K:
            raise ValueError('Unexpected baseline')
        requests[s] = dict(ppo=baseline[N:], **{arm: picks[arm] for arm in ARMS[1:]})
        for keys in requests[s].values():
            if len(set(keys)) != K or len(keys) != K or set(keys) & set(paid[s]):
                raise ValueError('Not five unspent designs')
    return paid, requests


def prior(work):
    old = read_cache(work / 'initial.jsonl')
    known = {geometry(r): r for r in old}
    physical = {}
    for s in NEW:
        rows = read_cache(work / 'rollouts' / str(s) / CACHE)
        if rows[:len(old)] != old:
            raise ValueError('Starting cache mismatch')
        added = rows[len(old):]
        record = load(work / 'histories' / name(s))
        prefix = load(work / 'first' / name(s))
        if len(added) != record['native'] + prefix['native_prefix']:
            raise ValueError('Wrong count of executed solves')
        keys = [geometry(r) for r in added]
        if len(keys) != len(set(keys)) or not set(keys) <= {k for k, _ in record['events']}:
            raise ValueError('Unexpected generation solve')
        physical[s] = keys
        for k, row in zip(keys, added):
            if known.setdefault(k, row) != row:
                raise ValueError('Inconsistent repeated force or field')
    return known, physical


def worker(task):
    from ccore_femm import mask_from_key
    from generate import evaluator
    cfg, step, index, keys = task
    cfg = copy.copy(cfg)
    cfg.work = cfg.work / step / str(index)
    cfg.work.mkdir(parents=True)
    cfg.port = (49200 if step == 'verify' else 49300) + index
    solver = evaluator(cfg, DESIGNER, AT)
    try:
        for key in keys:
            if not math.isfinite(solver(mask_from_key(key), AT)[1]):
                raise ValueError('Invalid measured force')
    finally:
        solver.close()
    if solver.n_solved != len(keys):
        raise ValueError('Expected one empty-cache solve per request')
    rows = read_cache(cfg.work / CACHE)
    if [geometry(r) for r in rows] != keys:
        raise ValueError('Unexpected physical solve order')
    return rows


def solve(a, step, keys):
    count = min(a.workers, len(keys))
    if not count:
        return {}
    check_ports(range((49208 if step == 'verify' else 49308),
                      (49208 if step == 'verify' else 49308) + count))
    tasks = [(a, step, i, keys[i::count]) for i in range(count)]
    with mp.get_context('fork').Pool(count) as pool:
        return {geometry(row): row for rows in pool.map(worker, tasks) for row in rows}


def check_targets(paid, requests, truth):
    targets = set()
    for s in CASES:
        prefix = max(paid[s], key=lambda k: paid[s][k]['N'])
        for arm in ('ppo', 'direct', 'diverse'):
            top = max(requests[s][arm], key=truth.get)
            targets.add(max((prefix, top), key=truth.get))
            if arm != 'ppo':
                targets.add(top)
    return sorted(targets)


def main():
    a = configured()
    w = a.work
    paid, req = charged(w)
    known, physical = prior(w)
    used = {key for seed in paid for key in paid[seed]}
    for s in CASES:
        if any(known[k]['force_N'] != v['N'] for k, v in paid[s].items()):
            raise ValueError('Incorrect paid label')
        for keys in req[s].values():
            used.update(keys)
    unseen = sorted(used - known.keys())
    print('Locked choices verified. New verification solves', len(unseen), flush=True)
    known.update(solve(a, 'verify', unseen))
    if charged(w) != (paid, req):
        raise ValueError('Plans changed during verification')
    truth = {k: known[k]['force_N'] for k in used}
    for s in CASES:
        force = {k: truth[k] for keys in req[s].values() for k in keys}
        save(w / 'labels' / name(s), dict(selected=req[s], forces=force))
    with (w / 'ledger.jsonl').open('x') as out:
        for k in sorted(used):
            out.write(json.dumps(known[k], separators=(',', ':')) + '\n')
    save(w / 'physical.json', dict(rollouts=physical, verification=unseen))
    targets = check_targets(paid, req, truth)
    print('Independent confirmations', len(targets), flush=True)
    confirmations = solve(a, 'checks', targets)
    measured = {k: r['force_N'] for k, r in confirmations.items()}
    save(w / 'confirmations.json', measured)
    largest = max(abs(truth[k] - measured[k]) for k in targets)
    if largest > 0.001:
        raise ValueError('Independent confirmation failed')
    print('Maximum difference in N', largest, flush=True)


if __name__ == '__main__':
    main()

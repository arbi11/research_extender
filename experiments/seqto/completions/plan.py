"""Two-wave search using only the spent prefix, static geometry and the frozen rebuild."""
from collections import deque
from functools import lru_cache
from hashlib import sha256
import multiprocessing as mp
import threading
import time

import numpy as np

from trial import HORIZON, IRON, K, OLD, PAID, arguments, cases, load, tag, write


@lru_cache(maxsize=None)
def transitions(position, previous_soft):
    # An accepted move adds one fixed brush footprint, independent of the old
    # mask. Obtain that footprint from the book and OR it with the current mask.
    from ccore_femm import mask_key
    from seqto_v3 import apply_move
    zero = np.zeros((18, 35), dtype=np.int32)
    out = []
    for a in range(8):
        brush, pos, ok, _ = apply_move(zero, position, 0 if previous_soft else 4, a)
        if ok:
            out.append((int(mask_key(brush), 16), pos, a < 4, str(a)))
    return out


def continuations(key, anchor):
    """Enumerate terminal masks. First visit gives a shortest legal suffix."""
    cap = min(18, HORIZON - len(anchor['actions']))
    start = (int(key, 16), tuple(anchor['pos']), anchor['prev'] < 4)
    frontier = deque([(*start, '')])
    seen, complete = {start}, set()
    expanded = 0
    while frontier and expanded < 12000:
        mask, pos, soft, seq = frontier.popleft()
        expanded += 1
        for brush, dest, mode, letter in transitions(pos, soft):
            new = mask | brush
            iron = new.bit_count()
            if iron == IRON:
                if new not in complete:
                    complete.add(new)
                    yield format(new, '0158x'), seq + letter
            elif iron < IRON and len(seq) + 1 < cap:
                state = (new, dest, mode)
                if state not in seen:
                    seen.add(state)
                    frontier.append((*state, seq + letter))


def anchors(paid):
    result = []
    for lo, hi, limit in [(172, 179, 8), (160, 171, 5), (140, 159, 3)]:
        eligible = [k for k, r in paid.items()
                    if lo <= r['iron'] <= hi and HORIZON - len(r['actions']) >= 6]
        result.extend(sorted(eligible, key=lambda k: (-paid[k]['N'], k))[:limit])
    return result


def propose(paid, excluded, predict):
    if len(paid) != PAID:
        raise ValueError('Expected exactly 195 distinct paid masks')
    parents = anchors(paid)
    generators = {k: continuations(k, paid[k]) for k in parents}
    candidates = {}

    def offer(parent, limit, wave):
        count = 0
        for k, suffix in generators[parent]:
            if k in paid or k in excluded or k in candidates:
                continue
            candidates[k] = dict(parent=parent, suffix=suffix, wave=wave)
            count += 1
            if count == limit:
                break

    for parent in parents:
        offer(parent, 24, 1)
    scores = predict(parents + list(candidates))
    best = {}
    for key, rec in candidates.items():
        parent = rec['parent']
        best[parent] = max(best.get(parent, -np.inf), scores[key])
    for parent in sorted(best, key=lambda k: (-best[k], k))[:4]:
        offer(parent, 72, 2)
    if len(candidates) < K:
        for parent in parents:
            offer(parent, None, 3)
    if len(candidates) < K:
        raise ValueError('Insufficient completions')
    scores.update(predict([k for k in candidates if k not in scores]))
    for k, rec in candidates.items():
        p = rec['parent']
        rec.update(score=scores[k], local=paid[p]['N'] + scores[k] - scores[p])
    return candidates, {p: scores[p] for p in parents}


def select(candidates, i, at, stream):
    ordered = sorted(candidates)
    rng = np.random.default_rng([i, at, stream, 51])
    return dict(direct=sorted(ordered, key=lambda k: -candidates[k]['score'])[:K],
                local=sorted(ordered, key=lambda k: -candidates[k]['local'])[:K],
                random=[ordered[j] for j in rng.choice(len(ordered), size=K, replace=False)])


def plan_one(case):
    import torch
    from ccore_femm import mask_from_key, mask_key
    from exp2_what_if import Guesser
    i, at, stream = case
    name = tag(*case)
    paid = load(settings.work / 'first' / (name + '.json'))['paid']
    model = Guesser(str(settings.assets / 'rebuilt'), torch, threading.Lock(), 18, 35,
                    mask_key, n_members=3)

    def predict(keys):
        if not keys:
            return {}
        values = model.predict([mask_from_key(k) for k in keys], at, keys=keys)
        if not np.isfinite(values).all():
            raise ValueError('Invalid model output')
        return dict(zip(keys, map(float, values), strict=True))

    start = time.monotonic()
    candidates, parents = propose(paid, banned, predict)
    picks = select(candidates, i, at, stream)
    out = settings.work / 'plans' / (name + '.json')
    write(out, dict(parents=parents, candidates=candidates, picks=picks,
                    predictions=model.n_pred, seconds=time.monotonic() - start))
    return name, len(candidates), sha256(out.read_bytes()).hexdigest()


def main():
    global settings, banned
    from generate import check_file
    settings = arguments()
    for path, digest in load(OLD / 'secondary_checksums.json').items():
        if path.startswith('rebuilt/'):
            check_file(settings.assets / path, digest)
    check_file(settings.assets / 'exp2_what_if.py',
               load(OLD / 'checksums.json')['assets']['exp2_what_if.py'])
    banned = set((settings.work / 'historic.txt').read_text().splitlines())
    with mp.get_context('fork').Pool(settings.workers) as pool:
        for row in pool.imap_unordered(plan_one, cases(settings.phase)):
            print(*row, flush=True)


if __name__ == '__main__':
    main()

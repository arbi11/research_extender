"""Verify local proposals by legal replay and classify any missed proposal.

Pass the seed as a 158-digit hex key. Make neighbor.py and the original book
controller importable. This verifier does not call a force predictor or FEMM.
"""
from collections import Counter

from neighbor import candidates, grid, witness


def relax(target):
    """Upper bound on the iron a legal path could cover within a target.

    Iron can only be added. For a path ending at target, every intermediate
    brush must be contained in it. Visit every allowed head and previous-move
    type, ignoring the 75-move bound and allowing incompatible paths to share
    their iron. Any uncovered target cell proves the target is impossible.
    """
    upper, start, _, edges = grid()
    seen = {start}
    frontier = [start]
    for src in frontier:
        for brush, dest, _ in edges[src]:
            if brush & ~target:
                continue
            upper |= brush
            if dest not in seen:
                seen.add(dest)
                frontier.append(dest)
    return upper


def certify(key):
    from ccore_femm import mask_key
    from seqto_v3 import START_POS, START_PREV, apply_move, start_layout
    counts = Counter()
    seen = set()
    steps = 0
    for alt in candidates(key):
        if alt in seen:
            raise ValueError('Repeated target')
        seen.add(alt)
        size, odd = divmod((int(key, 16) ^ int(alt, 16)).bit_count(), 2)
        if odd or size not in (1, 2, 3):
            raise ValueError('Unexpected exchange size')
        path = witness(alt)
        if path is None:
            state = 'impossible' if relax(int(alt, 16)) != int(alt, 16) else 'unresolved'
            counts[size, state] += 1
            continue
        mask, pos, prev = start_layout(), START_POS, START_PREV
        for action in map(int, path):
            mask, pos, ok, _ = apply_move(mask, pos, prev, action)
            if not ok or int(mask.sum()) > 180:
                raise ValueError('Illegal move')
            prev = action
        if len(path) > 75 or mask_key(mask) != alt or int(mask.sum()) != 180:
            raise ValueError('Invalid endpoint')
        counts[size, 'valid'] += 1
        steps += len(path)
    return {'checked_moves': steps, 'by_size': {
        i: {state: counts[i, state] for state in ('valid', 'impossible', 'unresolved')}
        for i in (1, 2, 3)}}


if __name__ == '__main__':
    import json
    import sys
    print(json.dumps(certify(sys.argv[1]), indent=2))

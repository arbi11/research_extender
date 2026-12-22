"""Independently screen every one-cell exchange and replay each top choice. No solves."""
import argparse
from base64 import b64decode
from pathlib import Path

import numpy as np

from search13 import initialize, check, read, replay
from recommend import score
from neighbor import witness


def dilate(mask):
    """Square 3x3 dilation. All design cells lie away from the outer grid columns."""
    horizontal = mask | (mask >> 1) | (mask << 1)
    return horizontal | (horizontal >> 35) | (horizontal << 35)


def audit(a):
    model, _, history, _ = initialize(a)
    from ccore_femm import DESIGN_CELLS, mask_key
    from seqto_v3 import start_layout
    cells = [1 << (631 - 35 * r - c) for r, c in DESIGN_CELLS]
    check(all(0 < c < 34 for _, c in DESIGN_CELLS), 'Guard columns')
    domain = sum(cells)
    start = int(mask_key(start_layout()), 16)
    parents = read(a.work / 'stage1.csv')
    choices = read(a.work / 'decisions.csv')
    starts = {p['key'] for p in parents}
    check(len(parents) == len(choices) == len(starts) == 80, 'Parent count')
    check(not history.intersection(starts), 'Historical starting layout')
    blocked = history | starts
    total, covered, skipped = 0, 0, 0
    children = {}
    for number, (row, choice) in enumerate(zip(parents, choices), 1):
        check(int(row['call']) == int(choice['parent']) == number, 'Parent order')
        src = int(row['key'], 16)
        check(src.bit_count() == 180 and src & domain == src and src & start == start,
              'Parent geometry')
        donors = [b for b in cells if src & b]
        recipients = [b for b in cells if not src & b]
        keys = []
        for donor in donors:
            for recipient in recipients:
                total += 1
                target = src ^ donor ^ recipient
                if target & start != start:
                    continue
                # A valid brush center cannot touch any design-window vacancy.
                # Dilation of all such centers reconstructs the maximum paintable
                # subset, clipped at the domain boundaries. A path is still needed.
                centers = domain & ~dilate(domain ^ target)
                if dilate(centers) & domain == target:
                    key = format(target, '0158x')
                    if key not in blocked:
                        keys.append(key)
        check(len(keys) == int(choice['covered']) > 0, f'Coverage at parent {number}')
        covered += len(keys)
        field = 2 * np.frombuffer(b64decode(row['flux16'], validate=True), '<f2').astype(float)
        predictions = score(model, row['key'], field, keys)
        ranked = sorted(zip(keys, predictions), key=lambda p: (-round(float(p[1]), 10), p[0]))
        for key, value in ranked:
            path = witness(key)
            if path is None:
                skipped += 1
                continue
            check(key == choice['top_key'] and path == choice['top_actions'],
                  f'Top path at parent {number}')
            replay(dict(key=key, actions=path))
            check(round(float(value), 10) == float(choice['original_N']) and
                  int(value > 0) == int(choice['raw_move']), f'Score at parent {number}')
            child = children.setdefault(key, 81 + len(children)) if value > 0 else 0
            check(child == int(choice['child']), f'Child index at parent {number}')
            break
        else:
            raise ValueError(f'No certified choice at parent {number}')
    print(f'Verified {len(parents)} menus, {total} possible exchanges, '
          f'{covered} fresh brush-covered candidates, {skipped} higher ranks without a witness, '
          f'{len(children)} distinct positive choices.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'base', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    audit(parser.parse_args())

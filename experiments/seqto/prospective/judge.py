"""Lock full-layout choices before requesting forces, then evaluate every arm."""
import hashlib
import json
import multiprocessing as mp
import threading

import numpy as np
import torch

from generate import (LEVELS, STREAMS, IRON, evaluator, check_file, parser, setup, save)

BUDGETS = (100, 150, 200)
ARMS = ('ppo', 'arrival', 'frozen', 'residual', 'spatial')
RUNNER_SHA = '47845e488277c408e5bf7a9f8f8fb2075e58381411c4bfff8a447fe1509fb0de'


def verify_events(record):
    """Rebuild the full ordered request ledger from moves without using any labels."""
    from seqto_v3 import start_layout, apply_move, START_POS, START_PREV
    from ccore_femm import mask_key
    events = {}
    for moves, expected, size in record['history']:
        mask, pos, prev = start_layout(), START_POS, START_PREV
        events[mask_key(mask)] = int(mask.sum())
        for a in map(int, moves):
            if mask.sum() >= IRON or a not in range(8):
                raise ValueError('Invalid action after truncation')
            mask, pos, allowed, _ = apply_move(mask, pos, prev, a)
            prev = a
            if not allowed or mask.sum() > IRON:
                raise ValueError('Illegal move')
            events[mask_key(mask)] = int(mask.sum())
        if len(moves) > 75 or mask_key(mask) != expected or len(events) != size:
            raise ValueError('Trajectory could not be replayed')
    if list(events.items()) != list(map(tuple, record['events'])):
        raise ValueError('Ledger order mismatch')


def plan(args):
    import sys
    from ccore_femm import mask_key, mask_from_key
    from ranking import fit, rank, prefix
    check_file(args.assets / 'exp2_what_if.py', RUNNER_SHA)
    sys.path.insert(0, str(args.assets))
    from exp2_what_if import Guesser
    model = Guesser(str(args.assets / 'guesser'), torch, threading.Lock(), 18, 35, mask_key)
    for i in range(3):
        designer = f's{i}'
        correction = fit(args.archive, designer)
        archive = json.loads((args.archive / designer / f'results_exp2_{designer}.json').read_text())
        for at in LEVELS:
            archived = archive['contestants']['A'][str(float(at))]['charged_layouts'][:10]
            scores = model.predict([mask_from_key(x['key']) for x in archived], at)
            if not np.allclose(scores, [x['pred_N'] for x in archived], atol=0.0005, rtol=0):
                raise ValueError('Original surrogate parity failed')
            for stream in STREAMS:
                tag = f'{designer}_{at}_{stream}'
                record = json.loads((args.work / (tag + '.json')).read_text())
                verify_events(record)
                events = record['events']
                plans = []
                for budget in BUDGETS:
                    paid, sub, full = prefix(events, budget)
                    scores = model.predict([mask_from_key(k) for k in full], at) if full else []
                    selected = rank(correction, at, full, scores)
                    plans.append(dict(budget=budget, ppo=paid, sub=sub, full=full, choices=selected,
                                      train_overlap=len(set(full) & correction.train_masks),
                                      archive_overlap=len(set(full) & correction.old_by_at[at])))
                dest = args.work / (tag + '_choices.json')
                save(dest, plans)
                print('Locked', tag, hashlib.sha256(dest.read_bytes()).hexdigest()[:16], flush=True)


def judge_case(task):
    args, i, at = task
    from ccore_femm import mask_from_key
    solver = evaluator(args, i, at)
    rows = []
    try:
        for stream in STREAMS:
            tag = f's{i}_{at}_{stream}'
            plans = json.loads((args.work / (tag + '_choices.json')).read_text())
            # The physical union is evaluated once. Each arm has its own ledger.
            official, diagnostic = {}, {}
            for trial in plans:
                for k in trial['ppo'] + trial['sub'] + sum(trial['choices'].values(), []):
                    official[k] = None
                for k in trial['full']:
                    diagnostic[k] = None
            start = solver.n_solved
            for k in official:
                official[k] = solver(mask_from_key(k), at)[1]
            boundary = solver.n_solved
            for k in diagnostic:
                diagnostic[k] = official[k] if k in official else solver(mask_from_key(k), at)[1]
            if not np.isfinite([*official.values(), *diagnostic.values()]).all():
                raise ValueError('Nonfinite FEMM force')
            for trial in plans:
                sub, full, ppo = trial['sub'], trial['full'], trial['ppo']
                choices = trial['choices']
                costs = {'ppo': ppo, **{name: sub + picks for name, picks in choices.items()}}
                if any(len(keys) != len(set(keys)) or len(keys) != len(ppo) for keys in costs.values()):
                    raise ValueError('Cost mismatch')
                best = {arm: max(official[k] for k in keys) for arm, keys in costs.items()}
                def full_best(keys):
                    return max((diagnostic[k] for k in keys), default=None)

                rows.append(dict(designer=f's{i}', at=at, stream=stream, budget=trial['budget'],
                                 paid=len(ppo), generation=len(sub), full_pool=len(full),
                                 train_overlap=trial['train_overlap'], archive_overlap=trial['archive_overlap'],
                                 sub_N=max(official[k] for k in sub), full_oracle_N=full_best(full),
                                 **{f'{arm}_N': value for arm, value in best.items()},
                                 **{f'{arm}_full_N': full_best(keys) for arm, keys in choices.items()}))
            save(args.work / (tag + '_forces.json'),
                 dict(force={**official, **diagnostic}, native_verified=boundary - start,
                      native_diagnostic=solver.n_solved - boundary))
            print('Scored', tag, 'new verification', boundary - start,
                  'new diagnostic', solver.n_solved - boundary, flush=True)
    finally:
        solver.close()
    return rows


def main():
    args = parser().parse_args()
    setup(args)
    plan(args)
    tasks = [(args, i, at) for i in range(3) for at in LEVELS]
    with mp.get_context('fork').Pool(args.workers) as pool:
        rows = [row for group in pool.map(judge_case, tasks) for row in group]
    save(args.work / 'scores.json', rows)


if __name__ == '__main__':
    main()

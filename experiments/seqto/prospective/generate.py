"""Generate new PPO streams with the original SeqTO-v3 environment and FEMM 5."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

LEVELS = (375, 500, 625)
STREAMS = (20261220, 20261221, 20261222)
BUDGET, IRON, K = 200, 180, 5
BASE_SHA = '748d43b20bdbebaf6697cf7d45af3e7511a05d5e1e958f0b053a33fce2c2ae03'


class EndPlay(Exception):
    """At the hard cap all legal continuations preserve the same mask."""


class EndBudget(Exception):
    """The last paid state is counted before interrupting the play."""


def save(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, allow_nan=False) + '\n')
    tmp.replace(path)


def check_file(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {path.name}')


def setup(args):
    c5 = args.book / 'C5'
    sys.path[:0] = [str(c5 / 'thesis_redo'), str(c5), str(args.book / 'vendor/pyfemm-qt')]
    os.environ.setdefault('FEMM_DIR', str(args.book / '_toolchain/femm-qt/linux-x86_64'))
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    torch.set_num_threads(1)
    check_file(c5 / 'ccore_seqto_dqn.fem', BASE_SHA)
    args.work.mkdir(parents=True, exist_ok=True)


def evaluator(args, designer, at):
    from ccore_femm import FemmEvaluator
    stem = args.work / f's{designer}_{at}'
    base = args.book / 'C5/ccore_seqto_dqn.fem'

    def log(message):
        with stem.with_suffix('.log').open('a') as f:
            print(message, file=f)

    return FemmEvaluator(str(base), str(stem.with_suffix('.fem')), log,
                         str(stem.with_suffix('.jsonl')), restart_every=5, settle_s=0.45,
                         port=args.port + 3 * designer + LEVELS.index(at))


def generate(task):
    args, i, at, stream = task
    import c5_v3_ppo as runner
    from ccore_femm import mask_key, mask_from_key
    from net_seqto import ActorCritic
    tag = f's{i}_{at}_{stream}'
    out = args.work / (tag + '.json')
    if out.exists():
        return tag + ' already generated'
    with (args.archive / f's{i}/plays.jsonl').open() as f:
        reference = next(r for r in map(json.loads, f)
                         if r['contestant'] == 'A' and r['at'] == at and r['play'] == 0)
    policy = ActorCritic(in_channels=9, action_size=8)
    policy.load_state_dict(torch.load(args.assets / f's{i}.pt', map_location='cpu', weights_only=True))
    policy.eval()
    _, curve = runner.parse_bh_curve(str(args.book / 'C5/ccore_seqto_dqn.fem'))
    config = SimpleNamespace(max_steps=75, reward='delta_force', flip_aug=False, seed=i,
                             sat_plane=True, mu_table=runner.MuTable(curve), penalty_norm=0.01)
    solver = evaluator(args, i, at)
    seen, sub, full = {}, {}, []
    history = []

    def query(mask, excitation):
        if excitation != at:
            raise ValueError('Excitation changed')
        key = mask_key(mask)
        iron = int(mask.sum())
        if iron > IRON:
            raise ValueError('Iron cap exceeded')
        if key not in seen:
            seen[key] = iron
            if iron == IRON:
                full.append(key)
            else:
                b, force, flux = solver(mask, at)
                if not np.isfinite(force) or not np.isfinite(flux).all():
                    raise ValueError('Nonfinite solve')
                sub[key] = (b, force, flux.astype(np.float16).astype(np.float32))
            if len(sub) + min(K, len(full)) == BUDGET:
                raise EndBudget
        if iron == IRON:
            raise EndPlay
        return sub[key]

    env = runner.ExcEnv(config, query, 0)
    level = next(t for t in runner.ORDER if runner.SCEN[t]['ampere_turns'] == at)
    # The reward divisor is unused by this fixed, feed-forward policy.
    env.configure(level, 1.0)
    try:
        with torch.inference_mode():
            for p in range(300):
                noise = (np.random.default_rng([i, at, p, stream]).gumbel(size=(75, 8))
                         if p else np.zeros((75, 8)))
                moves = []
                stop = False
                try:
                    obs = env.reset()
                    for t in range(75):
                        legal = env.allowed()
                        if not legal:
                            break
                        logits, _ = policy(torch.from_numpy(obs[None]).float())
                        scores = logits[0].numpy().astype(float) + noise[t]
                        a = int(legal[np.argmax(scores[legal])])
                        moves.append(a)
                        obs, _, done, _ = env.step(a)
                        if done:
                            break
                except EndPlay:
                    pass
                except EndBudget:
                    stop = True
                key = mask_key(env.env.iron_mask)
                actions = ''.join(map(str, moves))
                history.append([actions, key, len(seen)])
                if p == 0:
                    if key != reference['final_key'] or not reference['actions'].startswith(actions):
                        raise ValueError(f'{tag} did not reproduce the greedy layout')
                    # Check the ordinary arm's first endpoint. Never feed its label to the ranker.
                    greedy = solver(mask_from_key(key), at)[1]
                    error = abs(greedy - reference['final_force_N'])
                    if error > 0.001:
                        raise ValueError(f'{tag} greedy force mismatch {error}')
                    print(tag, 'greedy verified', round(greedy, 5), flush=True)
                if stop:
                    break
    finally:
        solver.close()
    save(out, dict(designer=f's{i}', at=at, stream=stream, greedy_error=error,
                   events=list(seen.items()), history=history, native=solver.n_solved))
    return f'{tag} plays={len(history)} sub={len(sub)} full={len(full)} new={solver.n_solved}'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('book', 'archive', 'assets', 'work'):
        p.add_argument('--' + arg, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--port', type=int, default=48760)
    return p


def main():
    args = parser().parse_args()
    setup(args)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for stream in STREAMS:
            jobs = [(args, i, at, stream) for i in range(3) for at in LEVELS]
            for result in pool.imap_unordered(generate, jobs):
                print(result, flush=True)


if __name__ == '__main__':
    main()

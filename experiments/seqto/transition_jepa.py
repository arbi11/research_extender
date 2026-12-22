"""Action-conditioned transition pilot. See protocol.md. Run python transition_jepa.py DATA_ROOT.
All training is local NumPy. The teacher receives a matched successor only in training.
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import json, argparse, base64
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
OUT = Path('transition')
SEEDS = (17, 29, 53)
ARMS = ('force', 'delta_field', 'ema_jepa', 'shuffle_jepa', 'residual_jepa')
EPOCHS = 50


def read(fp):
    with fp.open() as f:
        for line in f:
            yield json.loads(line)


def pool(z):
    return z.reshape(-1, 6, 3, 7, 5).mean((2, 4)).reshape(-1, 42)


def load(root):
    store = {}
    idx = {}
    raw = 0
    for s in range(3):
        for r in read(root / f'control_s{s}' / 'new_solves_control.jsonl'):
            raw += 1
            h, at = r['key'].split('@')
            f = r['force_N']
            at = int(at)
            assert f > 0 and at == r['ampere_turns'] and (not r.get('mock'))
            name = (h, at)
            xy = (at, round(f, 10))
            if idx.setdefault(xy, name) != name:
                raise ValueError('Ambiguous (excitation, force) pair in solver cache.')
            mask = np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:630].astype('f')
            field = np.frombuffer(base64.b64decode(r['flux16'], validate=True), dtype='<f2').astype('f') * 2
            assert field.size == 630 and mask.sum() == r['iron'] and (field.min() >= 0) and (field.max() <= 2)
            if name in store:
                assert abs(store[name][0] - f) < 1e-09 and np.array_equal(field, store[name][2])
            store[name] = (f, mask, field)
    ids = {k: i for i, k in enumerate(store)}
    values = list(store.values())
    F = np.array([v[0] for v in values])
    M = np.stack([v[1] for v in values])
    B = np.stack([v[2] for v in values])
    H = np.array([k[0] for k in store])
    A = np.array([k[1] for k in store])
    edges = defaultdict(set)
    cand = defaultdict(set)
    baseline = {}
    counts = defaultdict(int)
    for s in range(3):
        for d in read(root / f'control_s{s}' / 'decisions.jsonl'):
            if d['arm'] != 'O':
                continue
            counts['logged_O_moves'] += 1
            at = int(d['at'])
            key = idx.get((at, round(d['cur'], 10)))
            if key is None:
                continue
            i = ids[key]
            poolset = set()
            complete = True
            for n, y, pred in zip(d['new'], d['femm'], d['pred']):
                if n <= 0:
                    continue
                k = idx.get((at, round(y, 10)))
                if k is None:
                    complete = False
                    continue
                j = ids[k]
                delta = M[j] - M[i]
                yy, xx = np.where(delta.reshape(18, 35) > 0)
                assert delta.min() >= 0 and delta.sum() == n and (np.ptp(yy) < 3) and (np.ptp(xx) < 3)
                edges[s].add((i, j))
                poolset.add(j)
                if abs(baseline.setdefault((i, j), pred) - pred) >= 0.0001:
                    raise ValueError('Inconsistent predictions for the same transition.')
            if complete and len(poolset) > 1:
                cand[s].add((i, tuple(sorted(poolset))))
    return (H, A, F, M, B, edges, cand, baseline, dict(counts, raw=raw, records=len(store), geometries=len(set(H)), unique_edges=len(set.union(*edges.values()))))


def normal(x, tr, floor):
    return ((x - x[tr].mean(0)) / np.maximum(x[tr].std(0), floor)).clip(-8, 8).astype('f')


def data(fold, ds):
    H, A, F, M, B, edges, cand, baseline, _ = ds
    test = sorted(edges[fold])
    blocked = {H[i] for t in test for i in t}
    train = sorted({t for s in edges if s != fold for t in edges[s] if all((H[i] not in blocked for i in t))})
    assert not {H[i] for t in train for i in t} & blocked
    n = len(train)
    tr = np.arange(n)
    te = np.arange(n, n + len(test))
    I, J = np.array(train + test).T
    mb = pool(M)
    bb = pool(B)
    state = np.hstack([mb, bb])
    S = normal(state, np.unique(np.r_[I[tr], J[tr]]), 0.02)
    delta = M[J] - M[I]
    num = delta.sum(1)
    # Cell selection and all neighborhood features refer to the PRE-action grid.
    Y,X=np.mgrid[:18,:35];cx=delta@X.ravel()/num;cy=delta@Y.ravel()/num
    patch_mean = (B[I] * delta).sum(1) / num
    patch_max = (B[I] * delta).max(1)
    action=np.column_stack([pool(delta)*3,(cx-17)/17,(cy-8.5)/8.5,num/9,patch_mean,patch_max,
                            (A[I]-375)/250,(np.log(F[I]+.01)-2*np.log(A[I]/1000))/3,M[I].sum(1)/180]).astype('f')
    # The target transform preserves ordering and compresses large force changes.
    value=np.arcsinh(100*(F[J]/F[I]-1))
    y = normal(value, tr, 0.01)[:, None]
    increment = normal(bb[J] - bb[I], tr, 0.001)
    pos = {t: a for a, t in enumerate(test)}
    groups = []
    allsets = []
    for i, js in sorted(cand[fold]):
        g = np.array([pos[i, j] for j in js])
        allsets.append(g)
        if min(F[list(js)]) < 0.99 * max(F[list(js)]):
            groups.append(g)
    return dict(a=A[I],p=S[I],q=S[J],x=action,y=y,dy=increment,tr=tr,te=te,
                mu=value[tr].mean(),sd=value[tr].std(),true=F[J[te]],current=F[I[te]],
                old=np.array([baseline[e] for e in test]),groups=groups,allsets=allsets,
                masks=len(blocked),parent=I[te],child=J[te])


def ln(z):
    t = z - z.mean(1, keepdims=True)
    return t / np.sqrt((t * t).mean(1, keepdims=True) + 1e-05)


def fit(d, arm, seed):
    rng = np.random.default_rng(seed)
    def w(a, b):
        return rng.normal(0, np.sqrt(2 / (a + b)), (a, b)).astype('f')
    def b(a):
        return np.zeros(a, 'f')
    # E(s) is the online representation. G(E(s),a) predicts a representation AND force.
    params=[w(84,32),b(32),w(32+d['x'].shape[1],64),b(64),w(64,1),b(1),w(64,42),b(42),w(64,32),b(32)]
    E, e, G, g, V, v, L, l, Z, z = params
    teacher = E.copy()
    bias = e.copy()
    mom = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    p, x, y, q, dy, tr = [d[k] for k in ('p', 'x', 'y', 'q', 'dy', 'tr')]
    target = np.arange(len(p))
    if arm == 'shuffle_jepa':
        gen = np.random.default_rng(seed + 301)
        for a in np.unique(d['a'][tr]):
            ii = tr[d['a'][tr] == a]
            target[ii] = gen.permutation(ii)
    step = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(tr)
        lr = 0.002 * (0.1 + 0.9 * (1 + np.cos(epoch * np.pi / EPOCHS)) / 2)
        for base in range(0, len(tr), 128):
            r = order[base:base + 128]
            size = len(r)
            h = np.tanh(p[r] @ E + e)
            c = np.concatenate([h, x[r]], axis=1)
            m = np.maximum(c @ G + g, 0)
            dv = (m @ V + v - y[r]) * (2 / size)
            dm = dv @ V.T
            if arm == 'delta_field':
                dl = (m @ L + l - dy[r]) * (2 / (size * 42))
                dm += dl @ L.T
            if arm.endswith('jepa'):
                # No gradient through teacher. Layer-normalize each 32-d target.
                tgt=ln(np.tanh(q[target[r]]@teacher+bias))
                if arm == 'residual_jepa':
                    tgt = 4 * (tgt - ln(np.tanh(p[r] @ teacher + bias)))
                dz = (m @ Z + z - tgt) * (2 / (size * 32))
                dm += dz @ Z.T
            dm *= m > 0
            dh = dm @ G[:32].T * (1 - h * h)
            grads = [p[r].T @ dh, dh.sum(0), c.T @ dm, dm.sum(0), m.T @ dv, dv.sum(0)]
            if arm == 'delta_field':
                grads.extend([m.T @ dl, dl.sum(0)])
            if arm.endswith('jepa'):
                grads.extend([None, None, m.T @ dz, dz.sum(0)])
            step += 1
            alpha = lr * np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
            for i, grad in enumerate(grads):
                if grad is None:
                    continue
                mom[i] *= 0.9
                mom[i] += 0.1 * grad
                var[i] *= 0.999
                var[i] += 0.001 * grad * grad
                params[i] -= alpha * mom[i] / (np.sqrt(var[i]) + 1e-08)
            teacher *= 0.99
            teacher += 0.01 * E
            bias *= 0.99
            bias += 0.01 * e
    r = d['te']
    h = np.tanh(p[r] @ E + e)
    m = np.maximum(np.concatenate([h, x[r]], axis=1) @ G + g, 0)
    pred = d['current'] * (1 + np.sinh(((m @ V + v).ravel() * d['sd'] + d['mu']).clip(-8, 8)) / 100)
    diag = {}
    if arm.endswith('jepa'):
        y2 = ln(np.tanh(q[r] @ teacher + bias))
        y1 = ln(np.tanh(p[r] @ teacher + bias))
        yp = m @ Z + z
        def mse(a, b):
            return float(((a - b) ** 2).mean())
        # Compare against the identity shortcut and a within-AT shuffled input action.
        x2=x[r].copy();prng=np.random.default_rng(710+seed)
        for at in np.unique(d['a'][r]):
            ix = np.flatnonzero(d['a'][r] == at)
            x2[ix, :-3] = x2[prng.permutation(ix), :-3]
        ysh = np.maximum(np.hstack([h, x2]) @ G + g, 0) @ Z + z
        if arm == 'residual_jepa':
            yp = y1 + yp / 4
            ysh = y1 + ysh / 4
        eig = np.linalg.eigvalsh(np.cov(y2.T)).clip(1e-10)
        prob = eig / eig.sum()
        diag=dict(teacher_rank=np.exp(-np.dot(prob,np.log(prob))),latent_mse=mse(yp,y2),copy_mse=mse(y1,y2),
            shuffled_action_mse=mse(ysh,y2),latent_r2=1-mse(yp,y2)/mse(y2,y2.mean(0)))
    return (np.maximum(pred, 0), diag)


def score(d, pred):
    y = d['true']
    assert np.isfinite(pred).all()
    result = {'medape_pct': np.median(100 * np.abs(pred / y - 1))}
    for label, sets in [('hard', d['groups']), ('all', d['allsets'])]:
        loss = []
        hits = []
        for g in sets:
            picked = g[pred[g] == pred[g].max()]
            best = y[g].max()
            loss.append(100 * (1 - y[picked].mean() / best))
            hits.append(100 * np.mean(y[picked] == best))
        result.update({f'{label}_loss_pct': np.mean(loss), f'{label}_top1_pct': np.mean(hits)})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    OUT.mkdir(exist_ok=True)
    ds = load(root)
    rows = []
    folds = []
    print(ds[-1], flush=True)
    for fold in range(3):
        d = data(fold, ds)
        count=dict(designer=fold,train=len(d['tr']),test=len(d['te']),blocked_masks=d['masks'],
                   hard_sets=len(d['groups']),all_sets=len(d['allsets']))
        folds.append(count)
        for name, pr in [('existing_surrogate', d['old']), ('copy_parent', d['current'])]:
            rows.append(dict(**count, seed=-1, arm=name, **score(d, pr)))
        for seed in SEEDS:
            for arm in ARMS:
                f, diag = fit(d, arm, seed)
                r = dict(**count, seed=seed, arm=arm, **score(d, f), **diag)
                rows.append(r)
                print(fold, seed, arm, round(r['hard_loss_pct'], 4), round(r['hard_top1_pct'], 1), flush=True)
                pd.DataFrame(rows).to_csv(OUT / 'seed_metrics.csv', index=False)
    (OUT / 'data_checks.json').write_text(json.dumps(dict(**ds[-1], folds=folds), indent=2) + '\n')
    df = pd.DataFrame(rows)
    cols = list(score(d, d['old'])) + list(diag)
    a = df.groupby(['designer', 'arm'])[cols].mean()
    a.to_csv(OUT / 'designers.csv')
    z = a.groupby('arm').mean()
    z.to_csv(OUT / 'summary.csv')
    print(z.round(4).to_string())
if __name__ == '__main__':
    main()

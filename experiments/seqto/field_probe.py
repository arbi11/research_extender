"""Field-auxiliary supervision ablation. Run python field_probe.py DATA_ROOT
DATA_ROOT contains control_s0, control_s1, control_s2 with new_solves_control.jsonl.
Fixed design, no held-out tuning. Outputs aggregate metrics to field_probe/.
Dependencies: Python 3.10+, NumPy and pandas. No PyTorch or network required.
"""
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[k] = '1'
import argparse, json, base64, time
from pathlib import Path
import numpy as np
import pandas as pd

SEEDS=(41,42,43)
ARMS = ('force_only', 'sorted_field', 'spatial_field', 'shuffled_spatial', 'shuffled_sorted')
EPOCHS = 80
BATCH = 128
OUTPUT = Path('field_probe')


def load(root):
    records = []
    for designer in range(3):
        rows = [json.loads(l) for l in (root / f'control_s{designer}' / 'new_solves_control.jsonl').read_text().splitlines() if l.strip()]
        for r in rows:
            mask, at = r['key'].split('@')
            b = np.unpackbits(np.frombuffer(bytes.fromhex(mask), dtype='uint8'))
            assert len(b) == 632 and b[630:].sum() == 0 and (b[:630].sum() == r['iron'])
            a = float(at)
            assert a == r['ampere_turns'] and a > 0 and (r['force_N'] > 0) and (not r.get('mock'))
            f = np.frombuffer(base64.b64decode(r['flux16'], validate=True), dtype='<f2').astype('f4') * 2
            assert f.size == 630 and np.isfinite(f).all() and (0 <= f.min()) and (f.max() <= 2)
            records.append((designer, mask, a, r['force_N'], b[:630], f))
    d, h, a, y, M, fields = map(np.asarray, zip(*records))
    return (d, h, a, y, M.astype('f4'), fields)


def norm(x,tr):
    return ((x - x[tr].mean(axis=0)) / np.maximum(x[tr].std(axis=0), 1e-06)).astype('f4')


def study_pairs(x,at,y):
    left, right = ([], [])
    for v in np.unique(at):
        idx = np.where(at == v)[0]
        b = x[idx]
        c = b.sum(1)
        h = c[:, None] + c[None, :] - 2 * (b @ b.T)
        ii, jj = np.nonzero(np.triu((c[:, None] == c[None, :]) & (h > 0) & (h <= 18), 1))
        left.extend(idx[ii])
        right.extend(idx[jj])
    i, j = (np.asarray(left, dtype=int), np.asarray(right, dtype=int))
    m = np.maximum(y[i], y[j])
    ok = (m >= 0.05) & (np.abs(y[i] - y[j]) > 0.01 * m)
    return (i[ok], j[ok])


def fit(X,y,aux,test,seed):
    """Matched initialization, batch order, Adam schedule and loss scales across arms."""
    rng = np.random.default_rng(seed)
    def weight(a, b):
        return rng.normal(0, np.sqrt(2 / (a + b)), (a, b)).astype('f4')
    def bias(b):
        return np.zeros(b, dtype='f4')
    p = [weight(X.shape[1], 96), bias(96), weight(96, 48), bias(48), weight(48, 1), bias(1), weight(48, 42), bias(42)]
    W, b, V, c, u, d, w, e = p
    mom = [np.zeros_like(x) for x in p]
    sec = [np.zeros_like(x) for x in p]
    step = 0
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(X))
        lr = 0.002 * (0.05 + 0.95 * (1 + np.cos(np.pi * epoch / EPOCHS)) / 2)
        for k in range(0, len(X), BATCH):
            ids = perm[k:k + BATCH]
            xi = X[ids]
            z = np.maximum(xi @ W + b, 0)
            h = np.maximum(z @ V + c, 0)
            # Sum of single-force MSE and channel-averaged field MSE.
            dy=(h@u+d-y[ids])*(2./len(ids))
            da = (h @ w + e - aux[ids]) * (2.0 / (42 * len(ids))) if aux is not None else np.zeros((len(ids), 42), 'f4')
            dh = (dy @ u.T + da @ w.T) * (h > 0)
            dz = dh @ V.T * (z > 0)
            grad = [xi.T @ dz, dz.sum(0), z.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0), h.T @ da, da.sum(0)]
            step += 1
            alpha = lr * np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
            for j, g in enumerate(grad):
                mom[j] *= 0.9
                mom[j] += 0.1 * g
                sec[j] *= 0.999
                sec[j] += 0.001 * g * g
                p[j] -= alpha * mom[j] / (np.sqrt(sec[j]) + 1e-08)
    return (np.maximum(np.maximum(test @ W + b, 0) @ V + c, 0) @ u + d).ravel()


def main(root):
    OUTPUT.mkdir(exist_ok=True)
    start = time.monotonic()
    d, h, a, y, M, B = load(root)
    key = np.array([f'{m}@{at:g}' for m, at in zip(h, a)])
    # Each arm sees only mask and excitation. Same activation scale across folds.
    X=np.column_stack([M,(a-375)/250]).astype('f4')
    tf = np.log(y + 0.01) - 2 * np.log(a / 1000.0)
    # Both field encodings average 15 cells per output. Sorting removes locations.
    spatial=B.reshape(-1,6,3,7,5).mean(axis=(2,4)).reshape(-1,42)
    sortedB = np.sort(B, axis=1).reshape(-1, 42, 15).mean(axis=2)
    assert np.allclose(spatial.mean(1), sortedB.mean(1), atol=1e-06)
    counts=dict(rows=len(d),unique_mask_at=int(np.unique(key).size),unique_masks=int(np.unique(h).size),
                min_field_T=float(B.min()),max_field_T=float(B.max()),field_at_clip_fraction=float((B==2).mean()))
    (OUTPUT / 'data_checks.json').write_text(json.dumps(counts, indent=2))
    rows = []
    case_rows = []
    for hold in range(3):
        ti = np.flatnonzero(d == hold)
        te = np.sort(ti[np.unique(key[ti], return_index=True)[1]])
        keep = (d != hold) & ~np.isin(h, np.unique(h[te]))
        base = np.flatnonzero(keep)
        tr = np.sort(base[np.unique(key[base], return_index=True)[1]])
        assert not set(h[tr]) & set(h[te])
        T = norm(tf, tr)[:, None]
        # Per-column standardization uses only training samples.
        sp=norm(spatial[tr],np.arange(len(tr)))
        so = norm(sortedB[tr], np.arange(len(tr)))
        yy = y[te]
        aa = a[te]
        good = yy > 0.5
        i, j = study_pairs(M[te], aa, yy)
        elite = np.zeros(len(aa), bool)
        for at in (375, 500, 625):
            sel = aa == at
            elite |= sel & (yy >= 0.9 * yy[sel].max())
        for seed in SEEDS:
            order = np.arange(len(tr))
            rng = np.random.default_rng(800 + seed)
            for at in np.unique(a[tr]):
                at_rows = np.flatnonzero(a[tr] == at)
                order[at_rows] = rng.permutation(at_rows)
            assert np.array_equal(a[tr][order], a[tr])
            for arm, tgt in zip(ARMS, (None, so, sp, sp[order], so[order])):
                f = fit(X[tr], T[tr], tgt, X[te], seed)
                pred = np.maximum(np.exp(f * tf[tr].std() + tf[tr].mean() + 2 * np.log(aa / 1000.0)) - 0.01, 0)
                assert np.isfinite(pred).all()
                ape = 100 * np.abs(pred - yy) / yy
                prod = (pred[i] - pred[j]) * (yy[i] - yy[j])
                pair = 100 * np.mean((prod > 0) + 0.5 * (prod == 0)) if len(i) else np.nan
                row=dict(designer=hold,seed=seed,arm=arm,train=len(tr),test=len(te),train_excluded_geometry=int(((d!=hold)&~keep).sum()),
                         valid=int(good.sum()),elite=int(elite.sum()),pairs=len(i),
                         medape_pct=np.median(ape[good]),elite_medape_pct=np.median(ape[elite]),p90ape_pct=np.quantile(ape[good],.90),
                         equal_iron_acc_pct=pair)
                rows.append(row)
                for lev in np.unique(aa):
                    ok = good & (aa == lev)
                    case_rows.append(dict(designer=hold, at=lev, seed=seed, arm=arm, n=int(ok.sum()), medape_pct=np.median(ape[ok])))
                print(f"{time.monotonic() - start:6.1f}s s{hold} {seed} {arm:<17} medAPE {row['medape_pct']:5.2f} elite {row['elite_medape_pct']:5.2f} ranking {pair:5.2f}", flush=True)
                pd.DataFrame(rows).to_csv(OUTPUT / 'fold_seed.csv', index=False)
    df = pd.DataFrame(rows)
    dfc = pd.DataFrame(case_rows)
    dfc.to_csv(OUTPUT / 'excitation_seed.csv', index=False)
    measures = ['medape_pct', 'elite_medape_pct', 'p90ape_pct', 'equal_iron_acc_pct']
    sums = df.groupby(['designer', 'arm'])[measures].mean()
    sums.to_csv(OUTPUT / 'fold_means.csv')
    summary = df.groupby('arm')[measures].mean()
    summary.to_csv(OUTPUT / 'macro_means.csv')
    print(summary.to_string())

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    main(ap.parse_args().data)

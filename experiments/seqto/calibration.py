"""Cross-designer calibration experiment. Run python calibration.py PATH_TO_EXP2_WHAT_IF.
Reads only A's logged FEMM force and frozen predictions. Recomputes all scores.
Python 3.11+, numpy, scipy, scikit-learn and pandas. No network or GPU.
"""
import os
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS']:
    os.environ[var] = '1'

import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

METHODS=['frozen','AT_multiplier','residual','residual_spatial']
DESIGNERS = ['s0', 's1', 's2']


def load(root):
    rows = []
    files = {}
    for designer in DESIGNERS:
        path = root / designer / f'results_exp2_{designer}.json'
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        r = json.loads(path.read_text())
        assert r['finished'] and (not r['mock']) and (not r['errors']) and (r['job'] == designer)
        for a, case in r['contestants']['A'].items():
            at = int(float(a))
            peak = max((v['femm_N'] for v in case['charged_layouts']))
            for v in case['charged_layouts']:
                rows.append((designer, at, v['key'], v['iron'], v['femm_N'], v['pred_N'], v['femm_N'] >= 0.9 * peak))
    df = pd.DataFrame(rows, columns=['designer', 'at', 'mask', 'iron', 'force', 'frozen', 'elite'])
    assert not df.duplicated(['designer', 'at', 'mask']).any()
    assert df.force.min() > 0 and df.frozen.min() > 0
    assert set(df['at']) == {125, 250, 375, 500, 625}
    info=dict(total_rows=len(df),total_distinct_masks=df['mask'].nunique(),files=files,
              versions=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    # Purge any mask appearing under more than one designer, irrespective of excitation.
    df=df.loc[df.groupby('mask').designer.transform('nunique')==1].reset_index(drop=True)
    info.update(retained=len(df), excluded_rows=info['total_rows'] - len(df), masks=df['mask'].nunique())
    assert not df.duplicated(['at', 'mask']).any()
    return (df, info)


def predict(df):
    masks = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(v), dtype=np.uint8))[:630].reshape(18, 35) for v in df['mask']])
    assert np.array_equal(masks.sum((1, 2)), df.iron.to_numpy())
    blocks = masks.reshape(len(df), 6, 3, 7, 5).mean((2, 4)).reshape(len(df), 42)
    X = df[['at', 'frozen', 'iron']].to_numpy()
    # Adding normalized force lets the fixed model pool across excitations.
    X=np.column_stack([X,df.frozen/(df['at']/1000.)**2])
    y = np.log(df.force / df.frozen).to_numpy()
    fits = []
    for designer in DESIGNERS:
        train = (df.designer != designer).to_numpy()
        test = ~train
        assert not set(df.loc[train, 'mask']).intersection(df.loc[test, 'mask'])
        for at in sorted(df['at'].unique()):
            cond = (df['at'] == at).to_numpy()
            mult = np.median(np.exp(y[train & cond]))
            df.loc[test & cond, 'AT_multiplier'] = df.loc[test & cond, 'frozen'] * mult
            fits.append(dict(held_out=designer, at=at, train_AT=int((train & cond).sum()), test_AT=int((test & cond).sum()), multiplier=mult, train_total=int(train.sum())))
        for method, features in [('residual', X), ('residual_spatial', np.column_stack([X, blocks]))]:
            model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=8, max_features=1.0, random_state=20261220, n_jobs=1)
            model.fit(features[train], y[train])
            df.loc[test, method] = df.loc[test, 'frozen'] * np.exp(model.predict(features[test]))
    assert np.isfinite(df[METHODS].to_numpy()).all()
    return pd.DataFrame(fits)


def scores(df,method,case=False):
    e = 100.0 * (df[method] / df.force - 1)
    out=dict(method=method,n=len(df),median_abs_pct=np.median(abs(e)),mean_signed_pct=e.mean(),
             p90_abs_pct=np.percentile(abs(e),90))
    if case:
        rho = spearmanr(df[method], df.force).statistic
        # Only compute a diagnostic top choice within this exact observed candidate set.
        chosen=df.loc[df[method]==df[method].max(),'force'].mean()
        out.update(spearman=rho, regret_pct=100 * (1 - chosen / df.force.max()))
    return out


def run(root,out):
    out.mkdir(parents=True, exist_ok=True)
    df, info = load(root)
    fits = predict(df)
    fits.to_csv(out / 'folds.csv', index=False)
    case_table = []
    overall = []
    by_designer = []
    for segment,idx in {
        'elite_high':df.elite & (df['at']>=375),
        'other_high':(~df.elite)&(df['at']>=375)&(df.force>0.5),
        'elite_low':df.elite&(df['at']<375),
        'other_all':(~df.elite)&(df.force>0.5),
        'all_high':(df['at']>=375),
    }.items():
        selected = df.loc[idx]
        for m in METHODS:
            local = []
            for (designer, at), case in selected.groupby(['designer', 'at']):
                row = dict(segment=segment, designer=designer, at=at, **scores(case, m, True))
                case_table.append(row)
                local.append(row)
            for d, sub in selected.groupby('designer'):
                by_designer.append(dict(segment=segment, designer=d, **scores(sub, m)))
            overall.append(dict(segment=segment,**scores(selected,m),cases=len(local),
                mean_case_median_pct=np.mean([v['median_abs_pct'] for v in local]),
                mean_case_spearman=np.mean([v['spearman'] for v in local]),
                mean_case_regret_pct=np.mean([v['regret_pct'] for v in local])))
    # Exploratory follow-up. Select k geometries from the whole logged pool, not just the true elites.
    # Tie-breaking by mask keeps the action/recording order and true force out of the ranking.
    # The shortlist outcome assumes FEMM checks all k candidates after ranking; no new solves are made.
    top=[]
    for (designer, at), case in df.loc[df['at'] >= 375].groupby(['designer', 'at']):
        peak = case.force.max()
        for method in METHODS:
            chosen = case.sort_values([method, 'mask'], ascending=[False, True])
            for k in [1, 3, 5, 10, 20]:
                best = chosen.head(k).force.max()
                top.append(dict(designer=designer,at=at,method=method,k=k,pool_size=len(case),
                                best_N=best,available_N=peak,shortfall_pct=100*(1-best/peak)))
    top = pd.DataFrame(top)
    top.to_csv(out / 'shortlists.csv', index=False)
    print(top.groupby(['method', 'k']).shortfall_pct.mean().unstack('k').round(3))
    cases = pd.DataFrame(case_table)
    pooled = pd.DataFrame(overall)
    splits = pd.DataFrame(by_designer)
    # With 3 designers and 3 high AT levels, report actual matched results, not row-level p-values.
    print(info)
    print(pooled.round(3).to_string(index=False))
    print(splits[splits.segment == 'elite_high'].round(3).to_string(index=False))
    for endpoint in ['median_abs_pct', 'spearman', 'regret_pct']:
        print(cases[cases.segment == 'elite_high'].pivot(index=['designer', 'at'], columns='method', values=endpoint).round(3))
    cases.to_csv(out / 'cases.csv', index=False)
    splits.to_csv(out / 'designers.csv', index=False)
    pooled.to_csv(out / 'summary.csv', index=False)
    (out / 'provenance.json').write_text(json.dumps(info, indent=2) + '\n')

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, default=Path('calibration'))
    args = p.parse_args()
    run(args.root, args.out)

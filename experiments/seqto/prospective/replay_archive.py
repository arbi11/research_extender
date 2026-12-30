"""Exploratory bridge from the old all-layout shortlist to the new 200-call design."""
import argparse
import json
from pathlib import Path

from ranking import fit, prefix, rank
from report import ATS, DESIGNERS, RANKERS, compare, render


def replay(root):
    rows = []
    for designer in DESIGNERS:
        model = fit(root, designer)
        file = root / designer / f'results_exp2_{designer}.json'
        cases = json.loads(file.read_text())['contestants']['A']
        for at in ATS:
            charged = cases[str(float(at))]['charged_layouts']
            items = {r['key']: r for r in charged}
            ordinary, sub, full = prefix([(r['key'], r['iron']) for r in charged], 200)
            chosen = rank(model, at, full, [items[k]['pred_N'] for k in full])

            def best(keys):
                return max(items[k]['femm_N'] for k in keys)

            rows.append(dict(designer=designer, at=at, paid=len(ordinary), generation=len(sub),
                             full_pool=len(full), extra_full=len(set(full) - set(ordinary)),
                             ppo_N=best(ordinary), sub_N=best(sub), full_oracle_N=best(full),
                             **{arm + '_N': best(sub + chosen[arm]) for arm in RANKERS}))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    rows = replay(args.archive)
    for name in (*RANKERS, 'ceiling'):
        print(compare(rows, name, 'ppo'))
    if args.out:
        args.out.write_text(render(rows))

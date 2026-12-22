"""Build the trial tables from private scores or check them with Python alone."""
import argparse
import csv
import io
import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean, median

DESIGNERS = ('s0', 's1', 's2')
ATS = (375, 500, 625)
STREAMS = (20261220, 20261221, 20261222)
BUDGETS = (100, 150, 200)
RANKERS = ('arrival', 'frozen', 'residual', 'spatial')
EPS = 1e-5
HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline='') as f:
        return [{k: (v if k == 'designer' else int(v) if v.isdigit() else float(v) if v else None)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def render(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def validate(rows, checks):
    require(len(checks) == 9 and {(r['designer'], r['at']) for r in checks}
            == set(product(DESIGNERS, ATS)), 'Invalid control roster')
    for r in checks:
        require(abs(r['native_N'] - r['archived_N']) <= 0.001, 'Solver parity failure')
        require(abs(r['native_N'] - r['archived_N'] - r['difference_N']) < 1e-10,
                'Incorrect force difference')
    roster = {(r['designer'], r['at'], r['stream'], r['budget']) for r in rows}
    require(len(rows) == 81 and roster == set(product(DESIGNERS, ATS, STREAMS, BUDGETS)),
            'Missing or duplicated trial')
    for r in rows:
        for name, value in r.items():
            if name != 'designer' and value is not None:
                require(math.isfinite(value), 'Nonfinite result')
        require(0 < r['paid'] <= r['budget'], 'Cost outside cap')
        require(r['generation'] + min(5, r['full_pool']) == r['paid'], 'Unbalanced charges')
        require(0 <= r['archive_overlap'] <= r['full_pool'] and
                0 <= r['train_overlap'] <= r['full_pool'], 'Invalid mask overlap')
        ceiling = max(r['sub_N'], r['full_oracle_N'] or -math.inf)
        require(0 < r['ppo_N'] <= ceiling + EPS, 'PPO is outside the candidate pool')
        for arm in RANKERS:
            full = r[arm + '_full_N']
            require((full is None) == (r['full_pool'] == 0), 'Missing shortlist outcome')
            if full is not None:
                require(full <= r['full_oracle_N'] + EPS, 'Shortlist exceeds oracle')
            require(abs(r[arm + '_N'] - max(r['sub_N'], full or -math.inf)) < EPS,
                    'Shortlist scoring error')
    for designer, at, stream in product(DESIGNERS, ATS, STREAMS):
        subset = sorted((r for r in rows if (r['designer'], r['at'], r['stream'])
                         == (designer, at, stream)), key=lambda r: r['budget'])
        for small, large in zip(subset, subset[1:]):
            for key in ('paid', 'generation', 'full_pool', 'sub_N', 'ppo_N', 'arrival_N'):
                require(small[key] <= large[key] + EPS, 'Nonmonotone prefix ' + key)


def score(r, arm):
    if arm == 'ceiling':
        return max(r['sub_N'], r['full_oracle_N'] or -math.inf)
    return r[arm + '_N']


def compare(rows, arm, baseline):
    pairs = [(score(r, arm), score(r, baseline)) for r in rows]
    delta = [100 * (x / y - 1) for x, y in pairs]
    return dict(arm=arm, baseline=baseline, n=len(rows),
                wins=sum(x - y > EPS for x, y in pairs),
                ties=sum(abs(x - y) <= EPS for x, y in pairs),
                losses=sum(y - x > EPS for x, y in pairs),
                mean_pct=round(fmean(delta), 8), median_pct=round(median(delta), 8),
                worst_pct=round(min(delta), 8), best_pct=round(max(delta), 8))


def summarize(rows):
    summary, designers, cases, coverage = [], [], [], []
    for budget in BUDGETS:
        block = [r for r in rows if r['budget'] == budget]
        comparisons = [(a, 'ppo') for a in (*RANKERS, 'ceiling')]
        comparisons += [('spatial', a) for a in ('frozen', 'residual', 'arrival')]
        for arm, base in comparisons:
            summary.append(dict(budget=budget, **compare(block, arm, base)))
        for designer in DESIGNERS:
            group = [r for r in block if r['designer'] == designer]
            for base in ('ppo', 'frozen'):
                designers.append(dict(budget=budget, designer=designer,
                                      **compare(group, 'spatial', base)))
            for at in ATS:
                case = [r for r in group if r['at'] == at]
                values = {a + '_N': round(fmean(score(r, a) for r in case), 7)
                          for a in ('ppo', *RANKERS, 'ceiling')}
                cases.append(dict(budget=budget, designer=designer, at=at, **values,
                                  vs_ppo_pct=compare(case, 'spatial', 'ppo')['mean_pct'],
                                  vs_frozen_pct=compare(case, 'spatial', 'frozen')['mean_pct']))
        for arm in RANKERS:
            full = [r for r in block if r['full_pool']]
            coverage.append(dict(
                budget=budget, arm=arm, with_full=len(full),
                full_within_1pct=sum(r[arm + '_full_N'] >= .99 * r['full_oracle_N'] for r in full),
                paid_within_1pct=sum(score(r, arm) >= .99 * score(r, 'ceiling') for r in block),
                pool_occurrences=sum(r['full_pool'] for r in block),
                prior_case_occurrences=sum(r['archive_overlap'] for r in block),
                training_occurrences=sum(r['train_overlap'] for r in block),
                short_budget=sum(r['paid'] < budget for r in block)))
    return {'summary': summary, 'designers': designers, 'cases': cases, 'coverage': coverage}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, help='Private directory containing scores and validation')
    p.add_argument('--out', type=Path, default=HERE / 'results')
    args = p.parse_args()
    if args.work:
        rows = json.loads((args.work / 'scores.json').read_text())
        checks = json.loads((args.work / 'validation.json').read_text())
    else:
        rows = read(args.out / 'runs.csv')
        checks = read(args.out / 'validation.csv')
    validate(rows, checks)
    tables = summarize(rows)
    if args.work:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, data in dict(runs=rows, validation=checks, **tables).items():
            (args.out / (name + '.csv')).write_text(render(data))
    else:
        for name, data in tables.items():
            require((args.out / (name + '.csv')).read_text() == render(data), name + ' differs')
    primary = [r for r in tables['designers'] if r['budget'] == 200]
    passed = all(r['mean_pct'] > 0 for r in primary)
    print('Checked 9 native controls and 81 budget comparisons on 27 paired streams.')
    print('Geometry correction passes the screen:', passed)


if __name__ == '__main__':
    main()

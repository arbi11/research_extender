"""Generate or independently recalculate the public paired force results."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import fmean, median

from trial import NEW_SEED, K, PAID, cases, load, tag

ROOT = Path(__file__).resolve().parent
ARMS = ('ppo', 'direct', 'local', 'random')
GROUPS = ('held_out', 'fresh', 'development')
TOL = 0.00001


def cohort(i, stream):
    return 'fresh' if stream == NEW_SEED else 'held_out' if i == 2 else 'development'


def required(condition, message):
    if not condition:
        raise ValueError(message)


def score_files(work):
    """Check each charge, ledger and prediction against the locked choices."""
    import hashlib
    locks = load(work / 'locks.json')
    rows, predictions = [], []
    for i, at, stream in cases():
        name = tag(i, at, stream)
        path = work / 'plans' / (name + '.json')
        required(hashlib.sha256(path.read_bytes()).hexdigest() == locks[name], 'Selection changed')
        plan = load(path)
        paid = load(work / 'first' / (name + '.json'))['paid']
        result = load(work / 'verify' / (name + '.json'))
        truth = result['forces']
        choices = result['selected']
        pool = plan['candidates']
        required(len(paid) == PAID and set(choices) == set(ARMS), 'Budget mismatch')
        required(set(truth) == set().union(*choices.values()), 'Missing/extra labels')
        common = dict(group=cohort(i, stream), designer=f's{i}', at=at, stream=stream)
        row = dict(**common, budget=PAID + K, prefix_N=max(v['N'] for v in paid.values()),
                   pool=len(pool), second_wave=sum(r['wave'] == 2 for r in pool.values()),
                   inferences=plan['predictions'], search_elapsed_s=round(plan['seconds'], 4),
                   overlap_ppo=len(set(choices['ppo']) & pool.keys()),
                   direct_local_overlap=len(set(choices['direct']) & set(choices['local'])),
                   verified_union=len(truth), new_verification=sum(result['native'].values()))
        for arm in ARMS:
            selected = choices[arm]
            required(len(set(selected)) == len(selected) == K and not set(paid).intersection(selected),
                     'Repeated or unpaid post-prefix request')
            best = max(truth[k] for k in selected)
            row[arm + '_last5_N'] = best
            row[arm + '_N'] = max(row['prefix_N'], best)
            if arm == 'ppo':
                continue
            required(plan['picks'][arm] == selected, 'Incorrect models or picks')
            for idx, key in enumerate(selected, 1):
                candidate = pool[key]
                parent = paid[candidate['parent']]
                predictions.append(dict(**common, arm=arm, pick=idx, wave=candidate['wave'],
                                        parent_iron=parent['iron'], moves_added=len(candidate['suffix']),
                                        predicted_N=candidate['score'], corrected_N=candidate['local'],
                                        measured_N=truth[key], also_ppo_last5=int(key in choices['ppo'])))
        rows.append(row)
    return rows, predictions


def compare(rows, left, right):
    pairs = [(r[left + '_N'], r[right + '_N']) for r in rows]
    delta = [100 * (x / y - 1) for x, y in pairs]
    return dict(strategy=left, reference=right, n=len(pairs),
                wins=sum(x - y > TOL for x, y in pairs), ties=sum(abs(x - y) <= TOL for x, y in pairs),
                losses=sum(y - x > TOL for x, y in pairs),
                mean_pct=round(fmean(delta), 8), median_pct=round(median(delta), 8),
                min_pct=round(min(delta), 8), max_pct=round(max(delta), 8))


def tables(rows, predictions):
    expected = {(cohort(i, s), f's{i}', a, s) for i, a, s in cases()}

    def key(r):
        return (r['group'], r['designer'], r['at'], r['stream'])

    required(len(rows) == len(expected) and {key(r) for r in rows} == expected, 'Missing stream')
    if predictions is not None:
        required(len(predictions) == len(rows) * 3 * K, 'Missing physical checks')
    for r in rows:
        required(r['budget'] == PAID + K and K <= r['pool'] <= r['inferences'], 'Bad costs')
        required(0 <= r['new_verification'] <= r['verified_union'] <= K * 4, 'Bad union count')
        for arm in ARMS:
            force = r[arm + '_last5_N']
            required(math.isfinite(force) and force > 0 and r['prefix_N'] > 0 and
                     max(force, r['prefix_N']) == r[arm + '_N'], 'Incumbent mismatch')
            if arm == 'ppo' or predictions is None:
                continue
            picks = [p for p in predictions if key(p) == key(r) and p['arm'] == arm]
            required(sorted(p['pick'] for p in picks) == list(range(1, K + 1)), 'Wrong choice count')
            required(max(p['measured_N'] for p in picks) == force, 'Incorrect verified best')
            if arm in ('direct', 'local'):
                column = 'predicted_N' if arm == 'direct' else 'corrected_N'
                estimates = [p[column] for p in sorted(picks, key=lambda p: p['pick'])]
                required(estimates == sorted(estimates, reverse=True), 'Invalid rank order')
    summary, excitations = [], []
    for group in GROUPS:
        block = [r for r in rows if r['group'] == group]
        for left, right in ([('direct', 'ppo'), ('local', 'ppo'), ('random', 'ppo'),
                             ('direct', 'random'), ('direct', 'local')] +
                            [(arm, 'prefix') for arm in ARMS]):
            summary.append(dict(group=group, **compare(block, left, right)))
        for at in sorted({row['at'] for row in block}):
            subset = [r for r in block if r['at'] == at]
            excitations.append(dict(group=group, at=at,
                                    **{arm + '_N': round(fmean(r[arm + '_N'] for r in subset), 8)
                                       for arm in ('prefix', *ARMS)},
                                    **compare(subset, 'direct', 'ppo')))
    return {'summary': summary, 'excitation': excitations}


def render(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def read(path):
    with path.open() as f:
        return [{k: (v if k in ('group', 'designer', 'arm') else int(v) if v.isdigit() else float(v))
                 for k, v in row.items()} for row in csv.DictReader(f)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if args.work:
        rows, predictions = score_files(args.work)
    else:
        rows = read(args.out / 'runs.csv')
        predictions = read(args.out / 'picks.csv') if (args.out / 'picks.csv').exists() else None
    output = tables(rows, predictions)
    if args.work:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.work / 'picks.csv').write_text(render(predictions))
        diagnostics = []
        for group in GROUPS:
            for arm in ('direct', 'local', 'random'):
                choices = [r for r in predictions if r['group'] == group and r['arm'] == arm]
                errors = [100 * (r['predicted_N'] / r['measured_N'] - 1) for r in choices]
                diagnostics.append(dict(group=group, strategy=arm, selections=len(choices),
                                        wave2=sum(c['wave'] == 2 for c in choices),
                                        mean_signed_pct=round(fmean(errors), 6),
                                        median_abs_pct=round(median(map(abs, errors)), 6),
                                        median_suffix_moves=median(c['moves_added'] for c in choices),
                                        median_parent_iron=median(c['parent_iron'] for c in choices)))
        for name, data in dict(runs=rows, prediction_errors=diagnostics, **output).items():
            (args.out / (name + '.csv')).write_text(render(data))
    else:
        for name, data in output.items():
            required((args.out / (name + '.csv')).read_text() == render(data), name + ' mismatch')
    scores = {(r['group'], r['reference']): r for r in output['summary'] if r['strategy'] == 'direct'}
    main_score = scores['held_out', 'ppo']
    passed = (main_score['mean_pct'] > 0 and main_score['wins'] >= 5
              and scores['held_out', 'random']['mean_pct'] > 0 and scores['fresh', 'ppo']['mean_pct'] > 0)
    print('Checked 30 paired runs. Screen passed:', passed)
    if predictions is not None:
        print('Checked 450 shortlist entries against measured forces.')


if __name__ == '__main__':
    main()

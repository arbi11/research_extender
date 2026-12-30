"""Verify the published trial. Optionally replay its private solver ledgers offline."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # Allow python -I -S from any working directory.
from report import K, TOL, read, render, required, tables

ARCHIVE_SHA256 = 'b41e56a385c2f91d6482ff8df508e8082ea9efd310225373a51dd5e99ca6b1fd'
PUBLIC_SHA256 = 'e4e0a3f99bfced4d0d1ae2db2c217981d94060baa65bc9648b09022b855e909e'
PUBLIC = ('accounting', 'confirmation', 'diversity', 'excitation', 'prediction_errors',
          'runs', 'summary')


def check_public(results):
    # Normalize CRLF on Windows. The fingerprint covers even measurements such as
    # search times and individual model errors that aggregates cannot reconstruct.
    text = {n: (results / (n + '.csv')).read_text(encoding='utf-8') for n in PUBLIC}
    runs = read(results / 'runs.csv')
    for name, data in tables(runs, None).items():
        required(render(data) == text[name], name + ' differs from paired scores')

    costs = read(results / 'accounting.csv')
    for r, c in zip(runs, costs, strict=True):
        required(all(c[k] == r[k] for k in ('designer', 'at', 'stream')) and
                 c['true_budget_per_arm'] == r['budget'] == 200 and
                 c['distinct_proposals'] + K == r['verified_union'] and
                 c['new_ppo_tail'] + c['new_completions'] == r['new_verification'] and
                 r['overlap_ppo'] == 0, 'Budget or request mismatch')
    counts = [sum(c[k] for c in costs) for k in
              ('new_rollout', 'new_prefix', 'new_ppo_tail', 'new_completions')]
    required(counts == [155, 27, 0, 292], 'Native solve totals changed')
    required(sum(r['pool'] for r in runs) == 10024, 'Candidate count changed')

    s2 = [r for r in runs if r['designer'] == 's2']
    confirmations = read(results / 'confirmation.csv')
    expected = {(r['at'], r[k]) for r in s2 for k in ('ppo_N', 'direct_N')}
    observed = {(c['at'], c['trial_N']) for c in confirmations}
    required(expected == observed and len(observed) == len(confirmations) == 14 and
             all(c['independent_N'] == c['trial_N'] and c['abs_difference_N'] == 0
                 for c in confirmations), 'Confirmation mismatch')

    distinct = Counter()
    for r, d in zip(s2, csv.DictReader(text['diversity'].splitlines()), strict=True):
        repeats = int(d['earlier_direct_repeats'])
        required(0 <= repeats <= min(K, distinct[r['at']]), 'Invalid repeat count')
        distinct[r['at']] += K - repeats
        required(all(d[k] == str(r[k]) for k in ('group', 'at', 'stream', 'pool')) and
                 int(d['distinct_direct_so_far']) == distinct[r['at']] and
                 int(d['direct_win']) == (r['direct_N'] - r['ppo_N'] > TOL),
                 'Diversity or win count mismatch')
        if r['at'] == 625:
            required((d['shared_iron'], d['min_cells_changed'], d['max_cells_changed'])
                     == ('178', '2', '4'), '625 AT shortlist geometry changed')
    required(distinct == {375: 18, 500: 16, 625: 5}, 'Unique shortlist counts changed')
    sizes = Counter(r['group'] for r in runs)
    expected = {(g, a): K * n for g, n in sizes.items() for a in ('direct', 'local', 'random')}
    observed = {(d['group'], d['strategy']): int(d['selections'])
                for d in csv.DictReader(text['prediction_errors'].splitlines())}
    required(expected == observed, 'Shortlist sizes changed')

    digest = sha256()
    for name, content in text.items():
        digest.update((name + '.csv\0' + content + '\0').encode())
    required(digest.hexdigest() == PUBLIC_SHA256, 'Published CSV fingerprint changed')


def check_archive(path, results):
    required(path.stat().st_size == 12024125, 'Unexpected archive size')
    data = path.read_bytes()
    required(sha256(data).hexdigest() == ARCHIVE_SHA256, 'Unexpected archive SHA-256')
    from account import audit
    from diversity import summarize
    with TemporaryDirectory() as tmp:
        # Only open the exact verified bytes, never a second read of the input.
        work = Path(tmp) / 'completions'
        with ZipFile(BytesIO(data)) as archive:
            for name in archive.namelist():
                required((Path(tmp) / name).resolve().is_relative_to(work.resolve()),
                         'Unexpected archive path')
            archive.extractall(tmp)
        original = (work / 'picks.csv').read_text()
        out = Path(tmp) / 'regenerated'
        subprocess.run([sys.executable, '-E', '-B', '-S', ROOT / 'report.py',
                        '--work', work, '--out', out], check=True)
        required(original == (work / 'picks.csv').read_text(), 'Pick ledger mismatch')
        (out / 'accounting.csv').write_text(render(audit(work, work / 'trial')))
        (out / 'diversity.csv').write_text(render(summarize(work)))
        for name in PUBLIC:
            # Confirmations are observations from independent solver reruns.
            source = work if name == 'confirmation' else out
            filename = name + '.csv'
            required((source / filename).read_text() == (results / filename).read_text(),
                     filename + ' archive mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Original SeqTO_New_Completions.zip')
    args = parser.parse_args()
    folder = ROOT / 'results'
    try:
        check_public(folder)
        print('Verified 30 pairs, 120 budgets, 474 solver calls and 14 confirmations.',
              flush=True)
        if args.archive:
            check_archive(args.archive, folder)
            print('Private replay matched six regenerated tables, picks and saved confirmations.')
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Verification failed. {error}\n')
    print('Observed four primary wins. The predeclared requirement was five.')

"""Enumerate all 625 AT one-cell relocations and freeze two private shortlists.

Only the archived reference field and frozen three-model ensemble enter the score.
No FEMM calls. The donor field is a clipped cell-center magnitude stored at half
precision, not an estimate of marginal force.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'refine625'))
from certify import relax
from neighbor import bits, grid, witness
from select_local import predict
from study import check, digest, read, replay, write, EXTRA

PRIOR = {
    'extra.txt': EXTRA,
    'labels0.csv': '032f4b320345e872f82d2bca1772b4d4868b1b4d9c904f69f59410e68bea66b1',
    'labels1.csv': '2c57b293d3a4ebbbbc247dd6c1ce9767d29069b365261a36be9314b463a95c93',
    'labels2.csv': '4eb612780bfd76cfb1e1f458c06b538fa920f7db3f2b1435f0b9c11b8191c083',
    'labels3.csv': '43205fee1041ef1dae5a42cf2780138c6f4786009b5969f9947b1db0c433421c',
    'native3/1/cache.jsonl': 'de44c6c5672ae99f6ae05f51e2347258ef7092d120975ce7e612b3671c303c8d',
}


def prepare(a):
    manifest = json.loads((ROOT / 'completions/kit_files.json').read_text())
    for name, sha in manifest.items():
        if name.startswith(('book/', 'assets/')) or name == 'historic.txt':
            check(digest(a.inputs / name) == sha, 'Changed kit input ' + name)
    for name, sha in PRIOR.items():
        check(digest(a.prior / name) == sha, 'Changed reference input ' + name)
    c5 = a.inputs / 'book/C5'
    a.assets = a.inputs / 'assets'
    sys.path[:0] = [str(x) for x in (c5 / 'thesis_redo', c5, a.inputs / 'book/vendor/pyfemm-qt', a.assets)]
    from ccore_femm import flux_from_b64

    paid = {r['key'] for i in range(3) for r in read(a.prior / f'labels{i}.csv')}
    hist = set((a.inputs / 'historic.txt').read_text().splitlines())
    hist.update((a.prior / 'extra.txt').read_text().splitlines())
    check(len(paid) == 200 and len(hist) == 243412, 'Exclusion sizes')
    reference = read(a.prior / 'labels3.csv')[1]
    rec = json.loads((a.prior / 'native3/1/cache.jsonl').read_text())
    check(reference['key'] in paid and rec['key'] == reference['key'] + '@625'
          and rec['force_N'] == float(reference['N']) == 73.79336957338529, 'Anchor')
    return int(reference['key'], 16), 2 * flux_from_b64(rec['flux16']), paid, hist


def coord(bit):
    return divmod(632 - bit.bit_length(), 35)


def enumerate_swaps(base, flux, paid, hist):
    start, _, brushes, _ = grid()
    domain = sum(brushes)
    check(base.bit_count() == 180 and not (base & ~domain) and start & base == start, 'Base layout')
    # The only single-cell action lands inside the preceding hard brush.
    # Every occupied cell therefore needs a full clipped brush inside the target.
    totals = Counter()
    rows = []
    for donor in bits(base):
        i, j = coord(donor)
        interior = all(z & base for z in (donor << 35, donor >> 35, donor << 1, donor >> 1))
        kind = 'interior' if interior else 'boundary'
        for addition in bits(domain & ~base):
            if donor & start:
                totals['initial'] += 1
                continue
            target = (base ^ donor) | addition
            upper = 0
            for brush in brushes.values():
                if not brush & ~target:
                    upper |= brush
            if upper != target:
                totals['coverage'] += 1
                continue
            if relax(target) != target:
                totals['unreachable'] += 1
                continue
            key = format(target, '0158x')
            actions = witness(key)
            check(actions is not None, 'Unresolved construction path')
            replay(dict(key=key, actions=actions))
            totals['legal'] += 1
            rr, cc = coord(addition)
            exclusion = 'paid' if key in paid else 'historical' if key in hist else ''
            rows.append(dict(key=key, actions=actions, kind=kind, remove_r=i, remove_c=j,
                             add_r=rr, add_c=cc, flux_T=float(flux[i, j]), exclusion=exclusion))
    check(sum(totals.values()) == 19440 and totals == dict(initial=972, coverage=17943,
          unreachable=3, legal=522), 'Enumeration totals')
    check(len({r['key'] for r in rows}) == 522, 'Duplicate relocation')
    counts = Counter((r['kind'], r['exclusion']) for r in rows)
    check(counts == {('interior', ''): 249, ('boundary', ''): 184,
                     ('boundary', 'paid'): 84, ('boundary', 'historical'): 5}, 'Exclusion split')
    print('All swaps', dict(totals), 'by class', dict(counts), flush=True)
    return sorted(rows, key=lambda r: r['key'])


def midranks(values, reverse=False):
    """Twice the zero-based average rank, ordered from least to most preferred."""
    counts = Counter(values)
    out, prior = {}, 0
    for x in sorted(counts, reverse=reverse):
        out[x] = 2 * prior + counts[x] - 1
        prior += counts[x]
    return out


def rank_group(rows, predictions):
    force = midranks(predictions[r['key']] for r in rows)
    field = midranks((r['flux_T'] for r in rows), reverse=True)
    ranked = []
    for r in rows:
        b, f = r['flux_T'], predictions[r['key']]
        check(math.isfinite(f) and 0 <= b <= 2, 'Nonfinite score or invalid donor field')
        # Form the exact weighted numerator before division so ties stay ties.
        score = (4 * force[f] + field[b]) / (10 * (len(rows) - 1))
        ranked.append(dict(key=r['key'], actions=r['actions'], kind=r['kind'],
                           rank=0, pred_N=f, flux_T=b, score=score,
                           remove_r=r['remove_r'], remove_c=r['remove_c'],
                           add_r=r['add_r'], add_c=r['add_c']))
    ranked.sort(key=lambda r: (-r['score'], -r['pred_N'], r['key']))
    for i, row in enumerate(ranked, 1):
        row['rank'] = i
    return ranked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'prior', 'work'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    files = ['legal.csv', 'pool.csv', 'picks.csv']
    check(not any((a.work / f).exists() for f in files), 'Plan files already exist')
    legal = enumerate_swaps(*prepare(a))
    pool = [r for r in legal if not r['exclusion']]
    predictions = predict(a, [r['key'] for r in pool])
    ranked, picks = [], []
    for kind in ('interior', 'boundary'):
        group = rank_group([r for r in pool if r['kind'] == kind], predictions)
        ranked.extend(group)
        picks.extend(group[:94])
    check(len(ranked) == 433 and len({r['key'] for r in picks}) == len(picks) == 188, 'Budget')
    for name, rows in zip(files, (legal, ranked, picks)):
        path = a.work / name
        write(path, rows)
        print(name, len(rows), digest(path))


if __name__ == '__main__':
    main()

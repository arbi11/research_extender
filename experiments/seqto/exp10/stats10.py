"""Fixed 1 T screen for a complete 100-pair ledger, using only the standard library.

The rule keeps the original layout if the pre-move donor field is >= 1 T.
All means refer to the measured sample. If the sample was enriched for some
geometries these are not estimates for an unselected population.

The one-sided conditional test assumes win labels are exchangeable within
each family under the null, given family size, number below 1 T and total
wins. Ties count as non-wins. Geometry can confound the association even
within a family. The test does not establish causality or a sharp threshold.
"""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from math import comb, isfinite
from statistics import mean, median
from typing import NamedTuple


CUTOFF_T = 1.0
TOL = 1e-5


class Pair(NamedTuple):
    family: str
    low: bool
    before: float
    after: float
    delta: float


def _outcome(value):
    return 'win' if value > TOL else 'loss' if value < -TOL else 'tie'


def _read(rows):
    pairs, ids, calls = [], [], []
    for row in rows:
        i = int(row['pair'])
        ids.append(i)
        calls.extend((int(row['before_call']), int(row['after_call'])))
        family = str(row['group']).strip()
        b, a, d, field = (float(row[k]) for k in ('before_N', 'after_N', 'delta_N', 'donor_T'))
        if not family or not all(isfinite(x) and x > 0 for x in (b, a)) or not 0 <= field <= 2:
            raise ValueError(f'Invalid family, force or donor field at pair {i}')
        if d != a - b or row['outcome'] != _outcome(d):
            raise ValueError(f'Inconsistent change at pair {i}')
        pairs.append(Pair(family, field < CUTOFF_T, b, a, d))
    if sorted(ids) != list(range(1, 101)) or sorted(calls) != list(range(1, 201)):
        raise ValueError('Expected 100 distinct pairs and 200 distinct calls numbered from 1')
    return pairs


def _summary(pairs):
    ds = [p.delta for p in pairs]
    counts = Counter(map(_outcome, ds))
    n = len(ds)
    return dict(n=n, wins=counts['win'], ties=counts['tie'], losses=counts['loss'],
                win_rate=counts['win'] / n if n else None,
                mean_N=mean(ds) if n else None, median_N=median(ds) if n else None,
                min_N=min(ds, default=None), max_N=max(ds, default=None),
                mean_before_N=mean(p.before for p in pairs) if n else None,
                mean_after_N=mean(p.after for p in pairs) if n else None)


def _split(pairs):
    return dict(overall=_summary(pairs), low=_summary([p for p in pairs if p.low]),
                high=_summary([p for p in pairs if not p.low]))


def _policy(pairs):
    """Paired differences averaged over every starting design, including abstentions."""
    moves = sum(p.low for p in pairs)
    return dict(moves=moves, skipped=len(pairs) - moves,
                stay_N=mean(p.before for p in pairs), always_N=mean(p.after for p in pairs),
                rule_N=mean(p.after if p.low else p.before for p in pairs),
                rule_vs_stay_N=mean(p.delta if p.low else 0.0 for p in pairs),
                rule_vs_always_N=mean(0.0 if p.low else -p.delta for p in pairs),
                always_vs_stay_N=mean(p.delta for p in pairs))


def _contrast(families):
    """Exact upper tail by integer convolution over mixed families.

    Let l,h count low and high observations, w total wins and x low wins.
    The opportunity-weighted win-rate difference has numerator
      sum [(l*h/(l+h)) * (x/l - (w-x)/h)] = sum [x - l*w/(l+h)].
    Conditioning on l, h, w fixes every term except sum(x). The number of
    assignments giving k low wins in one family is C(l,k) C(h,w-k).
    """
    counts = {0: 1}
    mixed = []
    observed = 0
    expected = weight = Fraction(0)
    for family, summary in families.items():
        low, high = summary['low'], summary['high']
        l, h = low['n'], high['n']
        if not l or not h:
            continue
        mixed.append(family)
        w = low['wins'] + high['wins']
        observed += low['wins']
        expected += Fraction(l * w, l + h)
        weight += Fraction(l * h, l + h)
        next_counts = Counter()
        for k in range(max(0, w - h), min(l, w) + 1):
            ways = comb(l, k) * comb(h, w - k)
            for total, count in counts.items():
                next_counts[total + k] += ways * count
        counts = next_counts
    tail = sum(c for k, c in counts.items() if k >= observed)
    size = sum(counts.values())
    return dict(mixed_families=mixed, weight=float(weight),
                difference=float((observed - expected) / weight) if mixed else None,
                p_one_sided=tail / size if mixed else None,
                numerator=tail if mixed else None, denominator=size if mixed else None)


def analyze(rows):
    """Return JSON-ready estimates using the measured, pre-move donor_T column."""
    pairs = _read(rows)
    families = {g: _split([p for p in pairs if p.family == g])
                for g in sorted({p.family for p in pairs})}
    return dict(cutoff_T=CUTOFF_T, tolerance_N=TOL, **_split(pairs), families=families,
                policy=_policy(pairs), within_family=_contrast(families))


def _self_test():
    from itertools import combinations, product
    import unittest

    class Tests(unittest.TestCase):
        def test_cutoffs_and_abstention(self):
            self.assertEqual([_outcome(x) for x in (-2*TOL, -TOL, 0, TOL, 2*TOL)],
                             ['loss', 'tie', 'tie', 'tie', 'win'])
            rows = [dict(pair=i, group='A', before_call=2*i, after_call=2*i-1,
                         before_N=20, after_N=21 if i <= 40 else 18,
                         delta_N=1 if i <= 40 else -2, outcome='win' if i <= 40 else 'loss',
                         donor_T=0.999 if i <= 40 else 1.0) for i in range(1, 101)]
            result = analyze(rows)
            self.assertEqual(result['low']['wins'], 40)
            self.assertEqual(result['high']['losses'], 60)
            self.assertEqual(result['policy']['rule_vs_stay_N'], 0.4)
            self.assertEqual(result['policy']['rule_vs_always_N'], 1.2)
            self.assertEqual(result['within_family']['difference'], 1.0)
            self.assertEqual(result['within_family']['denominator'], comb(100, 40))
            self.assertEqual(result['within_family']['numerator'], 1)
            json.dumps(result, allow_nan=False)
            with self.assertRaises(ValueError):
                analyze(rows[1:] + [rows[-1]])
            with self.assertRaises(ValueError):
                analyze([dict(rows[0], donor_T='nan')] + rows[1:])
            with self.assertRaises(ValueError):
                analyze([dict(rows[0], after_N='22')] + rows[1:])

        def test_conditional_tail(self):
            def group(l, h, x, y):
                return dict(low=dict(n=l, wins=x), high=dict(n=h, wins=y))
            # Compare the convolution to every assignment of wins in two families.
            draws = list(product(combinations(range(5), 2), combinations(range(4), 2)))
            for x, y in product(range(3), range(1, 3)):
                r = _contrast(dict(A=group(2, 3, x, 2-x), B=group(3, 1, y, 2-y),
                                   C=group(0, 5, 0, 2)))
                expected = sum(sum(i < 2 for i in a) + sum(j < 3 for j in b) >= x+y
                               for a, b in draws)
                self.assertEqual(r['mixed_families'], ['A', 'B'])
                self.assertEqual((r['numerator'], r['denominator']), (expected, len(draws)))
                diff = (1.2*(x/2 - (2-x)/3) + 0.75*(y/3 - (2-y))) / 1.95
                self.assertAlmostEqual(r['difference'], diff)

        def test_no_overlap(self):
            pairs = [Pair('D', False, 2.0, 2.0, 0.0)]
            parts = _split(pairs)
            self.assertIsNone(parts['low']['mean_N'])
            self.assertIsNone(_contrast(dict(D=parts))['p_one_sided'])
            self.assertEqual(parts['high']['ties'], 1)
            self.assertEqual(parts['high']['win_rate'], 0)
            self.assertEqual(_policy(pairs)['moves'], 0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('csv', nargs='?')
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        with open(args.csv, encoding='utf-8', newline='') as stream:
            print(json.dumps(analyze(csv.DictReader(stream)), indent=2, allow_nan=False))

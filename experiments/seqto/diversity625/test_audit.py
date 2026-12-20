"""Small geometry and budget fixtures, no models or solver."""
import unittest

from audit import cells, check_labels, check_plan
from choose import diverse
from settings import ARMS, N, NEW


def mask(start, count=180):
    return format(((1 << count) - 1) << (632 - count - start), '0158x')


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.paid = {mask(i, 1): {'iron': 1, 'N': 7.0} for i in range(N)}
        starts = (0, 1, 5, 6, 7, 14, 18)
        pool = {mask(i): {'score': 20 - i, 'parent': mask(0, 1)} for i in starts}
        self.picks = {'direct': list(pool)[:5], 'random': list(pool)[2:],
                      'diverse': [mask(i) for i in (0, 6, 14, 18, 1)]}
        self.plan = dict(candidates=pool, picks=self.picks, thresholds=[12, 12, 8, 2])

    def test_all_previous_distances_and_relaxations(self):
        self.assertEqual(diverse(self.plan['candidates']),
                         (self.picks['diverse'], self.plan['thresholds']))
        check_plan(self.paid, self.plan)
        # Offset 7 is far enough from 0 but too close to the second pick, 6.
        self.picks['diverse'][2] = mask(7)
        with self.assertRaisesRegex(ValueError, 'Diverse ranking'):
            check_plan(self.paid, self.plan)

    def test_reject_padding_and_false_fallback(self):
        with self.assertRaisesRegex(ValueError, 'encoding'):
            cells(mask(0)[:-1] + '1')
        self.plan['thresholds'][-1] = 4
        with self.assertRaisesRegex(ValueError, 'thresholds'):
            check_plan(self.paid, self.plan)

    def test_equal_score_breaks_tie_by_mask(self):
        pool = self.plan['candidates']
        for row in pool.values():
            row['score'] = 1
        self.picks['direct'] = sorted(pool)[:5]
        self.picks['diverse'], self.plan['thresholds'] = diverse(pool)
        check_plan(self.paid, self.plan)
        self.picks['direct'].reverse()
        with self.assertRaisesRegex(ValueError, 'Direct ranking'):
            check_plan(self.paid, self.plan)

    def test_overlap_allowed_but_budget_and_labels_enforced(self):
        selected = {'ppo': self.picks['direct'], **self.picks}
        self.assertEqual(set(ARMS), set(selected))
        events = [[k, 1] for k in self.paid] + [[k, 180] for k in selected['ppo']]
        history = dict(events=events, designer='s2', stream=NEW[0], at=625)
        truth = {k: 8.0 for k in self.plan['candidates']}
        result = dict(selected=selected, forces=truth)
        seen = {}
        args = (NEW[0], self.paid, self.picks, history, result, seen)
        check_labels(*args)
        self.assertEqual(len(seen), N + 7)
        truth[mask(0)] += 0.1
        with self.assertRaisesRegex(ValueError, 'Inconsistent force'):
            check_labels(*args)
        truth[mask(0)] = 8.0
        selected['random'] = selected['random'][:-1]
        with self.assertRaisesRegex(ValueError, 'Charged budget'):
            check_labels(*args)


if __name__ == '__main__':
    unittest.main()

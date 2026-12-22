"""Small synthetic checks for the accounting rules. Does not launch FEMM."""
import unittest
from types import SimpleNamespace

import numpy as np

from ranking import prefix, rank
from report import compare


class ZeroCorrection:
    def predict(self, x):
        return np.zeros(len(x))


class TestTrial(unittest.TestCase):
    def test_full_layouts_expand_the_shared_prefix(self):
        # A reset, six candidates, then three new intermediate states.
        e = [('reset', 9)] + [(f'f{i}', 180) for i in range(6)]
        e.extend([('x', 99), ('y', 108), ('z', 117)])
        ppo, sub, full = prefix(e, 8)
        self.assertEqual(ppo, [k for k, _ in e[:8]])
        self.assertEqual(sub, ['reset', 'x', 'y'])
        self.assertEqual(full, [k for k, _ in e[1:7]])
        self.assertEqual(len(ppo), len(sub) + 5)

    def test_exhausted_pool(self):
        e = [('reset', 9)] + [(f'f{i}', 180) for i in range(9)]
        self.assertEqual(len(prefix(e, 200)[0]), 6)
        self.assertEqual(prefix(e[:3], 200), (['reset', 'f0', 'f1'], ['reset'], ['f0', 'f1']))
        self.assertEqual(prefix(e, 0), ([], [], []))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            prefix([('a', 45), ('a', 45)], 2)

    def test_ties_and_overlap(self):
        masks = np.zeros((7, 630), dtype=np.uint8)
        for i in range(7):
            masks[i, i:i + 180] = 1
        keys = [np.packbits(m).tobytes().hex() for m in masks]
        b = SimpleNamespace(residual=ZeroCorrection(), spatial=ZeroCorrection())
        picks = rank(b, 500, keys, np.ones(7))
        self.assertEqual(picks['arrival'], keys[:5])
        for arm in ('frozen', 'residual', 'spatial'):
            self.assertEqual(picks[arm], sorted(keys)[:5])
        masks[0, 0] = 0
        with self.assertRaises(ValueError):
            rank(b, 500, [np.packbits(masks[0]).tobytes().hex()], [1])

    def test_average_of_paired_percentages(self):
        r = compare([dict(ppo_N=2., spatial_N=3.), dict(ppo_N=10., spatial_N=9.),
                     dict(ppo_N=100., spatial_N=100.)], 'spatial', 'ppo')
        self.assertEqual((r['wins'], r['ties'], r['losses']), (1, 1, 1))
        self.assertAlmostEqual(r['mean_pct'], 40. / 3.)


if __name__ == '__main__':
    unittest.main()

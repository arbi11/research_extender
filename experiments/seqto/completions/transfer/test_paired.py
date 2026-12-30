import unittest
from dataclasses import replace

import example
from paired import best_value, evaluate, extend, freeze


class Contract(unittest.TestCase):
    def make(self, **changes):
        settings = dict(prefix=(('a', 8), ('b', 2)), budget=4, k=2, seed=51,
                        generate=lambda prefix: [('a', 'x'), ('b', 'x'), ('a', 'y'),
                                                 ('a', 'x'), ('a', 'z')],
                        replay=lambda parent, actions: parent + ''.join(actions),
                        predict={'a': 1, 'b': 5, 'ax': 4, 'bx': 5, 'ay': 4}.__getitem__,
                        excluded={'az'})
        return freeze(**{**settings, **changes})

    def test_exclusion_deduplication_ties_and_local_correction(self):
        plan = self.make()
        self.assertEqual([c.key for c in plan.pool], ['ax', 'bx', 'ay'])
        self.assertEqual(dict(plan.choices)['direct'], ('bx', 'ax'))
        self.assertEqual(dict(plan.choices)['local'], ('ax', 'ay'))
        self.assertEqual(plan.digest(), self.make().digest())

    def test_overlap_charged_per_arm_and_baseline_is_private(self):
        plan = self.make()
        calls = []

        def next_new(history):
            if len(history) == 2:
                self.assertEqual(history, plan.prefix)
                return 'bx'
            self.assertEqual(history, plan.prefix + (('bx', 3),))
            return 'other'

        def solve(key):
            calls.append(key)
            return 3

        results = evaluate(plan, plan.digest(), next_new=next_new, solve=solve)
        self.assertEqual(calls, ['bx', 'other', 'ax', 'ay'])
        for paid in results.values():
            self.assertEqual(len(paid), len(dict(paid)))
            self.assertEqual(len(paid), 4)
            self.assertEqual(best_value(paid), 8)

    def test_changed_plan_stops_before_any_solver_calls(self):
        plan = self.make()
        with self.assertRaisesRegex(ValueError, 'Changed plan'):
            evaluate(replace(plan, seed=100), plan.digest(), next_new=self.fail, solve=self.fail)

    def test_refuse_shortfalls_bad_parents_and_bad_scores(self):
        for setting in [dict(prefix=(('a', 1), ('a', 2))), dict(prefix=(('a', 1),)),
                        dict(generate=lambda p: [('unpaid', 'x')]),
                        dict(excluded={'az', 'ay', 'ax'}), dict(predict=lambda key: float('nan'))]:
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                self.make(**setting)
        with self.assertRaises(ValueError):
            extend((('a', 3),), 1, lambda history: 'a', self.fail)
        with self.assertRaises(ValueError):
            extend((), 1, lambda history: 'a', lambda key: float('inf'))

    def test_worked_example(self):
        results = example.run()
        self.assertEqual({name: best_value(h) for name, h in results.items()},
                         dict(baseline=154, direct=159, local=159, random=161))
        for history in results.values():
            self.assertEqual(history[:195], results['baseline'][:195])
            self.assertEqual(len(history), 200)
            self.assertEqual(len(dict(history)), 200)
        with self.assertRaises(ValueError):
            example.replay('A', ('B',))


if __name__ == '__main__':
    unittest.main()

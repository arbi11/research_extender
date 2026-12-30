"""Small public regression tests. No network, solver or private artifacts."""
import unittest
from study import RECORD, read,HERE
from validate import cells,compare,public


class Tests(unittest.TestCase):
    def test_coordinates(self):
        key=format(1<<(631-35*14-8),'0158x')
        self.assertEqual(cells(key),{(14,8)})
        with self.assertRaises(ValueError):
            cells(format(1<<(631-35*5-12),'0158x'))
        with self.assertRaises(ValueError):
            cells(format(1,'0158x'))

    def test_ordering(self):
        old=dict(femm_N=RECORD,repeat_N=RECORD)
        for delta in (0.000009,-0.01):
            with self.assertRaises(ValueError):
                compare(old,dict(femm_N=RECORD+delta,repeat_N=RECORD+delta))
        with self.assertRaises(ValueError):
            compare(old,dict(femm_N=RECORD+.1,repeat_N=RECORD+.102))
        compare(old,dict(femm_N=RECORD+.001,repeat_N=RECORD+.0011))

    def test_budget(self):
        rows=read(HERE/'results/calls.csv')
        checks=read(HERE/'results/checks.csv')
        public(rows,checks)
        with self.assertRaises(ValueError):
            public(rows[:-1],checks)
        rows[10]['iron']=181
        with self.assertRaises(ValueError):
            public(rows,checks)

    def test_wrong_winner(self):
        rows=read(HERE/'results/calls.csv')
        checks=read(HERE/'results/checks.csv')
        with self.assertRaises(ValueError):
            public(rows,checks[::-1])
        rows[10]['best_paid_N']=0
        with self.assertRaises(ValueError):
            public(rows,checks)


if __name__=='__main__':
    unittest.main()

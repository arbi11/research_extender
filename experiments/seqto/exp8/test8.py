"""Offline checks and negative controls on the published Experiment 8 numbers."""
import unittest
from verify8 import HERE,public,read
from plan8 import choose_start
from refine8 import rank


class TestRun(unittest.TestCase):
    def setUp(self):
        self.inputs={name:read(HERE/f'results/{name}.csv')
                     for name in ('calls','distances','pools','imagination','pairs')}

    def test_counts(self):
        decision=public(**self.inputs)['decision'][0]
        self.assertEqual((decision['calls'],decision['distinct'],decision['confirmations']),(200,195,5))
        self.inputs['calls'].pop()
        with self.assertRaises(ValueError):
            public(**self.inputs)

    def test_distance(self):
        self.inputs['distances'][2]['relocations']='1'
        with self.assertRaises(ValueError):
            public(**self.inputs)

    def test_seed_separation(self):
        rows=[dict(key=format(255<<(i*8),'x'),pred_N=50-i) for i in range(5)]
        rows.append(dict(key='1fe',pred_N=49.9))
        gap,winners=choose_start(rows)
        self.assertEqual(gap,8)
        self.assertEqual(winners,rows[:5])

    def test_donor_ties(self):
        rows=[dict(key=str(i),pred_N=70,flux_T=b) for i,b in enumerate((1.5,1.5,1.0,1.9))]
        self.assertEqual([r['key'] for r in rank(rows)],['2','0','1','3'])

    def test_recenter(self):
        self.inputs['calls'][100]['parent']='199'
        with self.assertRaises(ValueError):
            public(**self.inputs)

    def test_pairs(self):
        from verify8 import match_moves
        r=self.inputs['calls']
        contrast=match_moves([5,6,9,13],r[:4],1,2)
        self.assertEqual(len(contrast),1)
        self.assertEqual(contrast[0]['before_call'],'1')
        self.assertEqual(contrast[0]['after_call'],'2')
        self.inputs['pairs'][0]['gain_N']='20'
        with self.assertRaises(ValueError):
            public(**self.inputs)

    def test_repeat(self):
        self.inputs['calls'][-2]['force_N']='999'
        with self.assertRaises(ValueError):
            public(**self.inputs)


if __name__=='__main__':
    unittest.main()

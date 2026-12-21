"""Public unit tests and checks on the committed paired force ledger."""
from itertools import combinations
import unittest
from verify9 import HERE,TOL,public,interval,read,classify
from frame9 import bit,SOURCE,DEST,DELTA,family


class Tests(unittest.TestCase):
    def setUp(self):
        self.data=read(HERE/'results/pairs.csv')

    def test_ledger(self):
        self.assertEqual(public(self.data)['decision'][0]['calls'],200)
        with self.assertRaises(ValueError):
            public(self.data[:-1])

    def test_direction(self):
        self.data[0]['before_N'],self.data[0]['after_N']=self.data[0]['after_N'],self.data[0]['before_N']
        with self.assertRaises(ValueError):
            public(self.data)

    def test_duplicate(self):
        self.data[2]['before_call']=self.data[0]['before_call']
        with self.assertRaises(ValueError):
            public(self.data)

    def test_tolerance(self):
        self.assertEqual([classify(x) for x in (-.1,-TOL,0,TOL,.1)],['loss','tie','tie','tie','win'])

    def test_label_blindness(self):
        k=bit(10,12)
        starts=[k|DEST,k|SOURCE,k|bit(8,24),0,0]
        self.assertEqual(family(k|SOURCE,starts),family(k|DEST,starts))
        self.assertEqual(family(k|SOURCE,starts),1)
        self.assertEqual((k|SOURCE)^DELTA,k|DEST)

    def test_finite_population_interval(self):
        for k in range(8):
            self.assertEqual(interval(7,7,k),(k,k))
        # Exhaustive inversion on a small population with 924 possible draws.
        all_draws=list(combinations(range(12),6))
        for w in range(7):
            feasible=[]
            for m in range(13):
                wins=[sum(i<m for i in d) for d in all_draws]
                if min(sum(x<=w for x in wins),sum(x>=w for x in wins))*160>=len(all_draws):
                    feasible.append(m)
            self.assertEqual(interval(12,6,w),(min(feasible),max(feasible)))

    def test_population_weights(self):
        weighted=public(self.data)['weighted'][0]
        self.assertEqual(weighted['population'],2452)
        self.assertLessEqual(weighted['lower_95'],weighted['estimated_win_fraction'])
        self.assertGreaterEqual(weighted['upper_95'],weighted['estimated_win_fraction'])


if __name__=='__main__':
    unittest.main()

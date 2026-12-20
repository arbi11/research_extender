"""Offline regression tests against the checked-in Experiment 7 tables."""
import unittest
from verify7 import HERE, paired, public, read
from plan7 import midranks,rank_group


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows=read(HERE/'results/calls.csv')

    def test_rank(self):
        self.assertEqual(midranks([4,3,3,1]),{1:0,3:3,4:6})
        self.assertEqual(midranks([4,3,3,1],True),{4:0,3:3,1:6})
        base=dict(actions='3',kind='interior',remove_r=1,remove_c=1,add_r=2,add_c=2)
        choices=[dict(base,key=k,flux_T=b) for k,b in [('d',1),('b',1),('c',.5),('a',.1)]]
        got=rank_group(choices,dict(d=3,b=3,c=3,a=1))
        self.assertEqual([r['key'] for r in got],['c','b','d','a'])

    def test_budget(self):
        self.assertEqual(public(self.rows)['decision'][0]['charged'],200)
        with self.assertRaises(ValueError):
            public(self.rows[:-1])
        self.rows[100]['rank']='2'
        with self.assertRaises(ValueError):
            public(self.rows)

    def test_bad_repeat(self):
        self.rows[-5]['force_N']='70'
        with self.assertRaises(ValueError):
            public(self.rows)

    def test_mesh_mismatch(self):
        self.rows[1]['mesh_sha256']='mismatch'
        with self.assertRaises(ValueError):
            public(self.rows)

    def test_sensitivity(self):
        rows=self.rows[:6]
        for i in (0,2,4):
            rows[i+1]['force_N']=str(float(rows[i]['force_N'])+.05)
        self.assertTrue(paired(rows,'initial')[0]['stable'])
        rows[-1]['force_N']=str(float(rows[-2]['force_N'])-.05)
        self.assertFalse(paired(rows,'initial')[0]['stable'])
        rows[-1]['force_N']=str(float(rows[-2]['force_N'])+.07)
        self.assertFalse(paired(rows,'initial')[0]['stable'])
        rows[-1]['force_N']=str(float(rows[-2]['force_N'])+.05)
        rows[-2]['gap_triangles']=rows[-1]['gap_triangles']=rows[-3]['gap_triangles']
        self.assertFalse(paired(rows,'initial')[0]['stable'])


if __name__=='__main__':
    unittest.main()

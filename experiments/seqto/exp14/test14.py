"""Independent checks of the public comparison and the sealed predictions."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import unittest
from report14 import load, HERE, evaluate, TOL
from diagnostics14 import diagnose


class PublicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=HERE/'results'
        cls.rows,cls.report=evaluate(cls.folder)
        cls.force={int(x['call']):float(x['force_N']) for x in load(cls.folder/'calls.csv')}

    def test_frozen_inputs(self):
        h=lambda p:sha256(p.read_bytes()).hexdigest()
        lock=json.loads((self.folder/'stage2_lock.json').read_text())['prior']
        self.assertEqual(h(HERE/'first.json'),lock['first'])
        self.assertEqual(h(self.folder/'predictions.csv'),lock['predictions'])
        cols=('scalar','direction','topology','original','veto','fallback')
        data=['parent,'+','.join(cols)]
        for i,r in enumerate(self.rows,1):
            data.append(','.join(map(str,[i]+[r[k+'_call'] for k in cols])))
        self.assertEqual(sha256(('\n'.join(data)+'\n').encode()).hexdigest(),lock['decisions'])
        for stage in (3,5):
            late=json.loads((self.folder/f'stage{stage}_lock.json').read_text())['prior']
            self.assertTrue(all(late[k]==v for k,v in lock.items()))

    def test_decisions(self):
        pred=load(self.folder/'predictions.csv')
        diffs=[]
        for i,r in enumerate(self.rows,1):
            options=list(range(4*i+25,4*i+29))
            chosen=[]
            for key in ('direction','scalar'):
                scored=[(float(pred[j-29][key]),-j) for j in options]
                j=-max(scored+[(0,0)])[1]
                self.assertEqual(r[key+'_call'],j)
                chosen.append(self.force[j or i])
            self.assertAlmostEqual(r['oracle_N'],max(self.force[x] for x in [i]+options)-self.force[i])
            diffs.append(chosen[0]-chosen[1])
        self.assertEqual((sum(d>TOL for d in diffs),sum(d< -TOL for d in diffs)),(7,1))
        self.assertAlmostEqual(mean(diffs),1.0073170077383886)
        self.assertAlmostEqual((sum(diffs)-max(diffs))/27,self.report['primary']['deletion_min_N'])
        self.assertAlmostEqual((sum(diffs)-min(diffs))/27,self.report['primary']['deletion_max_N'])

    def test_diagnostic(self):
        d=diagnose(self.folder)
        self.assertEqual(d['heuristic']['oracle_ties'],25)
        self.assertEqual(d['selected_historical_singles']['negative'],43)
        self.assertAlmostEqual(d['heuristic']['mean_N'],7.798407218920011)
        self.assertEqual(d['decomposition']['recipient']['count'],3)

    def test_confirmations(self):
        self.assertEqual(len(self.force),200)
        self.assertEqual(self.force[197],73.79336957338529)
        best=sorted(range(1,197),key=self.force.get,reverse=True)[:3]
        self.assertEqual(best,[150,146,179])
        self.assertEqual([self.force[i] for i in best],[self.force[i] for i in range(198,201)])
        self.assertFalse(self.report['new_record'])
        self.assertLessEqual(self.report['max_steps'],75)


if __name__=='__main__':
    unittest.main()

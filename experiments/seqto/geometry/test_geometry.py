"""Small numerical controls and consistency checks, including a spherical loop."""
import unittest
import numpy as np
from designs import HERE, read, edges
from rank import logmap, transport, unit
from replay import choose


class Geometry(unittest.TestCase):
    def test_exp_log(self):
        x,y,_=np.eye(3)
        v=logmap(x,y)
        a=np.linalg.norm(v)
        self.assertAlmostEqual(a,np.pi/2)
        np.testing.assert_allclose(np.cos(a)*x+np.sin(a)*v/a,y,atol=1e-12)
        np.testing.assert_allclose(logmap(x,x),0.,atol=1e-12)

    def test_loop(self):
        x,y,z=np.eye(3)
        v=x.copy()
        for a,b in [(z,x),(x,y),(y,z)]:
            v=transport(a,b,v)
            self.assertAlmostEqual(float(v@b),0.)
        np.testing.assert_allclose(v,y,atol=1e-12)

    def test_roundtrip(self):
        rng=np.random.default_rng(400)
        x,y,z=unit(rng.normal(size=(3,50,64)))
        v=logmap(x,y)
        t=transport(x,z,v)
        np.testing.assert_allclose(transport(z,x,t),v,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.linalg.norm(t,axis=1),atol=1e-12)

    def test_antipodes(self):
        x,y,_=np.eye(3)
        with self.assertRaises(ValueError):
            logmap(x,-x)
        with self.assertRaises(ValueError):
            transport(x,-x,y)

    def test_decisions(self):
        g={1:[2,3],2:[1,3],3:[1,2]}
        s={(1,2):1.,(1,3):1.,(2,1):3.,(2,3):.5,(3,1):-1.,(3,2):0.}
        self.assertEqual(choose(1,g,s),[1,2,3])
        self.assertEqual(choose(3,g,s),[3])

    def test_summaries(self):
        a=read(HERE/'results/navigation.csv')
        for r in a:
            self.assertEqual(sum(int(r[k]) for k in ('better','equal','worse')),int(r['n']))
            self.assertGreaterEqual(float(r['regret_N']),-1e-10)
        for task,n in [('full_1',90),('other_1',52),('pairs',100)]:
            subset=[r for r in a if r['task']==task]
            self.assertTrue(subset)
            self.assertTrue(all(int(r['n'])==n for r in subset))


if __name__=='__main__':
    unittest.main()

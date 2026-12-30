"""Numerical checks on synthetic relocations. No archive, fits or solver required."""
import unittest

import numpy as np
import torch

import metric


class TestMetric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(20261222)
        cls.x = np.zeros((8, 288), dtype=np.float64)
        cls.x[:, :179] = 1
        cls.x[np.arange(8), 179 + np.arange(8)] = 1
        cls.edges = np.array([[0, 1], [0, 3], [1, 4], [5, 6]])
        cls.fit = metric.Response(cls.x, rng.uniform(0, 2, (8, 10)), rng.uniform(50, 70, 8))
        cls.models = []
        with torch.random.fork_rng(devices=[]):
            for seed in metric.SEEDS:
                torch.manual_seed(seed)
                net = metric.network().double().eval().requires_grad_(False)
                cls.models.append((net, torch.from_numpy(cls.x.mean(0))))

    def test_response_derivative(self):
        i, j = self.edges.T
        u = self.x[j] - self.x[i]
        p = self.x[i] + .37 * u
        h = 1e-5
        fd = (self.fit(p + h*u) - self.fit(p - h*u)) / (2*h)
        np.testing.assert_allclose(self.fit.derivative(p, u), fd, atol=2e-8, rtol=1e-7)
        v = metric.speed2(self.fit, self.models, p, u)
        np.testing.assert_allclose(v[:, 0], np.mean(fd[:, :-1]**2, axis=1), rtol=1e-7)
        np.testing.assert_allclose(v[:, 1], fd[:, -1]**2, atol=1e-7, rtol=1e-7)

    def test_unit_sphere_tangent_speed(self):
        i, j = self.edges.T
        u = self.x[j] - self.x[i]
        p = self.x[i] + .67 * u
        speeds = metric.speed2(self.fit, self.models, p, u)
        h = 1e-5
        for k, (net, center) in enumerate(self.models):
            def embedding(q):
                z = net(torch.from_numpy(q) - center).numpy()
                return z / np.linalg.norm(z, axis=1, keepdims=True)
            tangent = (embedding(p + h*u) - embedding(p - h*u)) / (2*h)
            np.testing.assert_allclose(np.sum(tangent * embedding(p), axis=1), 0, atol=1e-9)
            np.testing.assert_allclose(speeds[:, k+2], np.sum(tangent**2, axis=1), rtol=1e-7)

    def distances(self, order, reverse=False):
        t, w = metric.quadrature(order)
        edges = self.edges[:, ::-1] if reverse else self.edges
        v = metric.grid_speed(self.x, edges, self.fit, self.models, t)
        return metric.lengths(v, w @ v.mean(axis=1), w)

    def test_symmetry_and_quadrature(self):
        forward, reverse = self.distances(5), self.distances(5, True)
        reference = self.distances(15)
        for method, d in forward.items():
            np.testing.assert_allclose(d, reverse[method], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(d, reference[method], atol=1e-5, rtol=1e-5)

    def test_floor_sign_and_block_weights(self):
        _, w = metric.quadrature(5)
        scale = np.ones(2 + len(metric.SEEDS))
        v = np.zeros((5, 4, len(scale)))
        d = metric.lengths(v, scale, w)
        for k, length in d.items():
            np.testing.assert_allclose(length, 1 if k == 'raw' else np.sqrt(.05))
        v[:, :, 0], v[:, :, 1], v[:, :, 2:] = 4., 9., 16.
        d = metric.lengths(v, scale, w)
        np.testing.assert_allclose(d['joint'], np.sqrt(.05 + .95*(4+9)/2))
        np.testing.assert_allclose(d['hybrid'], np.sqrt(.05 + .95*(4+9+16)/3))
        score = np.array([2., -1., 0., -1e-8])
        for length in self.distances(5).values():
            np.testing.assert_array_equal(np.sign(score * length), np.sign(score))

    def test_reject_self_loop(self):
        with self.assertRaises(ValueError):
            metric.grid_speed(self.x, np.array([[0, 0]]), self.fit, self.models, [.5])


if __name__ == '__main__':
    unittest.main()

"""Numerical reproducibility of the independent implementation."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from .guarded import Guard, Guarded
from .independent import CHALLENGE, covariance, simulate
from .pulses import experiment
from .trials import lhs, named


class GuardTests(TestCase):
    def test_covariance(self):
        rng = np.random.default_rng(92)
        for _ in range(20):
            q = rng.normal(size=(4, 4))
            p = q @ q.T
            h = 0.1
            x, y = rng.normal(size=2)
            a = np.array(
                [[1, h, h * h / 2, x], [0, 1, h, y], [0, 0, 1, 0], [0, 0, 0, 1.0]]
            )
            tri = np.triu_indices(4)
            packed = p[tri]
            covariance(packed, np.zeros(10), h, x, y)
            np.testing.assert_allclose(
                packed, (a @ p @ a.T)[tri], rtol=1e-12, atol=1e-12
            )

    def test_separate_propagations(self):
        env = dict(named())
        for case in ("load_100", "vent", "room", "slow"):
            p = env[case]
            ref = experiment(p, Guard(), steps=4, policy=Guarded, seconds=25.0)
            tr = simulate(p, seconds=25.0)
            self.assertFalse(tr.cutoff)
            np.testing.assert_array_equal(ref.command, tr.command)
            np.testing.assert_allclose(ref.true[:, 0], tr.true[:, 0], atol=5e-7)
            np.testing.assert_allclose(
                ref.estimated[:, 0], tr.estimated[:, 0], atol=5e-7
            )

    def test_bad_launch(self):
        p = list(lhs(384, 13590))[149][1]
        bad = experiment(p, seconds=20, seed=226149)
        tr = simulate(p, seconds=20, seed=226149)
        self.assertGreater(bad.metrics(0.03)["peak_cm"], 30)
        self.assertLess(tr.metrics(0.03)["peak_cm"], 8)

    def test_disturbance_and_sensor_dropout(self):
        p = replace(dict(named())["load_0"], sensor_sd=0.0, missing=0.0)
        a = simulate(p, seconds=50.0)
        b = simulate(p, seconds=50.0, challenge=CHALLENGE)
        self.assertTrue(np.all(a.true == 0.0))
        self.assertEqual(np.count_nonzero(np.isnan(b.observation)), 10)
        self.assertTrue(np.all(np.isnan(b.observation[300:310])))
        self.assertGreater(np.max(b.true[:, 0]), 0.02)
        self.assertGreater(b.metrics(0.03)["starts"], 0)
        self.assertFalse(b.cutoff)

    def test_domain(self):
        with self.assertRaises(ValueError):
            Guard(uncertainty=-1.0)
        with self.assertRaises(ValueError):
            simulate(steps=0)

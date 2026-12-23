import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import covariance_intersection as c  # noqa: E402


def test_ci_complementary_sources_beats_each():
    P1 = np.diag([0.01, 1.0, 1.0, .01, .01, .01]); P2 = np.diag([1.0, 0.01, 1.0, .01, .01, .01])
    x, P, w = c.ci(np.zeros(6), P1, np.zeros(6), P2)
    assert 0.2 < w < 0.8 and np.trace(P) < min(np.trace(P1), np.trace(P2))


def test_ci_identical_sources_unchanged():
    P = np.eye(6) * 0.5
    x, Pf, w = c.ci(np.ones(6), P, np.ones(6), P)
    assert np.allclose(x, 1) and np.allclose(Pf, P, atol=1e-6)


def test_selftest_runs():
    c.selftest()

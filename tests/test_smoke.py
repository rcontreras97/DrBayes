import numpy as np

from drbayes import DoubleRobustBayesATE


def _dgp(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    pi = 1.0 / (1.0 + np.exp(-(X @ np.array([0.8, -0.5, 0.3]))))
    D = (rng.uniform(size=n) < pi).astype(float)
    m1 = 1.0 / (1.0 + np.exp(-(0.6 + X @ np.array([0.5, 0.4, -0.3]))))
    m0 = 1.0 / (1.0 + np.exp(-(X @ np.array([0.3, -0.2, 0.2]))))
    Y = np.where(D == 1,
                 (rng.uniform(size=n) < m1).astype(float),
                 (rng.uniform(size=n) < m0).astype(float))
    return X, D, Y


def test_runs_and_returns_sensible_interval():
    X, D, Y = _dgp(400, seed=1)
    res = DoubleRobustBayesATE(n_draws=500, trim=0.01, random_state=0).fit(X, D, Y)
    assert res.ci[0] < res.ate < res.ci[1]
    assert 0.0 < res.ci_length < 1.0
    assert -1.0 <= res.ate <= 1.0
    assert res.draws.shape == (500,)


def test_reproducible_with_seed():
    X, D, Y = _dgp(300, seed=2)
    a = DoubleRobustBayesATE(n_draws=400, random_state=7).fit(X, D, Y).ate
    b = DoubleRobustBayesATE(n_draws=400, random_state=7).fit(X, D, Y).ate
    # same seed => same result up to BLAS floating-point nondeterminism
    assert abs(a - b) < 1e-6

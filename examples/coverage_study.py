"""Monte-Carlo coverage study for DoubleRobustBayesATE on a synthetic binary DGP.

Reproduces the numbers in the README Status table. Run:
    python examples/coverage_study.py
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")
from drbayes import DoubleRobustBayesATE  # noqa: E402

B1 = np.array([0.5, 0.4, -0.3])
B0 = np.array([0.3, -0.2, 0.2])
BP = np.array([0.8, -0.5, 0.3])


def dgp(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    pi = 1.0 / (1.0 + np.exp(-(X @ BP)))
    D = (rng.uniform(size=n) < pi).astype(float)
    m1 = 1.0 / (1.0 + np.exp(-(0.6 + X @ B1)))
    m0 = 1.0 / (1.0 + np.exp(-(X @ B0)))
    Y = np.where(D == 1, rng.uniform(size=n) < m1, rng.uniform(size=n) < m0).astype(float)
    return X, D, Y


def true_ate(big=300_000, seed=999):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(big, 3))
    m1 = 1.0 / (1.0 + np.exp(-(0.6 + X @ B1)))
    m0 = 1.0 / (1.0 + np.exp(-(X @ B0)))
    return float(np.mean(m1 - m0))


def study(tau0, n, reps, n_draws=1000):
    cov, est, ln = [], [], []
    t0 = time.time()
    for r in range(reps):
        X, D, Y = dgp(n, 1000 + r)
        res = DoubleRobustBayesATE(n_draws=n_draws, trim=0.01, random_state=r).fit(X, D, Y)
        cov.append(res.ci[0] <= tau0 <= res.ci[1])
        est.append(res.ate)
        ln.append(res.ci_length)
    cov, est = np.array(cov), np.array(est)
    mcse = np.sqrt(cov.mean() * (1 - cov.mean()) / reps)
    print(f"n={n:4d} reps={reps:3d}: coverage={cov.mean():.3f} (MCSE {mcse:.3f}) | "
          f"bias={est.mean()-tau0:+.4f} | MC sd={est.std():.4f} | "
          f"CI len={np.mean(ln):.4f} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    tau0 = true_ate()
    print(f"true ATE = {tau0:.4f}")
    study(tau0, n=300, reps=80)
    study(tau0, n=500, reps=40)

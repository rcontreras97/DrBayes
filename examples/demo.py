import numpy as np
from drbayes import DoubleRobustBayesATE


def make_dgp(n, p=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    # propensity (moderate overlap)
    bp = np.array([0.8, -0.5, 0.3])[:p]
    lin_p = X @ bp
    pi = 1.0 / (1.0 + np.exp(-lin_p))
    D = (rng.uniform(size=n) < pi).astype(float)
    # outcome regressions (binary)
    b1 = np.array([0.5, 0.4, -0.3])[:p]
    b0 = np.array([0.3, -0.2, 0.2])[:p]
    m1 = 1.0 / (1.0 + np.exp(-(0.6 + X @ b1)))
    m0 = 1.0 / (1.0 + np.exp(-(0.0 + X @ b0)))
    Y1 = (rng.uniform(size=n) < m1).astype(float)
    Y0 = (rng.uniform(size=n) < m0).astype(float)
    Y = D * Y1 + (1 - D) * Y0
    return X, D, Y


def true_ate(p=3, seed=999, big=400000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(big, p))
    b1 = np.array([0.5, 0.4, -0.3])[:p]
    b0 = np.array([0.3, -0.2, 0.2])[:p]
    m1 = 1.0 / (1.0 + np.exp(-(0.6 + X @ b1)))
    m0 = 1.0 / (1.0 + np.exp(-(0.0 + X @ b0)))
    return float(np.mean(m1 - m0))


if __name__ == "__main__":
    tau0 = true_ate()
    print(f"True ATE (MC): {tau0:.4f}")
    X, D, Y = make_dgp(n=600, seed=1)
    est = DoubleRobustBayesATE(n_draws=1500, trim=0.01, random_state=1)
    res = est.fit(X, D, Y, level=0.95)
    print(f"n used after trim: {res.n_used}")
    print(f"ATE estimate     : {res.ate:.4f}")
    print(f"95% CI           : [{res.ci[0]:.4f}, {res.ci[1]:.4f}]  (len {res.ci_length:.4f})")
    print(f"covers truth?    : {res.ci[0] <= tau0 <= res.ci[1]}")

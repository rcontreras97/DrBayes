"""Laplace-approximation Gaussian-process binary classification.

Rasmussen & Williams (2006), Alg. 3.1 (mode finding) and 3.2 (predictions),
generalised to (i) an arbitrary precomputed covariance (so the Riesz-augmented
kernel can be used), (ii) a constant prior mean, and (iii) joint posterior
samples of the latent at a set of test inputs (the 2n counterfactual points).
This mirrors GPML's infLaplace + likLogistic + meanConst used in the authors'
MATLAB replication code.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular

_JITTER = 1e-8


def _sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def _log_sigmoid(x):
    return np.where(x >= 0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))


def laplace_mode(K, y, m=0.0, tol=1e-8, max_iter=50):
    """Laplace posterior mode for logistic GP classification with prior N(m, K).

    y : binary labels in {0, 1}. m : scalar or (n,) prior mean of the latent.
    Returns (f, log_marg_lik, aux) with aux = {sqrt_W, L, mean}.
    """
    n = K.shape[0]
    K = K + _JITTER * np.eye(n)
    m = np.full(n, m) if np.isscalar(m) else np.asarray(m, float)
    f = m.copy()
    lml_old = -np.inf
    for _ in range(max_iter):
        pi = _sigmoid(f)
        W = np.clip(pi * (1.0 - pi), 1e-12, None)
        sqrt_W = np.sqrt(W)
        B = np.eye(n) + (sqrt_W[:, None] * K * sqrt_W[None, :])
        L = cholesky(B, lower=True)
        b = W * (f - m) + (y - pi)
        Kb = K @ b
        tmp = solve_triangular(L, sqrt_W * Kb, lower=True)
        tmp = solve_triangular(L.T, tmp, lower=False)
        a = b - sqrt_W * tmp
        f = K @ a + m
        log_p = np.sum(y * _log_sigmoid(f) + (1.0 - y) * _log_sigmoid(-f))
        lml = -0.5 * a @ (f - m) + log_p - np.sum(np.log(np.diag(L)))
        if np.abs(lml - lml_old) < tol:
            lml_old = lml
            break
        lml_old = lml
    pi = _sigmoid(f)
    W = np.clip(pi * (1.0 - pi), 1e-12, None)
    sqrt_W = np.sqrt(W)
    B = np.eye(n) + (sqrt_W[:, None] * K * sqrt_W[None, :])
    L = cholesky(B, lower=True)
    return f, lml_old, {"sqrt_W": sqrt_W, "L": L, "mean": m}


def predict_latent(K_train, y, f_hat, aux, K_s, K_ss, m_test=0.0):
    """Joint Gaussian predictive distribution of the latent at test inputs."""
    sqrt_W = aux["sqrt_W"]
    L = aux["L"]
    pi = _sigmoid(f_hat)
    nt = K_s.shape[1]
    m_test = np.full(nt, m_test) if np.isscalar(m_test) else np.asarray(m_test, float)
    mean = m_test + K_s.T @ (y - pi)
    v = solve_triangular(L, sqrt_W[:, None] * K_s, lower=True)
    cov = K_ss - v.T @ v
    return mean, cov


def sample_latent(mean, cov, n_draws, rng):
    """Draw n_draws joint samples of the latent ~ N(mean, cov)."""
    m = mean.shape[0]
    cov = 0.5 * (cov + cov.T)
    jitter = _JITTER
    Lc = None
    for _ in range(8):
        try:
            Lc = cholesky(cov + jitter * np.eye(m), lower=True)
            break
        except np.linalg.LinAlgError:
            jitter *= 10
    if Lc is None:  # eigen-clip fallback (mirrors the MATLAB eig/max(.,1e-6) guard)
        w, V = np.linalg.eigh(cov)
        Lc = V * np.sqrt(np.clip(w, 1e-10, None))[None, :]
    z = rng.standard_normal((m, n_draws))
    return mean[:, None] + Lc @ z

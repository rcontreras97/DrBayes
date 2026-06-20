"""Pilot estimators used by Algorithm 1.

- Propensity score pi_hat: logistic Lasso with CV-chosen penalty (the 'LSO_min'
  option in the authors' code; paper default, Friedman, Hastie & Tibshirani 2010).
- Riesz representer gamma_hat(d, x) = d/pi_hat - (1-d)/(1-pi_hat)   [eq. (2.6)].
- Base-kernel hyperparameters: SE-ARD lengthscales + signal variance + a constant
  mean, chosen by maximising the Laplace approximate log marginal likelihood.
  (The MATLAB code tunes with EP; we use the Laplace ML here. ARD and the constant
  mean match `covSEard` + `meanConst`.)
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegressionCV

from .gp_laplace import laplace_mode
from .kernels import se_ard_kernel


def _glmnet_lambda_path(Xs, y, n_lam=100, ratio=1e-4):
    """glmnet-style binomial lambda path on standardised Xs (alpha=1)."""
    n = len(y)
    lam_max = np.max(np.abs(Xs.T @ (y - y.mean()))) / n
    return np.exp(np.linspace(np.log(lam_max), np.log(lam_max * ratio), n_lam))


def fit_propensity(X, D, trim=None, method="sklearn"):
    """Propensity score via L1-logistic regression.

    method="sklearn": LogisticRegressionCV (default, fast).
    method="glmnet":  glmnet-style lambda.min -- standardise, build glmnet's
        binomial lambda path, 10-fold deviance CV, refit at lambda.min with an
        unpenalised intercept (saga). Closer to the authors' PS_est.R ('LSO_min').
    """
    if method == "glmnet":
        Xs = (X - X.mean(0)) / np.where(X.std(0) < 1e-12, 1.0, X.std(0))
        n = len(D)
        C_grid = 1.0 / (n * _glmnet_lambda_path(Xs, D))
        clf = LogisticRegressionCV(
            Cs=C_grid, cv=10, penalty="l1", solver="saga",
            scoring="neg_log_loss", max_iter=8000, tol=1e-4, refit=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(Xs, D)
        pi = clf.predict_proba(Xs)[:, 1]
    else:
        clf = LogisticRegressionCV(
            Cs=20, cv=5, penalty="l1", solver="liblinear", max_iter=2000,
            scoring="neg_log_loss",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X, D)
        pi = clf.predict_proba(X)[:, 1]
    if trim is not None:
        pi = np.clip(pi, trim, 1.0 - trim)
    else:
        pi = np.clip(pi, 1e-3, 1.0 - 1e-3)
    return pi, clf


def riesz_representer(d, pi):
    """gamma_hat(d, x) = d/pi - (1-d)/(1-pi), eq. (2.6)."""
    d = np.asarray(d, dtype=float)
    return d / pi - (1.0 - d) / (1.0 - pi)


def optimize_base_kernel(Z, y, ard=True, restarts=1, rng=None):
    """Optimise SE(-ARD) hyperparameters + constant mean by Laplace marginal lik.

    Z : (n, q) stacked inputs [x, d] (covariates assumed pre-standardised).
    Returns (log_variance, log_lengthscales (q,), mean_const).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, q = Z.shape

    def unpack(theta):
        log_var = theta[0]
        if ard:
            log_ell = theta[1:1 + q]
        else:
            log_ell = np.full(q, theta[1])
        mean_c = theta[-1]
        return log_var, log_ell, mean_c

    def neg_lml(theta):
        log_var, log_ell, mean_c = unpack(theta)
        K = se_ard_kernel(Z, Z, log_var, log_ell)
        try:
            _, lml, _ = laplace_mode(K, y, m=mean_c)
        except np.linalg.LinAlgError:
            return 1e10
        return -lml if np.isfinite(lml) else 1e10

    dim = 1 + (q if ard else 1) + 1  # var + lengthscale(s) + mean
    best = None
    for r in range(restarts):
        x0 = np.zeros(dim) if r == 0 else rng.normal(0.0, 0.7, size=dim)
        res = minimize(neg_lml, x0, method="Nelder-Mead",
                       options={"maxiter": 60 * dim, "xatol": 2e-2, "fatol": 2e-2})
        if best is None or res.fun < best.fun:
            best = res
    return unpack(best.x)

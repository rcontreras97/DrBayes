"""Covariance kernels for the double-robust Bayesian ATE procedure.

The conditional-mean latent eta^m is a function of (d, x), i.e. treatment is
treated as an extra input dimension (with its own lengthscale a_0n), exactly as
in Section 4.2 of Breunig, Liu & Yu (2025):

    K((d,x),(d',x')) = nu^2 * exp( -a0^2 (d-d')^2 / 2 - sum_l a_l^2 (x_l-x'_l)^2 / 2 ).

The prior adjustment of Algorithm 1 (eta^m = W^m + lambda*gamma_hat,
lambda ~ N(0, sigma_n^2)) is implemented *analytically* as an additive rank-1
term in the covariance, since a Gaussian shift of a GP is again a GP:

    K^c((d,x),(d',x')) = K((d,x),(d',x')) + sigma_n^2 * gamma_hat(d,x) gamma_hat(d',x').

This is the construction in Section 4.2 (cf. Ray & Szabo 2019).
"""
from __future__ import annotations

import numpy as np


def se_ard_kernel(Z1, Z2, log_variance, log_lengthscales):
    """Squared-exponential ARD kernel on stacked inputs Z = [d, x].

    Parameters
    ----------
    Z1, Z2 : ndarray, shape (n1, q) and (n2, q) with q = p + 1.
    log_variance : float, log of nu^2.
    log_lengthscales : ndarray, shape (q,), log of the inverse-rescaling per dim.
        We parametrise via lengthscales ell_j with a_j = 1/ell_j, so the kernel is
        nu^2 exp(-0.5 * sum_j (z_j - z'_j)^2 / ell_j^2).

    Returns
    -------
    K : ndarray, shape (n1, n2).
    """
    Z1 = np.atleast_2d(Z1)
    Z2 = np.atleast_2d(Z2)
    ell = np.exp(log_lengthscales)
    var = np.exp(log_variance)
    # scaled coordinates
    Z1s = Z1 / ell
    Z2s = Z2 / ell
    sq1 = np.sum(Z1s ** 2, axis=1)[:, None]
    sq2 = np.sum(Z2s ** 2, axis=1)[None, :]
    cross = Z1s @ Z2s.T
    d2 = np.maximum(sq1 + sq2 - 2.0 * cross, 0.0)
    return var * np.exp(-0.5 * d2)


def augment_kernel(K, gamma1, gamma2, sigma_n):
    """Add the rank-1 Riesz-representer term sigma_n^2 * gamma1 gamma2^T to K.

    gamma1, gamma2 are the evaluations of gamma_hat at the input points of K's
    rows and columns respectively.
    """
    return K + (sigma_n ** 2) * np.outer(gamma1, gamma2)

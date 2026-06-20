"""Double-robust Bayesian inference on the ATE (binary outcome) -- Algorithm 1.

Breunig, Liu & Yu (2025, Econometrica 93(2), 539-568).

Verified line-by-line against the authors' MATLAB driver (BDR_ATE.m /
Empirical_JobTrain.m). In particular the corrected posterior draw
    tau_check^s = tau^s_eta - b_hat^s,
    b_hat^s = mean_i[ (m^s(1,X_i)-m^s(0,X_i)) - (m_hat(1,X_i)-m_hat(0,X_i))
                       + gamma_hat(D_i,X_i)(m_hat(D_i,X_i)-m^s(D_i,X_i)) ],
is algebraically identical to the driver's
    tau^s + ATE_dr_pre - mean_i gamma_hat(Y-m^s(D)) - mean_i (m^s(1)-m^s(0)),
where the free gamma*Y term cancels (this resolves the main-text eq.(2.8)
notation in favour of the Theorem 3.2 form).

Implementation matches the MATLAB recipe: SE-ARD base kernel + analytic prior
adjustment K^c = K + sigma_n^2 gamma_hat gamma_hat^T with
sigma_n = log(n)/(sqrt(n) Gamma_n), Gamma_n = mean|gamma_hat(D_i,X_i)| on the
trimmed sample; constant GP mean; logistic link; Laplace posterior; the pilot
m_hat is the Monte-Carlo posterior mean of the *unadjusted* GP; F_eta via the
Bayesian bootstrap. Hyperparameters here are tuned by the Laplace marginal
likelihood (the MATLAB code uses EP -- a future refinement).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gp_laplace import laplace_mode, predict_latent, sample_latent, _sigmoid
from .kernels import augment_kernel, se_ard_kernel
from .pilots import fit_propensity, optimize_base_kernel, riesz_representer


@dataclass
class ATEResult:
    ate: float                 # DR Bayes point estimate (posterior mean of corrected draws)
    ci: tuple                  # DR Bayes credible/confidence interval
    ci_length: float
    draws: np.ndarray          # DR Bayes corrected posterior draws
    pi_hat: np.ndarray
    n_used: int
    level: float
    sigma_n: float
    # the three estimators contrasted in the paper (Table I): each maps
    # name -> {"ate", "ci", "ci_length", "draws"}
    estimators: dict = None


class DoubleRobustBayesATE:
    """Double-robust Bayesian ATE estimator for a binary outcome.

    Parameters
    ----------
    n_draws : posterior draws S.
    ard : SE kernel with per-dimension lengthscales (matches covSEard).
    trim : Crump et al. (2009) threshold t; units with pi_hat outside [t, 1-t]
        are dropped (matches the driver's `find(ps>=t & ps<=1-t)`).
    cor_size : c_sigma multiplier on sigma_n (1.0 in the main results).
    random_state : seed.
    """

    def __init__(self, n_draws=2000, ard=True, trim=0.01, cor_size=1.0,
                 propensity="sklearn", random_state=0):
        self.n_draws = int(n_draws)
        self.ard = bool(ard)
        self.trim = trim
        self.cor_size = float(cor_size)
        self.propensity = propensity
        self.random_state = int(random_state)

    def fit(self, X, D, Y, level=0.95):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        D = np.asarray(D, dtype=float).ravel()
        Y = np.asarray(Y, dtype=float).ravel()

        # --- pilot propensity + hard trimming (Crump et al. 2009) ------------
        pi_full, _ = fit_propensity(X, D, method=self.propensity)
        if self.trim is not None and self.trim > 0:
            keep = (pi_full >= self.trim) & (pi_full <= 1.0 - self.trim)
        else:
            keep = np.ones(len(D), dtype=bool)
        X, D, Y, pi = X[keep], D[keep], Y[keep], pi_full[keep]
        n = len(D)

        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xs = (X - mu) / sd

        # Riesz representer (eq. 2.6) at realised and counterfactual inputs
        gamma_obs = riesz_representer(D, pi)
        gamma_1 = riesz_representer(np.ones(n), pi)
        gamma_0 = riesz_representer(np.zeros(n), pi)

        Gamma_n = np.mean(np.abs(gamma_obs))
        sigma_n = self.cor_size * np.log(n) / (np.sqrt(n) * Gamma_n)

        # stacked GP inputs Z = [x, d]  (treatment as last column, as in MATLAB)
        Z_obs = np.column_stack([Xs, D])
        Z1 = np.column_stack([Xs, np.ones(n)])
        Z0 = np.column_stack([Xs, np.zeros(n)])
        Z_test = np.vstack([Z1, Z0])
        gamma_test = np.concatenate([gamma_1, gamma_0])

        # --- hyperparameters (ARD + signal var + constant mean) by ML --------
        log_var, log_ell, mean_c = optimize_base_kernel(Z_obs, Y, ard=self.ard, rng=rng)

        K_tt = se_ard_kernel(Z_obs, Z_obs, log_var, log_ell)
        K_ts = se_ard_kernel(Z_obs, Z_test, log_var, log_ell)
        K_ss = se_ard_kernel(Z_test, Z_test, log_var, log_ell)

        # --- pilot m_hat: MC posterior mean of the UNADJUSTED GP -------------
        f_u, _, aux_u = laplace_mode(K_tt, Y, m=mean_c)
        mean_u, cov_u = predict_latent(K_tt, Y, f_u, aux_u, K_ts, K_ss, m_test=mean_c)
        eta_u = sample_latent(mean_u, cov_u, self.n_draws, rng)        # (2n, S)
        m_u = _sigmoid(eta_u)
        m_hat_1 = m_u[:n, :].mean(1)                                   # MC mean
        m_hat_0 = m_u[n:, :].mean(1)
        m_hat_obs = np.where(D == 1, m_hat_1, m_hat_0)

        # --- adjusted GP: augmented covariance K^c ---------------------------
        Kc_tt = augment_kernel(K_tt, gamma_obs, gamma_obs, sigma_n)
        Kc_ts = augment_kernel(K_ts, gamma_obs, gamma_test, sigma_n)
        Kc_ss = augment_kernel(K_ss, gamma_test, gamma_test, sigma_n)

        f_a, _, aux_a = laplace_mode(Kc_tt, Y, m=mean_c)
        mean_a, cov_a = predict_latent(Kc_tt, Y, f_a, aux_a, Kc_ts, Kc_ss, m_test=mean_c)
        eta_a = sample_latent(mean_a, cov_a, self.n_draws, rng)
        m_draws = _sigmoid(eta_a)
        m1, m0 = m_draws[:n, :], m_draws[n:, :]
        m_obs = np.where((D == 1)[:, None], m1, m0)

        # --- Bayesian bootstrap weights (Remark 2.1) -------------------------
        e = rng.standard_exponential((n, self.n_draws))
        M = e / e.sum(axis=0, keepdims=True)

        # --- corrected posterior draws (Theorem 3.2 form) --------------------
        cate = m1 - m0
        tau_s = np.sum(M * cate, axis=0)              # PA Bayes (prior-adjusted, BB-weighted)
        cate_hat = (m_hat_1 - m_hat_0)[:, None]
        b_hat_s = np.mean(
            cate - cate_hat + gamma_obs[:, None] * (m_hat_obs[:, None] - m_obs),
            axis=0,
        )
        tau_check = tau_s - b_hat_s                   # DR Bayes (+ posterior correction)

        # unadjusted Bayes: BB-weighted CATE from the UNADJUSTED GP draws
        cate_u = m_u[:n, :] - m_u[n:, :]
        tau_bayes = np.sum(M * cate_u, axis=0)

        alpha = 1.0 - level

        def _summ(d):
            lo, hi = np.quantile(d, [alpha / 2, 1.0 - alpha / 2])
            return {"ate": float(np.mean(d)), "ci": (float(lo), float(hi)),
                    "ci_length": float(hi - lo), "draws": d}

        estimators = {
            "Bayes": _summ(tau_bayes),       # unadjusted GP, no correction
            "PA Bayes": _summ(tau_s),        # prior adjustment only
            "DR Bayes": _summ(tau_check),    # prior adjustment + posterior correction
        }
        dr = estimators["DR Bayes"]
        return ATEResult(
            ate=dr["ate"], ci=dr["ci"], ci_length=dr["ci_length"], draws=tau_check,
            pi_hat=pi, n_used=n, level=level, sigma_n=float(sigma_n),
            estimators=estimators,
        )

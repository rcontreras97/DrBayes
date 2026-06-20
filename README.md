# drbayes

Python implementation of the **double-robust Bayesian** inference procedure for the
average treatment effect (ATE) under unconfoundedness, from

> Breunig, C., Liu, R., & Yu, Z. (2025). *Double Robust Bayesian Inference on Average
> Treatment Effects.* Econometrica, 93(2), 539–568. https://doi.org/10.3982/ECTA21442

The authors' official replication code (Zenodo `10.5281/zenodo.14015435`) is in **R and
MATLAB**; this is an independent Python port (v0.1.0).

**Status at a glance.** The estimator is verified line-by-line against the authors' MATLAB
driver. The Table I (WGAN simulation) DR-Bayes row reproduces within Monte-Carlo noise.
Table II (real NSW + PSID) lands in the right region and matches the paper's CI lengths once a
glmnet-style propensity is used, but point estimates still differ — traced to upstream nuisance
estimation (propensity values + GP tuning method), not the estimator. See *Status / validation*.

## Install

```bash
pip install -e .          # from the repo root
python -m pytest -q       # run the smoke tests
```

Requires `numpy`, `scipy`, `scikit-learn`.

## Method (what is implemented)

`Algorithm 1` for a **binary outcome**, with the implementation defaults of Section 4.2.
**Cross-checked line-by-line against the authors' MATLAB driver (`BDR_ATE.m` /
`Empirical_JobTrain.m`): the corrected posterior draw reproduces theirs exactly** — the
free `gamma*y` term cancels (see item 7).

1. Pilot propensity score `pi_hat` via logistic Lasso (CV penalty) → Riesz representer
   `gamma_hat(d,x) = d/pi_hat - (1-d)/(1-pi_hat)`  (eq. 2.6).
2. Constant-mean Gaussian-process prior on the latent `eta^m(d,x)` with a squared-exponential
   **ARD** covariance (per-dimension lengthscales over `(x,d)`); lengthscales, signal
   variance and the constant mean are tuned by the Laplace marginal likelihood. (The MATLAB
   code tunes with EP; Laplace ML here is a close, faster stand-in.)
3. **Prior adjustment** implemented analytically as the augmented covariance
   `K^c = K + sigma_n^2 * gamma_hat gamma_hat^T`, with
   `sigma_n = c_sigma * log(n) / (sqrt(n) * Gamma_n)` and `Gamma_n = mean|gamma_hat(D_i,X_i)|`
   on the **trimmed** sample (`c_sigma = 1`, fixed — not optimised, confirmed in the driver).
4. Pilot conditional mean `m_hat` = **Monte-Carlo posterior mean** of the **unadjusted** GP
   (mean of `sigmoid(latent draws)`, as in the driver).
5. Posterior of `eta^m` via the **Laplace approximation**; joint latent draws at the `2n`
   counterfactual points `(1,X_i)`, `(0,X_i)`, pushed through the logistic link.
6. `F_eta` via the **Bayesian bootstrap** (Dirichlet process, base measure 0; Remark 2.1).
7. **Posterior correction** `b_hat` (eqs. 2.7–2.8). We use the form proved in
   Theorem 3.2,
   `b_hat^s = mean_i[ (m^s(1,X_i)-m^s(0,X_i)) - (m_hat(1,X_i)-m_hat(0,X_i))
                      + gamma_hat(D_i,X_i)(m_hat(D_i,X_i)-m^s(D_i,X_i)) ]`,
   which is **algebraically identical** to the driver's
   `tau^s + ATE_dr_pre - mean_i gamma_hat(Y-m^s(D)) - mean_i(m^s(1)-m^s(0))`
   (the literal main-text reading with a free `y` term would be wrong; the `y` cancels here).
8. Optional Crump et al. (2009) trimming of `pi_hat` to `[t, 1-t]` (the paper relies on it).

Point estimate = mean of the corrected draws; the `(1-alpha)` credible set = empirical
quantiles, which Corollary 3.1 shows is also a frequentist CI with asymptotically exact
coverage.

## Usage

```python
import numpy as np
from drbayes import DoubleRobustBayesATE

est = DoubleRobustBayesATE(
    n_draws=2000, ard=True, trim=0.01,
    propensity="sklearn",   # or "glmnet" for a glmnet-style lambda.min PS
    random_state=0,
)
res = est.fit(X, D, Y, level=0.95)   # X: (n,p), D: (n,) in {0,1}, Y: (n,) in {0,1}
print(res.ate, res.ci, res.ci_length, res.sigma_n)
# res.estimators -> {"Bayes", "PA Bayes", "DR Bayes"}, each {"ate","ci","ci_length","draws"}
```

## Status / validation

Synthetic binary DGP (logistic propensity + logistic outcome regressions), trimming `t=0.01`:

| n   | reps | empirical 95% coverage (MCSE) | bias    | mean CI length |
|-----|------|-------------------------------|---------|----------------|
| 300 | 80   | 0.963 (0.021)                 | -0.022  | 0.219          |
| 500 | 40   | 0.925 (0.042)                 | -0.019  | 0.174          |

Both within Monte-Carlo noise of the nominal 0.95, mildly conservative at small `n`, in line
with the paper's reported DR-Bayes behaviour. (~0.4 s per fit at `n=300`.)

### Reproduction against the paper

A runnable, pre-executed walkthrough lives in **`notebooks/validation.ipynb`**: a toy
double-robustness/calibration check (Bayes vs PA Bayes vs DR Bayes) and a reduced reproduction
of Table I against the paper's published numbers.

**Table I (WGAN-PSID simulation) — reproduced.** Drawing 185 treated + 2490 controls from
the WGAN population (`psid_generated.feather`, available in the authors' replication package
at https://doi.org/10.5281/zenodo.14015435), reduced 30-replication runs match the paper's
DR-Bayes row closely, including the trimmed sample size (`examples/simulation_table1.py`):

| t    | mean n_trim (paper) | bias (paper)     | coverage (paper) | CI len (paper)  |
|------|---------------------|------------------|------------------|-----------------|
| 0.10 | 239 (240)           | -0.018 (-0.024)  | 1.00 (0.983)     | 0.232 (0.223)   |
| 0.05 | 365 (363)           | +0.000 (+0.014)  | 0.967 (0.970)    | 0.231 (0.221)   |

This validates the full pipeline end-to-end (propensity Lasso → prior adjustment → posterior
correction → Bayesian bootstrap) against published numbers, not just the estimator algebra.

**Table II (empirical NSW + PSID) — closer, not exact.** The propensity step matters here.
With sklearn's default L1-logistic CV the trimmed sample is much larger than the paper's
(n_trim 350 / 582 / 1194 vs the paper's 245 / 398 / 740). A **glmnet-style `lambda.min`**
propensity (`propensity="glmnet"`: standardise, glmnet's binomial lambda path, 10-fold
deviance CV, unpenalised intercept) closes most of that gap and brings the **CI lengths** in
line:

| t    | n_trim (paper) | DR Bayes ATE [95% CI]      | CI len (paper) | paper DR Bayes ATE [CI]   |
|------|----------------|----------------------------|----------------|---------------------------|
| 0.10 | 291 (245)      | 0.099 [-0.016, 0.202]      | 0.218 (0.231)  | 0.178 [0.061, 0.293]      |
| 0.05 | 486 (398)      | 0.055 [-0.046, 0.145]      | 0.191 (0.236)  | 0.184 [0.064, 0.294]      |
| 0.01 | 951 (740)      | -0.035 [-0.151, 0.053]     | 0.204          | 0.121 [-0.031, 0.250]     |

Point estimates remain somewhat below the paper's and near the experimental benchmark
(0.111 at t=0.10). The residual gap is no longer just trimming: glmnet's Fortran coordinate
descent yields different `pi_hat` *values* (hence Riesz weights) than sklearn's saga at the
same nominal lambda, and the outcome GP here is tuned by Laplace ML rather than the driver's
EP. Exact Table II numbers would require the authors' saved propensity coefficients
(`Real_ps_est.mat`) and EP tuning. Given Table I reproduces cleanly, this is an
upstream-nuisance issue, not an estimator issue. See `examples/empirical_table2.py`.

## Roadmap

- [x] Validate the core estimator against the MATLAB driver (`b_hat` form and `sigma_n`) — exact match.
- [x] ARD kernel + constant mean + Monte-Carlo pilot `m_hat`, matching the driver's recipe.
- [x] Reproduce Table I (WGAN-DGP simulation) — reduced runs match the DR-Bayes row.
- [x] glmnet-style `lambda.min` propensity (`propensity="glmnet"`) — closes most of the
      Table II trimming/CI-length gap; exact point estimates still need the authors' saved
      coefficients (`Real_ps_est.mat`) and EP-based GP tuning.
- [ ] EP-based hyperparameter tuning (driver uses `infEP`) and analytic ML gradients for speed.
- [ ] Scalable GP backend (inducing points / GPyTorch) for large `n`.
- [ ] Extensions (Section 6): continuous & multinomial outcomes (exponential family,
      generic inverse link `q^{-1}`), and other causal parameters
      (ATT, average policy effects, average derivative).
- [ ] Pluggable nuisance estimators (any propensity / pilot-outcome learner).
- [ ] Sample-splitting option (`BDR_ATE_SS.m`; the main results use the full data twice).

## Limitations & next steps

- **Exact Table II reproduction** needs the authors' saved propensity coefficients
  (`Real_ps_est.mat`), which fix the propensity *values* (and hence the Riesz weights). With an
  independently fit propensity these differ even when the selected `lambda.min` is matched.
- **GP hyperparameter tuning** uses the Laplace marginal likelihood with a derivative-free
  optimiser; the driver uses EP (`infEP`). EP tuning + analytic ML gradients would improve
  fidelity and speed. This is the main remaining fidelity item; it is validatable on Table I
  (known truth) but not on Table II in isolation (confounded with the propensity gap).
- **Scalability**: dense O(n^3) GP; for large n add inducing points / a GPyTorch backend.
- **Extensions (Section 6)**: continuous/multinomial outcomes (exponential family, generic
  inverse link) and other causal parameters (ATT, average policy effects, average derivative);
  sample-splitting (`BDR_ATE_SS.m`).

## License

Code: MIT. The method is due to Breunig, Liu & Yu (2025); please cite the paper.

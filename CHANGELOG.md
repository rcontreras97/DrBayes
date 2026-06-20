# Changelog

## 0.1.0
- First reasonably complete release of the Python port of Breunig, Liu & Yu (2025).
- `Algorithm 1` for binary outcomes: SE-ARD Gaussian-process prior, constant mean,
  analytic prior adjustment `K^c = K + sigma_n^2 gamma_hat gamma_hat^T`, Laplace
  posterior with joint counterfactual sampling, Bayesian bootstrap, and the
  Theorem 3.2 posterior correction.
- Estimator verified line-by-line against the authors' MATLAB driver
  (`BDR_ATE.m` / `Empirical_JobTrain.m`); the `gamma*y` term cancels as predicted.
- Propensity options: `sklearn` (L1-logistic CV, default) and `glmnet`
  (glmnet-style `lambda.min`, closer to the authors' `PS_est.R`).
- Validation: reduced reproduction of Table I (WGAN-PSID simulation) matches the
  DR-Bayes row (n_trim, bias, coverage, CI length); Table II is closer with the
  glmnet propensity but point estimates still differ (documented; needs the
  authors' saved PS coefficients and EP tuning).
- Examples: `coverage_study.py`, `simulation_table1.py`, `empirical_table2.py`.
- Exposed the three estimators (`Bayes`, `PA Bayes`, `DR Bayes`) in `result.estimators`.
- Added `notebooks/validation.ipynb` (pre-executed): toy double-robustness check + reduced Table I.


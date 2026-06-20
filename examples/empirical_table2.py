"""Reproduction attempt of Table II (NSW treated + PSID controls), DR Bayes row.

Requires the Dehejia-Wahba text files `nswre74_treated.txt` (185 treated) and
`psid_controls.txt` (2490 PSID controls), 10 columns each:
  treat, age, education, black, hispanic, married, nodegree, re74, re75, re78.
Covariates (9, following Abadie & Imbens 2011): age, education, black, hispanic,
married, re74, re75, u74=1(re74==0), u75=1(re75==0). Outcome: 1(re78>0).

NOTE: exact reproduction of the paper's point estimates requires the authors'
propensity-score estimates (glmnet `LSO_min`, saved in their replication .mat).
With sklearn's L1-logistic CV the trimmed sample differs, so the numbers below
land in the right region but are not identical -- see the README.

Usage: python examples/empirical_table2.py [treated.txt] [psid_controls.txt]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")
from drbayes import DoubleRobustBayesATE  # noqa: E402

tr_path = sys.argv[1] if len(sys.argv) > 1 else "nswre74_treated.txt"
ct_path = sys.argv[2] if len(sys.argv) > 2 else "psid_controls.txt"
A = np.vstack([np.loadtxt(tr_path), np.loadtxt(ct_path)])
D = A[:, 0]
re74, re75, re78 = A[:, 7], A[:, 8], A[:, 9]
X = np.column_stack([A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5], re74, re75,
                     (re74 == 0).astype(float), (re75 == 0).astype(float)])
Y = (re78 > 0).astype(float)
Xs = (X - X.mean(0)) / X.std(0)

print("experimental benchmark ATE ~ 0.111 [0.026, 0.196]")
print("(propensity: glmnet-style lambda.min)")
for t in (0.10, 0.05, 0.01):
    res = DoubleRobustBayesATE(n_draws=4000, ard=True, trim=t, propensity="glmnet",
                               random_state=1234).fit(Xs, D, Y)
    print(f"t={t:.2f}  n_trim={res.n_used:4d}  DR Bayes ATE={res.ate:+.3f}  "
          f"95% CI=[{res.ci[0]:+.3f}, {res.ci[1]:+.3f}]  CIL={res.ci_length:.3f}")

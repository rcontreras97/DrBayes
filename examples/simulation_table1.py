"""Reduced reproduction of Table I (WGAN-PSID Monte Carlo) for the DR Bayes row.

Requires the WGAN population `psid_generated.feather` (columns: t, age, education,
black, hispanic, married, nodegree, re74, re75, re78, re78_cf). Each replication
draws 185 treated + 2490 control units from the population; the binary outcome is
employment = 1(re78 > 0); the true ATE is computed from both potential outcomes.

Usage: python examples/simulation_table1.py path/to/psid_generated.feather [t] [reps]
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
warnings.filterwarnings("ignore")
from drbayes import DoubleRobustBayesATE  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "psid_generated.feather"
t = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 30

df = pd.read_feather(path)
tc = df["t"].values.astype(float)
re74, re75, re78, cf = (df[c].values for c in ["re74", "re75", "re78", "re78_cf"])
Xpop = np.column_stack([df["age"], df["education"], df["black"], df["hispanic"],
                        df["married"], re74, re75, (re74 == 0).astype(float),
                        (re75 == 0).astype(float)])
Ypop = (re78 > 0).astype(float)
Y1 = np.where(tc == 1, re78 > 0, cf > 0).astype(float)
Y0 = np.where(tc == 1, cf > 0, re78 > 0).astype(float)
ate_true = float((Y1 - Y0).mean())
idx1, idx0 = np.where(tc == 1)[0], np.where(tc == 0)[0]
mu, sd = Xpop.mean(0), Xpop.std(0)

rng = np.random.default_rng(2024)
cov, est, ln, nn = [], [], [], []
t0 = time.time()
for r in range(reps):
    ii = np.concatenate([rng.choice(idx1, 185, True), rng.choice(idx0, 2490, True)])
    X = (Xpop[ii] - mu) / sd
    res = DoubleRobustBayesATE(n_draws=2000, ard=True, trim=t, random_state=r).fit(X, tc[ii], Ypop[ii])
    cov.append(res.ci[0] <= ate_true <= res.ci[1]); est.append(res.ate)
    ln.append(res.ci_length); nn.append(res.n_used)
cov, est = np.array(cov), np.array(est)
print(f"true ATE = {ate_true:.4f}   t = {t:.2f}   reps = {reps}")
print(f"DR Bayes: mean n_trim={np.mean(nn):.0f} | bias={est.mean()-ate_true:+.3f} | "
      f"coverage={cov.mean():.3f} (MCSE {np.sqrt(cov.mean()*(1-cov.mean())/reps):.3f}) | "
      f"CI len={np.mean(ln):.3f} | {time.time()-t0:.0f}s")

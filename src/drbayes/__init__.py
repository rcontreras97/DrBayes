"""drbayes: Double-Robust Bayesian inference on the ATE.

Python implementation of the procedure in
Breunig, Liu & Yu (2025), "Double Robust Bayesian Inference on Average
Treatment Effects", Econometrica 93(2), 539-568.

MVP scope: binary outcome, squared-exponential Gaussian-process priors,
Laplace-approximated posterior. See README for roadmap (continuous/multinomial
outcomes, other causal parameters, scalable GP backends).
"""
from .estimator import ATEResult, DoubleRobustBayesATE

__all__ = ["DoubleRobustBayesATE", "ATEResult"]
__version__ = "0.1.0"

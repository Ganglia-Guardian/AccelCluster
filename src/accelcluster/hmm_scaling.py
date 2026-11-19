"""Gaussian HMM with hmmlearn's fast "scaling" forward-backward made underflow-safe.

hmmlearn's scaling implementation is 2.4-3.4x faster per EM iteration than its log implementation (BENCHMARKS.md),
but it exponentiates the emission log-likelihoods directly. On real data some windows are so unlikely under every
state that a whole frame underflows to 0 and the forward pass fails ("forward pass failed with underflow"; full
mouse 021125_20, K24). This subclass divides each frame's emission probabilities by their maximum before the
forward-backward pass and adds the log of those factors back to the log-likelihood. Per-frame constants cancel in
the scaled lattices, the posteriors and the transition statistics, so the result is the log implementation's up to
rounding (tests/test_hmm_scaling.py). Relies on hmmlearn 0.3.3 internals (pinned in uv.lock).
"""

from __future__ import annotations

import numpy as np
from hmmlearn import _hmmc  # ty: ignore[missing-module-member]  (compiled extension, no type stubs)
from hmmlearn.base import ConvergenceMonitor
from hmmlearn.hmm import GaussianHMM


class StopOnNaNMonitor(ConvergenceMonitor):
    """hmmlearn's convergence monitor, but EM also stops once the log-likelihood is NaN (an emptied state: its mean is
    0/0) instead of running the remaining iterations on NaN parameters; hmmlearn's own test never fires on NaN
    (NaN - x < tol is False). Used by both implementations in ``methods.HMMWindows``."""

    @property
    def converged(self):
        return super().converged or (len(self.history) > 0 and not np.isfinite(self.history[-1]))


class NormalizedScalingGaussianHMM(GaussianHMM):
    def __init__(self, *args, **kwargs):
        kwargs["implementation"] = "scaling"
        super().__init__(*args, **kwargs)

    def _normalized_frameprob(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        log_frameprob = self._compute_log_likelihood(X)
        shift = log_frameprob.max(axis=1, keepdims=True)
        return np.exp(log_frameprob - shift), float(shift.sum())

    def _fit_scaling(self, X):
        frameprob, shift = self._normalized_frameprob(X)
        log_prob, fwdlattice, scaling_factors = _hmmc.forward_scaling(self.startprob_, self.transmat_, frameprob)
        bwdlattice = _hmmc.backward_scaling(self.startprob_, self.transmat_, frameprob, scaling_factors)
        posteriors = self._compute_posteriors_scaling(fwdlattice, bwdlattice)
        return frameprob, log_prob + shift, posteriors, fwdlattice, bwdlattice

    def _score_scaling(self, X, lengths=None, *, compute_posteriors):
        from hmmlearn import _utils

        log_prob = 0.0
        sub_posteriors = [np.empty((0, self.n_components))]
        for sub_X in _utils.split_X_lengths(X, lengths):
            frameprob, shift = self._normalized_frameprob(sub_X)
            log_probij, fwdlattice, scaling_factors = _hmmc.forward_scaling(
                self.startprob_, self.transmat_, frameprob)
            log_prob += log_probij + shift
            if compute_posteriors:
                bwdlattice = _hmmc.backward_scaling(self.startprob_, self.transmat_, frameprob, scaling_factors)
                sub_posteriors.append(self._compute_posteriors_scaling(fwdlattice, bwdlattice))
        return log_prob, np.concatenate(sub_posteriors)

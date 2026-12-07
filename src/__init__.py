"""Localized conformal prediction for scalar responses."""

import numpy as np


def _features(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or 0 in x.shape or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite feature matrix.")
    return x


def _vector(values, n):
    values = np.asarray(values, dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("Supply one finite response or prediction per row.")
    return values


class GaussianRLCP:
    """Calibrate with predictions from a fixed, separately trained model."""

    def __init__(self, x_cal, y_cal, pred_cal, *, bandwidth):
        x = _features(x_cal)
        if not np.isscalar(bandwidth) or not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive.")
        y = _vector(y_cal, len(x))
        pred = _vector(pred_cal, len(x))
        residuals = np.abs(y - pred)

        order = np.argsort(residuals)
        self._x = x[order]
        self._scores = np.r_[residuals[order], np.inf]
        self._h = float(bandwidth)

    def predict_interval(self, x_test, pred_test, *, alpha=0.1, seed=None):
        """Return an (n_test, 2) array. A fixed seed reproduces a batch."""
        x = _features(x_test)
        pred = _vector(pred_test, len(x))
        if x.shape[1] != self._x.shape[1] or not 0 < alpha < 1:
            raise ValueError("Check feature dimension and require 0 < alpha < 1.")
        rng = np.random.default_rng(seed)
        radii = np.empty(len(x))
        for i, point in enumerate(x):
            noise = rng.standard_normal(x.shape[1])
            # Center = point + h * noise. Work in units of bandwidth.
            with np.errstate(over="ignore"):
                offsets = (self._x - point) / self._h - noise
                log_cal = -0.5 * np.einsum("ij,ij->i", offsets, offsets)
            log_test = -0.5 * np.dot(noise, noise)
            log_weights = np.r_[log_cal, log_test]
            weights = np.exp(log_weights - log_weights.max())

            # The last weight belongs to the test score at +inf.
            cumulative = np.cumsum(weights)
            cutoff = (1 - alpha) * cumulative[-1]
            k = np.searchsorted(cumulative, cutoff)
            radii[i] = self._scores[k]
        return np.column_stack((pred - radii, pred + radii))


class SmoothedRLCP:
    """Hore–Barber smoothed RLCP with Gaussian or uniform-ball localization."""

    def __init__(self, x_cal, scores_cal, *, bandwidth, kernel="gaussian"):
        x = _features(x_cal)
        scores = _vector(scores_cal, len(x))
        if not np.isscalar(bandwidth) or not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive.")
        if kernel not in ("gaussian", "box"):
            raise ValueError("kernel must be 'gaussian' or 'box'.")
        order = np.argsort(scores, kind="stable")
        self._x = x[order]
        self._scores, self._starts = np.unique(scores[order], return_index=True)
        self._h = bandwidth
        self._kernel = kernel

    def thresholds(self, x_test, *, alpha=0.1, seed=None, centers=None, uniforms=None):
        """Return score cutoffs and a Boolean mask for closed endpoints.

        Optional centers and uniforms let independent implementations share
        identical random draws. A cutoff of -inf means an empty set.
        """
        x = _features(x_test)
        n, d = x.shape
        if d != self._x.shape[1] or not 0 < alpha < 1:
            raise ValueError("Check feature dimensions and require 0 < alpha < 1.")
        rng = np.random.default_rng(seed)
        if centers is None:
            noise = rng.standard_normal(x.shape)
            if self._kernel == "box":
                lengths = np.linalg.norm(noise, axis=1)
                radii = rng.random(n) ** (1 / d)
                noise *= (radii / lengths)[:, None]
            centers = x + self._h * noise
        centers = _features(centers)
        if centers.shape != x.shape:
            raise ValueError("Provide one center per test point.")
        uniforms = rng.random(n) if uniforms is None else _vector(uniforms, n)
        if np.any((uniforms < 0) | (uniforms > 1)):
            raise ValueError("Smoothing uniforms must lie in [0, 1].")

        cutoffs = np.full(n, -np.inf)
        closed = np.zeros(n, dtype=bool)
        for i, (point, center, u) in enumerate(zip(x, centers, uniforms)):
            # Compute calibration and test weights around the same center.
            with np.errstate(over="ignore"):
                offsets = (self._x - center) / self._h
                cal_squared = np.einsum("ij,ij->i", offsets, offsets)
                test_offset = (point - center) / self._h
                test_squared = np.sum(test_offset ** 2)
                squared = np.r_[cal_squared, test_squared]
            if self._kernel == "box":
                weights = (squared <= 1).astype(float)
            else:
                if not np.isfinite(squared).any():
                    raise ValueError("All distances overflowed. Rescale the features.")
                weights = np.exp(-0.5 * (squared - squared.min()))
            total = weights.sum()
            if total == 0:
                raise ValueError("Each supplied center needs positive kernel mass.")

            # Combine ties, then accumulate probability from largest score down.
            masses = np.add.reduceat(weights[:-1], self._starts) / total
            self_mass = weights[-1] / total
            tail = np.r_[np.cumsum(masses[::-1])[::-1], 0.0]
            accepted = np.flatnonzero(tail + u * self_mass > alpha)
            if accepted.size == 0:
                continue  # Empty set: cutoff stays at -inf.

            k = accepted[-1]
            if k == len(self._scores):
                cutoffs[i] = np.inf
                continue

            cutoffs[i] = self._scores[k]
            # At equality, the smoothing draw also multiplies the tied mass.
            p_at_cutoff = tail[k + 1] + u * (masses[k] + self_mass)
            closed[i] = p_at_cutoff > alpha
        return cutoffs, closed

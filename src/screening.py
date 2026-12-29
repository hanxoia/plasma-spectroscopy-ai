"""Ridge predictions with an input-only spectrum review flag."""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from .models import Regressor, out_of_fold
from .spectra import condition_keys, folds, validate

PERCENTILES = (80, 90, 95, 99)


class SpectralDistance:
    """Regularized Mahalanobis distance, fitted without temperature labels."""

    def fit(self, x):
        validate(x)
        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        covariance = z.T @ z / len(x)
        # A fixed floor keeps the metric defined even for constant channels.
        precision = np.linalg.inv(covariance + .01 * np.eye(z.shape[1]))
        self.center = scaler.mean_
        self.scale = scaler.scale_
        self.precision = precision / np.outer(scaler.scale_, scaler.scale_)
        return self

    def max_z(self, x):
        validate(x)
        return np.abs((x - self.center) / self.scale).max(axis=1)

    def score(self, x):
        validate(x)
        delta = x - self.center
        squared = np.sum((delta @ self.precision) * delta, axis=1)
        return np.sqrt(np.maximum(squared, 0))


@dataclass(frozen=True)
class Screened:
    prediction: np.ndarray
    distance: np.ndarray
    outside: np.ndarray
    review: np.ndarray


class GuardedRidge:
    """Fit thresholds using only spectra from held-out operating conditions."""

    def fit(self, train):
        x, y = train[:, :51], train[:, 53:55]
        distance = np.empty(len(x))
        splits = list(folds(train))
        for fit, valid in splits:
            distance[valid] = SpectralDistance().fit(x[fit]).score(x[valid])
        self.oof = out_of_fold("ridge", x, y, splits)
        errors = np.abs(self.oof - y)
        self.half_width = np.quantile(errors, .90, axis=0, method="inverted_cdf")
        self.limits = {f"p{p}": float(np.percentile(distance, p, method="inverted_cdf"))
                       for p in PERCENTILES}
        self.metric = SpectralDistance().fit(x)
        self.ridge = Regressor("ridge").fit(x, y)
        self.low, self.high = x.min(axis=0), x.max(axis=0)
        return self

    def predict(self, x, policy="p90"):
        distance = self.metric.score(x)
        outside = ((x < self.low - 1e-9) | (x > self.high + 1e-9)).sum(axis=1)
        return Screened(self.ridge.predict(x), distance, outside, distance > self.limits[policy])


def batch_keep(scores, mask):
    """Review floor(n/5) rows in each batch, preserving source order for ties."""
    indices = np.flatnonzero(mask)
    ranked = indices[np.argsort(-scores[indices], kind="stable")]
    keep = mask.copy()
    keep[ranked[:len(indices) // 5]] = False
    return keep


def evaluate_screen(guard, train, external):
    """External risk/retention by policy. No refitting or test-derived thresholds."""
    known = set(map(tuple, condition_keys(train)))
    rows = []
    for dataset, (table, _) in external.items():
        x = table[:, :51]
        result = guard.predict(x)
        max_z = guard.metric.max_z(x)
        all_rows = np.ones(len(table), dtype=bool)
        subsets = {dataset: all_rows}
        if dataset == "test":
            seen = np.array([tuple(row) in known for row in condition_keys(table)])
            subsets.update(test_seen=seen, test_unseen=~seen)
        policies = {"all": all_rows, "range": result.outside == 0}
        policies.update({key: result.distance <= value for key, value in guard.limits.items()})
        error = np.abs(result.prediction - table[:, 53:55])
        for subset, mask in subsets.items():
            policies["batch_joint"] = batch_keep(result.distance, mask)
            policies["batch_max"] = batch_keep(max_z, mask)
            for policy, accept in policies.items():
                keep = mask & accept
                n, kept = int(mask.sum()), int(keep.sum())
                row = dict(dataset=subset, policy=policy, limit=guard.limits.get(policy),
                           n=n, kept=kept, kept_pct=100 * kept / n if n else None)
                for i, target in enumerate(("rot", "vib")):
                    residual = error[keep, i]
                    width = guard.half_width[i]
                    row[f"{target}_mae_K"] = float(residual.mean()) if kept else None
                    row[f"{target}_half_width_K"] = float(width)
                    row[f"{target}_coverage_pct"] = (
                        float(100 * (residual <= width).mean()) if kept else None
                    )
                rows.append(row)
    return rows

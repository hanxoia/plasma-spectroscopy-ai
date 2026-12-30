"""Screening at matched review capacity and grouped spectral diagnostics."""

import numpy as np


def review_counts(scores, errors, bands, n_review):
    """Score the outcome of reviewing the first n rows in descending score order."""
    if (not 0 <= n_review < len(scores) or errors.shape != (len(scores), 2)
            or not np.isfinite(scores).all() or not np.isfinite(errors).all()):
        raise ValueError("Need finite scores, two absolute errors and an accepted row")
    sent = np.zeros(len(scores), bool)
    sent[np.argsort(-np.asarray(scores, float), kind="stable")[:n_review]] = True
    outside = (errors > bands).any(axis=1)
    kept = errors[~sent].mean(0)
    return dict(n=len(scores), sent=int(sent.sum()), caught=int(sum(sent & outside)),
                missed=int(sum(~sent & outside)), extra=int(sum(sent & ~outside)),
                kept_rot=kept[0], kept_vib=kept[1],
                kept_risk=outside[~sent].mean())


def features(x, kind):
    """Channel order is known. Exact wavelengths and response curves are not."""
    if kind == "raw":
        return x
    blocks = x.reshape(len(x), 3, 17)
    sums = blocks.sum(axis=2)
    # Signed data stay finite, including a near-zero reference block.
    bands = np.column_stack([sums, blocks.max(axis=2), sums[:, [0, 2]] /
                             np.maximum(abs(sums[:, 1:2]), 1e-6)])
    if kind == "bands":
        return bands
    if kind == "shape":
        return np.column_stack([x, np.diff(x, axis=1), bands])
    raise ValueError(kind)


def fit_features(train, kind):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sklearn.compose import TransformedTargetRegressor

    model = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), Ridge(alpha=10, solver="svd")),
        transformer=StandardScaler())
    model.fit(features(train[:, :51], kind), train[:, 53:55])
    return lambda x: model.predict(features(x, kind))


def group_predictions(train):
    """Hold out each complete operating condition in turn."""
    from .spectra import conditions
    groups = conditions(train)
    if len(np.unique(groups)) < 2:
        raise ValueError("Need at least two groups")
    predictions = {key: np.full((len(train), 2), np.nan) for key in ("raw", "shape", "bands")}
    for group in np.unique(groups):
        valid = groups == group
        for kind, pred in predictions.items():
            pred[valid] = fit_features(train[~valid], kind)(train[valid, :51])
    return predictions


def scaled_error(prediction, truth, scale, decimals=None):
    """Round only the optional ranker's training target, never the evaluation."""
    target = np.max(abs(prediction - truth) / scale, axis=1)
    return target if decimals is None else np.round(target, decimals)


def risk_scores(train, guard=None, *, decimals=None):
    """Fit a risk ranking from grouped out-of-fold errors. Test labels are absent."""
    from sklearn.ensemble import ExtraTreesRegressor
    from .screening import GuardedRidge
    from .spectra import folds, validate

    guard = guard or GuardedRidge().fit(train)
    scale = np.maximum(guard.half_width, 1e-8)
    target = scaled_error(guard.oof, train[:, 53:55], scale, decimals)
    risk = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=8, random_state=42,
                               n_jobs=1).fit(train[:, :51], target)
    ensemble = [fit_features(train[tr], "raw") for tr, _ in folds(train)]

    def score(x):
        validate(x)
        spread = np.std([member(x) for member in ensemble], axis=0)
        return dict(distance=guard.metric.score(x), max_z=guard.metric.max_z(x),
                    ensemble=(spread / scale).max(1), learned=risk.predict(x))
    return score


def challenges(x):
    """Synthetic changes relative to the normalized peak. Replicate edge samples."""
    from scipy.ndimage import gaussian_filter1d

    def normalize(data):
        peak = data.max(1, keepdims=True)
        if (peak <= 0).any():
            raise ValueError("Perturbation removed the entire signal")
        return data / peak
    return dict(clean=x.copy(), shift=normalize(np.column_stack([x[:, 0], x[:, :-1]])),
                blur=normalize(gaussian_filter1d(x, 1., axis=1, mode="nearest")),
                noise=normalize(x + np.random.default_rng(41).normal(0, .01, x.shape)),
                drift=normalize(x + np.linspace(0, .05, 51)))


def benchmark(train, external):
    from .screening import GuardedRidge
    from .spectra import condition_keys, conditions

    guard = GuardedRidge().fit(train)
    score = risk_scores(train, guard)
    grouped = group_predictions(train)
    groups = conditions(train)
    known = set(map(tuple, condition_keys(train)))
    by_group, risk, stress, occlusion, screening, features_mae = [], [], [], [], [], []
    for method, pred in grouped.items():
        for group in np.unique(groups):
            mask = groups == group
            rot, vib = abs(pred[mask] - train[mask, 53:55]).mean(0)
            by_group.append(dict(model=method, group=int(group), n=int(sum(mask)), rot=rot, vib=vib))
        errors = abs(pred - train[:, 53:55])
        macro = np.array([[row["rot"], row["vib"]] for row in by_group
                          if row["model"] == method]).mean(0)
        features_mae.append(dict(model=method, split="groups", rot=macro[0], vib=macro[1]))
        features_mae.append(dict(model=method, split="pooled",
                                 rot=errors[:, 0].mean(), vib=errors[:, 1].mean()))
    fitted = {kind: fit_features(train, kind) for kind in grouped if kind != "raw"}
    fitted = {"raw": guard.ridge.predict, **fitted}
    weights, _ = guard.ridge.coefficients()
    for name, table in external.items():
        x, y = table[:, :51], table[:, 53:55]
        result = guard.predict(x)
        error = abs(result.prediction - y)
        scores = score(x)
        for method, values in scores.items():
            for budget in (0, 10, 20, 30, 40, 50):
                metrics = review_counts(values, error, guard.half_width, len(x) * budget // 100)
                risk.append(dict(split=name, method=method, budget=budget, **metrics))
        masks = {"all": np.ones(len(x), dtype=bool)}
        if name == "test":
            seen = np.array([tuple(row) in known for row in condition_keys(table)])
            masks.update(seen=seen, unseen=~seen)
        for subset, mask in masks.items():
            if not mask.any():
                continue
            event = (error[mask] > guard.half_width).any(1)
            flag = result.review[mask]
            screening.append(dict(split=name, subset=subset, n=int(sum(mask)),
                                  groups=len(np.unique(conditions(table[mask]))),
                                  sent=int(sum(flag)), caught=int(sum(event & flag)),
                                  missed=int(sum(event & ~flag)), extra=int(sum(~event & flag))))
        for change, q in challenges(x).items():
            for method, fit in fitted.items():
                rot, vib = abs(fit(q) - y).mean(0)
                stress.append(dict(split=name, change=change, model=method, rot=rot, vib=vib))
                if change == "clean":
                    features_mae.append(dict(model=method, split=name, rot=rot, vib=vib))
        for start in range(0, 51, 3):
            # Replace a block in normalized feature space. Do not rescale other channels.
            block = slice(start, start+3)
            correction = (train[:, block].mean(0) - x[:, block]) @ weights[:, block].T
            delta = abs(result.prediction + correction - y) - error
            occlusion.append(dict(split=name, channels=f"ch{start+1:02d}–{start+3:02d}",
                                  rot=delta[:, 0].mean(), vib=delta[:, 1].mean()))
    return dict(risk=risk, stress=stress, occlusion=occlusion,
                screening=screening, by_group=by_group, features=features_mae)


def tables():
    from .spectra import training, evaluation
    from threadpoolctl import threadpool_limits

    train, _ = training()
    external = {name: evaluation(train, name)[0] for name in ("test", "distance", "oxygen")}
    with threadpool_limits(limits=1):
        return benchmark(train, external)


if __name__ == "__main__":
    from .export import run
    run(tables)

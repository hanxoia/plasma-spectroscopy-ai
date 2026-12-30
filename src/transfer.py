"""A separate nitrogen admixture task and a grouped two-temperature audit."""
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def source_table():
    return np.loadtxt(Path(__file__).parents[1]/"data/cost.csv", dtype=str, delimiter=",", skiprows=1)


def cost():
    rows = source_table()
    x = rows[:, 6:].astype(float)
    return x, rows[:, 1].astype(float), rows[:, 2].astype(float), rows[:, 0]


def folds(y, power, sweep):
    train = sweep == "Admixture"
    for level in np.unique(y[train]):
        yield "same", train & (y != level), train & (y == level)
    for w in np.unique(power[~train]):
        if w != .75:
            yield f"{w:.2f}", train, ~train & (power == w)


def benchmark(x, y, power, sweep, areas):
    if np.any(x <= 0) or np.any(areas <= 0):
        raise ValueError("Log contrast requires positive intensities and areas")
    ratio = areas[:, :1] / areas[:, 1:2]
    centered = np.log(x) - np.log(x).mean(axis=1, keepdims=True)
    features = dict(mean=None, raw=x, peak=x / x.max(axis=1, keepdims=True),
                    ratio=ratio, areas=areas, contrast=centered,
                    joint=np.column_stack([centered, np.log(ratio)]))
    rows = []
    for name, tr, te in folds(y, power, sweep):
        for method, z in features.items():
            if z is None:
                pred = np.repeat(y[tr].mean(), te.sum())
            else:
                fit = make_pipeline(StandardScaler(), Ridge(alpha=10., solver="svd"))
                pred = fit.fit(z[tr], y[tr]).predict(z[te])
            for j, value in zip(np.flatnonzero(te), pred):
                rows.append(dict(index=j, method=method, split=name, pred=value,
                                 target=y[j], error=abs(value-y[j])))
    return rows


def allocate(scores, groups):
    """Proportional allocation in fifths with largest remainders, stable ties."""
    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    quotas = counts // 5
    remain = len(scores)//5 - quotas.sum()
    order = np.argsort(-(counts % 5), kind="stable")
    quotas[order[:remain]] += 1
    sent = np.zeros(len(groups), dtype=bool)
    for g, q in zip(unique, quotas):
        ids = np.flatnonzero(groups == g)
        sent[ids[np.argsort(-scores[ids], kind="stable")[:q]]] = True
    return sent


def temperature_audit():
    from .spectra import training, evaluation, conditions
    from .screening import GuardedRidge
    from .study import risk_scores
    train, _ = training()
    guard = GuardedRidge().fit(train)
    # Tree split ties can amplify last-bit differences between BLAS kernels.
    score = risk_scores(train, guard, decimals=6)
    rows = []
    for split in ("test", "distance", "oxygen"):
        table, _ = evaluation(train, split)
        x = table[:, :51]
        error = abs(guard.predict(x).prediction - table[:, 53:55])
        event = (error > guard.half_width).any(axis=1)
        for method, values in score(x).items():
            for rule in ("pooled", "proportional"):
                groups = conditions(table) if rule == "proportional" else np.zeros(len(x))
                sent = allocate(values, groups)
                rot, vib = error[~sent].mean(0)
                rows.append(dict(split=split, rule=rule, method=method, sent=int(sent.sum()),
                                 caught=int((event & sent).sum()), missed=int((event & ~sent).sum()),
                                 kept_rot=rot, kept_vib=vib))
    return rows


def tables():
    from threadpoolctl import threadpool_limits
    rows = benchmark(*cost(), source_table()[:, 4:6].astype(float))
    summary = []
    for method in sorted({r["method"] for r in rows}):
        for split in ("same", "shift", "0.25", "0.50", "1.00", "1.25"):
            selected = [r for r in rows if r["method"] == method and
                        (r["split"] != "same" if split == "shift" else r["split"] == split)]
            errors = [r["error"] for r in selected]
            summary.append(dict(method=method, split=split, n=len(selected),
                                mae=np.mean(errors), p90=np.quantile(errors, .9),
                                worst=max(errors)))
    with threadpool_limits(limits=1):
        return dict(summary=summary, estimates=rows, review=temperature_audit())


if __name__ == "__main__":
    from .export import transfer
    transfer(tables, ('estimates',))

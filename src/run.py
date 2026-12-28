"""Run grouped development and, with --holdout, fixed external tests."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from .models import MODELS, Regressor, out_of_fold
from .screening import GuardedRidge, evaluate_screen
from .spectra import DATA, conditions, evaluation, folds, training

TARGETS = ("rot", "vib")


def metrics(y, pred):
    diff = np.asarray(pred) - np.asarray(y)
    if pred.shape != y.shape or y.ndim != 1 or not len(y) or not np.isfinite(diff).all():
        raise ValueError("Expected matched finite vectors")
    return {
        "n": len(y), "mae": np.mean(abs(diff)), "rmse": np.mean(diff**2)**0.5,
        "p95": np.quantile(abs(diff), .95), "max": max(abs(diff)),
        "bias": diff.mean(), "r2": r2_score(y, pred),
    }


def results_for(name, train, external, splits, guard=None):
    x, y = train[:, :51], train[:, 53:55]
    dev = guard.oof if guard is not None else out_of_fold(name, x, y, splits)
    results = {"dev": dev}
    if not external:
        return results, None
    model = guard.ridge if guard is not None else Regressor(name).fit(x, y)
    for key, (table, _) in external.items():
        results[key] = model.predict(table[:, :51])
    return results, model


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(folder=DATA, out=Path("build"), holdout=False):
    out.mkdir(exist_ok=True, parents=True)
    train, source_ids = training(folder)
    splits = list(folds(train))
    external = {}
    guard = None
    if holdout:
        with threadpool_limits(limits=1):
            guard = GuardedRidge().fit(train)
        for key in ("test", "distance", "oxygen"):
            external[key] = evaluation(train, key, folder)
    samples = {"dev": (train, source_ids), **external}
    audit = {"n_train": len(train), "conditions": len(np.unique(conditions(train))),
             "evaluation_sizes": {s: len(t) for s, (t, _) in samples.items()},
             "validation_rows": [len(v) for _, v in splits]}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    per_row, scores, diagnostics = [], [], []
    predictions = {}
    with threadpool_limits(limits=1):
        for name in MODELS:
            print(f"Fitting {name}", flush=True)
            preds, _ = results_for(name, train, external, splits,
                                   guard if name == "ridge" else None)
            predictions[name] = preds
            for dataset, pred in preds.items():
                table, indices = samples[dataset]
                for col, target in enumerate(TARGETS):
                    y = table[:, col + 53]
                    score = metrics(y, pred[:, col])
                    scores.append(dict(dataset=dataset, model=name, target=target, **score))
                    worst = np.argmax(abs(y - pred[:, col]))
                    diagnostics.append(dict(dataset=dataset, model=name, target=target,
                                            source_row=indices[worst], abs_error_K=score["max"]))
                    for i, row_id in enumerate(indices):
                        per_row.append(dict(dataset=dataset, model=name, target=target,
                                            source_row=row_id, fit_K=y[i], pred_K=pred[i, col],
                                            abs_error_K=abs(pred[i, col] - y[i])))
    save(out / "predictions.csv", per_row)
    save(out / "metrics.csv", scores)
    save(out / "worst.csv", diagnostics)
    if holdout:
        from .report import report
        reviews = evaluate_screen(guard, train, external)
        save(out / "screening.csv", reviews)
        report(out, train, samples, predictions, scores, guard, reviews)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("build/release" if args.holdout else "build/dev")
    for row in run(args.data, out, args.holdout):
        print("{dataset:10} {model:7} {target:4}  MAE {mae:8.3f} K".format(**row))

"""Self-contained tests with generated spectra. No download required."""

import csv
import json

import numpy as np
import pytest

from src import predict, run, spectra
from src.fetch import verify
from src.models import MODELS, Regressor
from src.spectra import folds, unique_indices, unseen_indices, validate


def example(n=65, seed=21):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.1, .9, (n, 56))
    a[:, 43] = 1
    a[:, 51] = np.arange(n) % 5
    a[:, 52] = 1.5
    a[:, 53] = 300 + 100 * a[:, 6]
    a[:, 54] = 2600 + 500 * a[:, 26]
    a[:, 55] = 0
    return a


def test_integrity_fails_on_changed_file():
    with pytest.raises(ValueError, match="SHA-256"):
        verify(b"changed", "train")


def test_spectrum_identity_ignores_conditions_and_temperature():
    a = example()
    b = a.copy()
    b[:, 51:] += 10
    both = np.vstack([a, b])
    np.testing.assert_array_equal(unique_indices(both), np.arange(len(a)))
    assert len(unseen_indices(a, b)) == 0
    with pytest.raises(RuntimeError, match="Spectrum leakage"):
        a[0, :51] = a[1, :51]
        list(folds(a))


def test_complete_grouped_out_of_fold_coverage():
    a = example()
    rows = []
    for train, val in folds(a):
        assert not set(a[train, 51]) & set(a[val, 51])
        rows.extend(val)
    assert sorted(rows) == list(range(len(a)))


@pytest.mark.parametrize("x", [np.zeros((3, 51)), np.ones((2, 52)),
                               np.full((1, 51), np.nan), np.ones((0, 51))])
def test_input_contract(x):
    with pytest.raises(ValueError):
        validate(x)


def test_signed_errors():
    result = run.metrics(np.array([2., 4.]), np.array([5., 0.]))
    assert result["mae"] == 3.5
    assert result["bias"] == -.5
    assert result["rmse"] == pytest.approx(np.sqrt(12.5))
    assert result["max"] == 4
    assert result["r2"] < 0
    with pytest.raises(ValueError):
        run.metrics(np.ones(3), np.ones((3, 1)))


@pytest.mark.parametrize("model", MODELS)
def test_training_local_scales_and_shape(model):
    a = example()
    fit = Regressor(model).fit(a[:, :51], a[:, 53:55])
    test = example(8, seed=112)
    pred = fit.predict(test[:, :51])
    assert pred.shape == (8, 2)
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(fit.inputs.mean_, a[:, :51].mean(axis=0))
    if model == "mean":
        np.testing.assert_allclose(pred[0], a[:, 53:55].mean(axis=0))
    if model == "ridge":
        weights, intercept = fit.coefficients()
        np.testing.assert_allclose(pred, test[:, :51] @ weights.T + intercept, atol=1e-8)


def test_external_input_and_no_overwrite(tmp_path, monkeypatch):
    a = example()
    monkeypatch.setattr(predict, "training", lambda folder: (a, None))
    src, dest = tmp_path / "new.csv", tmp_path / "out.csv"
    np.savetxt(src, example(3, seed=8)[:, :51], delimiter=",")
    args = ["--input", str(src), "--out", str(dest)]
    predict.main(args)
    with dest.open() as file:
        assert len(list(csv.DictReader(file))) == 3
    with pytest.raises(SystemExit):
        predict.main(args)


def test_run_boundaries_and_dashboard(tmp_path, monkeypatch):
    a = example()
    monkeypatch.setattr(run, "training", lambda folder: (a, np.arange(len(a)) + 1))
    monkeypatch.setattr("src.models.EPOCHS", 1)

    seen = []

    def external(train, name, folder):
        seen.append(name)
        return example(20, seed=42 + len(seen)), np.arange(20) + 1

    monkeypatch.setattr(run, "evaluation", external)
    run.run(out=tmp_path / "dev")
    assert not seen
    assert not (tmp_path / "dev" / "screening.csv").exists()
    out = tmp_path / "full"
    scores = run.run(out=out, holdout=True)
    assert seen == ["test", "distance", "oxygen"]
    assert len(scores) == 4 * 5 * 2
    html = (out / "index.html").read_text(encoding="utf8")
    payload = json.loads(html.split('id="payload">')[1].split("</script>")[0])
    assert sum(payload["metrics"]["test"]["cnn"]["rot"]["hist"]) == 20
    assert len(payload["weights"][0]) == 51
    assert "predictions.csv" not in html
    assert (out / "comparison.png").stat().st_size > 10000
    assert (out / "screening.png").stat().st_size > 10000
    with (out / "screening.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 * 8
    guard = payload["screen"]
    assert len(guard["rows"]) == len(rows)
    assert all(r["n"] == 0 for r in guard["rows"] if r["dataset"] == "test_unseen")
    # Independently replay the published quadratic form on new spectra.
    test = example(20, seed=43)
    delta = test[:, :51] - np.array(guard["center"])
    scores = np.sqrt(np.einsum("ij,jk,ik->i", delta, guard["precision"], delta))
    row = next(r for r in rows if r["dataset"] == "test" and r["policy"] == "p90")
    assert int(row["kept"]) == (scores <= guard["limits"]["p90"]).sum()

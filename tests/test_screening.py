"""Operating-condition and spectral-shape checks using tiny known examples."""

import numpy as np
import pytest

from src.screening import GuardedRidge


def paired_spectra():
    """Two channels always move together. Each group has the same spectral mean."""
    table = np.zeros((10, 56))
    for i in range(5):
        for j in (0, 1):
            row = table[2 * i + j]
            row[:2] = 0.5 + (2 * j - 1) * (i + 1) / 16
            row[43] = 1
            row[51] = i
            row[53:55] = [300 + 10 * i, 1800 + 100 * i]
    return table


def test_joint_shape_flags_a_spectrum_inside_every_single_channel_range():
    train = paired_spectra()
    probe = train[[0, 0], :51].copy()
    probe[1, 1] = train[1, 1]
    check = GuardedRidge().fit(train).predict(probe)
    assert check.outside.tolist() == [0, 0]
    assert check.review.tolist() == [False, True]


def test_error_bands_come_from_held_out_groups_not_in_sample_residuals():
    train = paired_spectra()
    guard = GuardedRidge().fit(train)
    # On the first group, the other four groups predict (325, 2050).
    # The last group has the opposite residual. Both lie above the middle six.
    np.testing.assert_allclose(guard.half_width, [25, 250], atol=1e-10)
    np.testing.assert_allclose(guard.predict(train[:1, :51]).prediction, [[320, 2000]])


def test_review_report_retains_denominators_and_blank_empty_subset_metrics():
    from src.screening import evaluate_screen

    train = paired_spectra()
    guard = GuardedRidge().fit(train)
    test = train[[0, 0]].copy()
    test[1, 1] = train[1, 1]   # Off the training line, but inside both ranges.
    test[0, 53:55] = [330, 2010]
    test[1, 53:55] = [410, 2490]
    test[1, 51] = 100
    rows = evaluate_screen(guard, train, {"test": (test, None)})
    metrics = {(r["dataset"], r["policy"]): r for r in rows}
    assert metrics["test", "all"]["rot_mae_K"] == pytest.approx(50)
    assert metrics["test", "range"]["rot_coverage_pct"] == 50
    kept = metrics["test", "p90"]
    assert (kept["n"], kept["kept"]) == (2, 1)
    assert kept["vib_mae_K"] == pytest.approx(10)
    assert kept["rot_coverage_pct"] == 100
    assert metrics["test_seen", "all"]["n"] == 1
    empty = metrics["test_unseen", "p90"]
    assert empty["kept"] == 0 and empty["n"] == 1
    assert empty["rot_mae_K"] is None and empty["vib_coverage_pct"] is None
    for current, following in zip(["p80", "p90", "p95"], ["p90", "p95", "p99"]):
        assert metrics["test", current]["limit"] <= metrics["test", following]["limit"]


def test_batch_comparison_reviews_equal_counts_and_cannot_see_test_labels():
    from src.screening import evaluate_screen

    train = paired_spectra()
    guard = GuardedRidge().fit(train)
    test = train[[0, 1, 2, 3, 9]].copy()
    test[0, 1] = train[1, 1]  # Small component deviations but an unusual combination.
    test[:, 53:55] = [320, 2000]
    test[0, 53] = 720
    for shifted in (0, 10000):
        test[0, 53] += shifted
        rows = evaluate_screen(guard, train, {"distance": (test, None)})
        by_policy = {r["policy"]: r for r in rows}
        joint, single = by_policy["batch_joint"], by_policy["batch_max"]
        assert joint["kept"] == single["kept"] == 4
        assert joint["rot_mae_K"] == pytest.approx(0)
        assert single["rot_mae_K"] == pytest.approx(100 + shifted / 4)


def test_prediction_csv_has_review_decision_and_explicit_temperature_bands(tmp_path, monkeypatch):
    import csv
    from src import predict

    train = paired_spectra()
    probe = train[[0, 0], :51].copy()
    probe[1, 1] = train[1, 1]
    monkeypatch.setattr(predict, "training", lambda folder: (train, None))
    src, dest = tmp_path / "x.csv", tmp_path / "screened.csv"
    np.savetxt(src, probe, delimiter=",")
    args = ["--input", str(src), "--out", str(dest), "--screen", "90"]
    with pytest.raises(SystemExit):
        predict.main(args + ["--model", "forest"])
    predict.main(args)
    with dest.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["decision"] for r in rows] == ["keep", "review"]
    assert float(rows[0]["Trot_low_K"]) == pytest.approx(295)
    assert float(rows[1]["Tvib_high_K"]) == pytest.approx(2250)
    assert float(rows[1]["distance"]) > float(rows[1]["limit"])
    with pytest.raises(SystemExit):
        predict.main(args)

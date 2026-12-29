import numpy as np
import pytest
from src.study import review_counts


def test_equal_budget_flags_are_chosen_before_labels_are_compared():
    # Review just the high-score rows, including the earlier one of two ties.
    scores = np.array([1, 8, 8, 9])
    errors = np.array([[10, 0], [0, 1], [1, 0], [0, 9]])
    rates = review_counts(scores, errors, [5, 5], 2)
    assert (rates["sent"], rates["caught"], rates["missed"], rates["extra"]) == (2, 1, 1, 1)
    assert rates["kept_rot"] == 5.5
    with pytest.raises(ValueError):
        review_counts(scores, errors, [5, 5], 4)


def test_every_condition_is_predicted_once_with_no_access_to_its_labels():
    from src.study import group_predictions
    data = np.zeros((30, 56))
    data[:, :51] = np.random.default_rng(7).uniform(size=(30, 51))
    data[:, :51] /= data[:, :51].max(1, keepdims=True)
    data[:, 51] = np.arange(30) // 5
    data[:, 53:55] = 100 + np.arange(30)[:, None]
    reference = group_predictions(data)
    data[:5, 53:55] += 400
    again = group_predictions(data)
    assert set(reference) == {"raw", "shape", "bands"}
    for method, values in reference.items():
        assert np.isfinite(values).all() and values.shape == (30, 2)
        np.testing.assert_allclose(again[method][:5], values[:5])


def test_uncertainty_and_review_order_require_only_unlabelled_queries():
    from src.study import risk_scores
    train = np.random.default_rng(0).uniform(size=(36, 56))
    train[:, :51] /= train[:, :51].max(1, keepdims=True)
    train[:, 51] = np.arange(36) // 6
    train[:, 52] = train[:, 55] = 1
    train[:, 53:55] = 100 + train[:, 53:55] * 100
    score = risk_scores(train)
    x = train[:4, :51]
    values = score(x)
    assert set(values) == {"distance", "max_z", "ensemble", "learned"}
    for key in values:
        assert values[key].shape == (4,)
        np.testing.assert_allclose(values[key][::-1], score(x[::-1])[key], atol=1e-8)


def test_spectral_challenges_preserve_shape_and_peak_and_do_not_edit_source():
    from src.study import challenges
    x = np.zeros((2, 51))
    x[:, 10] = 1.
    changed = challenges(x)
    assert changed["shift"][:, 11].min() == 1.
    assert x[:, 10].min() == 1.
    for query in changed.values():
        np.testing.assert_allclose(query.max(1), 1.)
        assert query.shape == x.shape


def test_synthetic_experiment_counts_every_spectrum_at_every_budget():
    from src.study import benchmark
    raw = np.random.default_rng(0).uniform(size=(70, 56))
    raw[:, :51] /= raw[:, :51].max(1, keepdims=True)
    raw[:, 51] = np.arange(70) // 10
    raw[:, 52] = raw[:, 55] = 1
    data = benchmark(raw[:60], {"test": raw[60:]})
    assert len(data["occlusion"]) == 17
    assert len(data["by_group"]) == 6 * 3
    assert {row["sent"] for row in data["risk"] if row["budget"] == 20} == {2}
    assert all(row["n"] == 10 for row in data["risk"])


def test_offline_export_matches_the_numeric_record(tmp_path):
    import csv
    from src.export import publish
    publish({"sample": [{"trial": 4, "value": 0.125}]}, tmp_path)
    with (tmp_path / "sample.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"trial": "4", "value": "0.125"}]
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"value":0.125' in html and "@@TABLES@@" not in html

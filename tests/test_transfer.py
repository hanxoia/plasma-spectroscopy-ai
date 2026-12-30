import numpy as np
import pytest
from src.prepare_cost import rebin


def test_grid_sums_keep_both_edges_and_preserve_constant_spectra():
    wave = np.linspace(365, 385, 511)
    np.testing.assert_allclose(rebin(wave, np.ones_like(wave)*7), np.full(51, 7.))
    with pytest.raises(ValueError):
        rebin(wave[:200], np.ones(200))


def test_cross_power_excludes_overlap_and_has_no_replicate_leakage():
    from src.transfer import cost, folds
    x, y, power, sweep = cost()
    assert len(x) == 129 and x.shape[1] == 51
    assert len(np.unique(x, axis=0)) == 129
    seen = 0
    for label, tr, te in folds(y, power, sweep):
        assert not set(zip(y[tr], power[tr])) & set(zip(y[te], power[te]))
        if label != "same":
            assert (power[tr] == .75).all() and (power[te] != .75).all()
            seen += te.sum()
    assert seen == 51


def test_shift_audit_never_uses_test_labels_as_features():
    from src.transfer import benchmark, cost, source_table
    x, y, p, s = cost()
    area = source_table()[:, 4:6].astype(float)
    old = benchmark(x, y, p, s, area)
    y[s == 'Power'] += .7
    new = benchmark(x, y, p, s, area)
    assert len(old) == 114 * 7
    np.testing.assert_allclose([r["pred"] for r in old], [r["pred"] for r in new])


def test_capacity_apportionment_conserves_39_places_for_198_spectra():
    from src.transfer import allocate
    groups = np.repeat(np.arange(14), [14]*13 + [16])
    assigned = allocate(np.arange(len(groups)), groups)
    assert assigned.sum() == 39 and assigned[-1]
    assert not assigned[0]


def test_independent_result_check_does_not_accept_broken_scores(tmp_path):
    from src.export import verify_table
    p = tmp_path / "reference.csv"
    q = tmp_path / "computed.csv"
    p.write_text("case,mae\nforward,0.10000\n")
    q.write_text("case,mae\nforward,0.1000000001\n")
    verify_table(p, q)
    for bad in ["case,mae\nforward,0.25\n", "case,mae\nreverse,0.1\n", "case,mae\n"]:
        q.write_text(bad)
        with np.testing.assert_raises(ValueError):
            verify_table(p, q)


def test_two_band_controls_separate_wavelengths_from_representation():
    from src.transfer import benchmark, cost, source_table
    x, y, power, sweep = cost()
    area = source_table()[:, 4:6].astype(float)
    def shifted(signals, name):
        return np.array([r['pred'] for r in benchmark(x, y, power, sweep, signals)
                         if r['method'] == name and r['split'] != 'same'])
    scaled = area.copy()
    scaled[sweep == "Power"] *= 2
    np.testing.assert_allclose(shifted(area, 'ratio'), shifted(scaled, 'ratio'))
    baseline = shifted(area, 'areas')
    assert len(baseline) == 51
    assert not np.allclose(baseline, shifted(scaled, 'areas'))


def test_review_training_targets_ignore_solver_noise_only_at_requested_precision():
    from src.study import scaled_error
    y = np.array([[1.0, 2.0], [1.0, 2.0]])
    pred = y + [[1.2345672, .1], [.3, 3.0000002]]
    scale = np.array([1., 2.])
    raw = scaled_error(pred, y, scale)
    np.testing.assert_allclose(raw, [1.2345672, 1.5000001], atol=1e-12, rtol=0)
    for delta in (0., 1e-10, -1e-10):
        np.testing.assert_array_equal(scaled_error(pred + delta, y, scale, 6), [1.234567, 1.5])

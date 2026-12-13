"""Synthetic invariants for the two independent single-channel pipelines."""
from collections import Counter

import numpy as np
import pytest

from src.data.dataset import load_city_array
from src.taxi.protocol import Job, Series, matrix, save


def test_explicit_channel_refuses_fallback(tmp_path):
    root = tmp_path / "dc"
    root.mkdir()
    a = np.ones((24, 2, 3))
    np.save(root / "flow.npy", a)
    np.save(root / "TaxiDC_pickup.npy", a * 2)
    with pytest.raises(FileNotFoundError):
        load_city_array("dc", tmp_path, flow_type="dropoff")
    np.save(root / "TaxiDC_dropoff.npy", a * 3)
    for flow, n in [(None, 1), ("pickup", 2), ("dropoff", 3)]:
        np.testing.assert_equal(load_city_array("dc", tmp_path, flow_type=flow), a * n)
    with pytest.raises(ValueError):
        load_city_array("dc", tmp_path, flow_type="wrong")


def test_matrix_and_dependencies():
    seen = set()
    jobs = list(matrix())
    assert Counter(j.kind for j in jobs) == dict(teacher=20, scratch=10, ft=20, kd=50, init_kd=50)
    for job in jobs:
        if job.teacher:
            assert job.teacher.key in seen
            assert job.teacher == Job(job.flow, job.seed, "teacher", job.source)
        assert job.key not in seen
        seen.add(job.key)
    assert len(seen) == 150


def test_mismatched_metadata(tmp_path, monkeypatch):
    import src.taxi.protocol as p
    monkeypatch.setattr(p, "LOG", tmp_path)
    monkeypatch.setattr(p, "WEIGHTS", tmp_path)
    monkeypatch.setattr(p, "series", lambda c, f: Series(None, None, None, None, {"city": c, "flow": f}))
    teacher = Job("dropoff", 43, "teacher", "ny")
    teacher.checkpoint.parent.mkdir(parents=True)
    teacher.checkpoint.write_bytes(b"weights")
    def write(job):
        save(teacher.record, dict(status="trained", identity=p.identity(job),
                                 sha256=p.file_hash(teacher.checkpoint)))
    for wrong in [Job("pickup", 43, "teacher", "ny"), Job("dropoff", 42, "teacher", "ny"),
                  Job("dropoff", 43, "teacher", "chi")]:
        write(wrong)
        with pytest.raises(ValueError):
            p.checked_record(teacher)
    write(teacher)
    assert p.checked_record(teacher)["status"] == "trained"
    teacher.checkpoint.write_bytes(b"other")
    with pytest.raises(ValueError):
        p.checked_record(teacher)


def test_lags_mask_and_units():
    from src.taxi.training import windows
    a = np.arange(30 * 6, dtype=np.float32).reshape(30, 2, 3)
    mask = a[0] % 2 == 0
    data = Series(a, a / 100, mask, None, {"scale": 100.})
    x, y = windows(data, 11, 25, "cpu")
    assert x.shape == (14, 6, 2, 3)
    np.testing.assert_equal(x[0].numpy(), data.norm[5:11])
    np.testing.assert_equal(x[-1].numpy(), data.norm[18:24])
    np.testing.assert_equal(y.numpy(), data.norm[11:25, mask])
    np.testing.assert_allclose(data.truth(11, 25), a[11:25, mask], rtol=1e-6)


def test_day_and_hour_outcomes_cannot_leak():
    from src.taxi.correction import daily, shifts
    from src.taxi.protocol import START, TEST
    rng = np.random.default_rng(4)
    high = np.array([True, False, True, False])
    p = rng.uniform(2, 10, (TEST + 48 - START, 4))
    y = p + 5
    args = high, TEST, TEST + 48
    original, audit = daily(p, y, *args)
    assert audit["comparisons"] == 2 * 2 * 3
    changed = y.copy()
    changed[-48:] += 50
    other, _ = daily(p, changed, *args)
    for name in original:
        np.testing.assert_array_equal(original[name][:24], other[name][:24])
    np.testing.assert_array_equal(original["P0"], p[-48:])
    np.testing.assert_array_equal(original["P4"][:, ~high], p[-48:, ~high])
    assert (original["P6"][:, ~high] != original["P4"][:, ~high]).any()
    h = original["P6"]
    truth = h + 4
    beta = {"adopted": True, "slope": .25, "n": 260}
    first, count = shifts(h, truth, high, beta)
    truth[14:] += 500
    second, _ = shifts(h, truth, high, beta)
    assert count == 2 * 20 * 2
    np.testing.assert_array_equal(first["P9"][:15], second["P9"][:15])
    np.testing.assert_allclose(first["P9"][4:24, high], h[4:24, high] + 1)
    np.testing.assert_array_equal(first["P9"][:, ~high], h[:, ~high])
    np.testing.assert_array_equal(first["P9"][24:28], h[24:28])
    assert "P9" not in shifts(h, truth, high, {"adopted": False})[0]


def test_calibration_rejects_extra_hour_and_absent_triggers():
    from src.taxi.correction import calibrate
    from src.taxi.protocol import TEST, START
    p = np.ones((TEST - START, 3))
    high = np.array([True, False, True])
    result = calibrate(p, p.copy(), high)["beta"]
    assert not result["adopted"] and result["n"] == 0 and result["slope"] is None
    with pytest.raises(ValueError):
        calibrate(np.vstack([p, p[:1]]), p, high)


def test_scores_keep_zeros_and_average_after_root():
    from src.taxi.metrics import SLICES, evaluate, paired, scores
    assert [int(x.sum()) for x in SLICES.values()] == [1440, 1032, 408]
    y = np.tile([0., 12.], (1440, 1))
    p = np.tile([2., 6.], (1440, 1))
    out = evaluate(p, y, 10, np.array([False, True]), daily=True)
    assert out["all"]["mae"] == 3
    assert out["raw_all"]["mae"] == 4
    assert out["all"]["rmse"] == pytest.approx(np.sqrt(10))
    assert out["zero"] == out["low"] == dict(mae=2., rmse=2.)
    assert out["positive"] == out["high"] == dict(mae=4., rmse=4.)
    assert out["days"].shape == (60, 2)
    np.testing.assert_equal(paired([[[1., 2.], [3., 6.]]]), [[2., 4.]])
    with pytest.raises(ValueError):
        scores(p[:, :1], y)


def test_bootstrap_shared_days_and_per_channel_roots():
    from src.taxi.metrics import bootstrap
    d = np.zeros((5, 2, 60, 2))
    d[:, 0] = [2, 4]
    d[:, 1] = [4, 16]
    r = bootstrap(d, d * 2, reps=40)
    np.testing.assert_allclose(r["delta"], [-3, 3 - 3 * np.sqrt(2)])
    assert r["verdict"] == "改善"
    d *= np.arange(60)[None, None, :, None]
    r = bootstrap(d, d, reps=20)
    assert r["low"] == r["high"] == [0., 0.]


def test_no_imputation_of_missing_seed():
    from src.taxi.metrics import by_method
    rows = [dict(flow=j.flow, seed=j.seed, method="P9", source="ny",
                 scores={"all": {"mae": 2., "rmse": 4.}})
            for j in matrix() if j.kind == "ft" and j.source == "ny"]
    complete = by_method(rows)[0]
    assert complete["scores"]["all"]["avg"]["mean"] == [2., 4.]
    assert complete["scores"]["all"]["avg"]["sd"] == [0., 0.]
    missing = by_method(rows[:-1])[0]
    assert "avg" not in missing["scores"]["all"]
    assert len(missing["paired_seeds"]) == 4


def test_reject_incomplete_lock(tmp_path, monkeypatch):
    import src.taxi.validation as v
    monkeypatch.setattr(v, "PUBLIC", tmp_path)
    data = dict(passed=True, pilot=False, code=v.code_hashes(), trained={}, calibration={})
    save(tmp_path / "validation.json", data)
    with pytest.raises(ValueError):
        v.verify_lock(v.signature(data))


def test_synthetic_report_end_to_end(tmp_path, monkeypatch):
    """Exercise real time axes, missing P9, pairings and chart without touching real runs."""
    from src.taxi import protocol as p, scoring, report, validation
    for module in (p, scoring, report, validation):
        monkeypatch.setattr(module, "PUBLIC", tmp_path)
        monkeypatch.setattr(module, "LOG", tmp_path)
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 15, size=(p.END, 2, 2)).astype(float)
    def synthetic(city, flow):
        mask = np.array([[True, True], [True, flow == "dropoff"]])
        return Series(raw, np.minimum(raw, 12) / 12, mask, np.arange(mask.sum()) == 1,
                      {"scale": 12., "city": city, "valid": int(mask.sum())})
    monkeypatch.setattr(scoring, "series", synthetic)
    # Synthetic predictor on a tiny grid, independent of the observed labels.
    monkeypatch.setattr(scoring, "_prediction",
                        lambda j, d, device, expected: np.ones((p.END-p.TEST, int(d.mask.sum()))))
    monkeypatch.setattr(scoring, "history", lambda job, _: (
        np.ones((p.TEST - p.START, int(synthetic("dc", job.flow).mask.sum()))), "fake"))
    lock = {"trained": {j.key: {"sha256": "fake"} for j in matrix()},
            "calibration": {j.key: {"beta": {"slope": .5, "n": 250,
                                "adopted": not (j.source == "ny" and j.seed == 46)}}
                            for j in matrix() if j.kind == "ft"}}
    monkeypatch.setattr(scoring, "verify_lock", lambda _: lock)
    save(tmp_path / "validation.json", lock)
    token = validation.signature(lock)
    scoring.score_test(token, "cpu")
    report.report(token)
    result = p.read(tmp_path / "results.json")
    assert len(result["comparisons"]) == 8
    assert result["comparisons"][0]["verdict"] == "覆盖不足"
    assert (tmp_path / "comparison.png").stat().st_size > 1000
    assert len(p.read(tmp_path / "runs.json")) == 394
    assert (tmp_path / "summary.csv").is_file()


def test_training_propagates_teacher_and_stays_in_train_val(tmp_path, monkeypatch):
    import torch
    from src.taxi import protocol as p, training as tr
    monkeypatch.setattr(p, "LOG", tmp_path / "logs")
    monkeypatch.setattr(p, "WEIGHTS", tmp_path / "models")
    for key, value in dict(epochs=1, channels=2, lstm_hidden=4, residual_blocks=1).items():
        monkeypatch.setitem(p.SETTINGS, key, value)
    monkeypatch.setattr(tr, "VAL", 22)
    monkeypatch.setattr(tr, "TEST", 38)
    monkeypatch.setattr(tr, "TRAIN", 6)
    a = np.random.default_rng(3).random((38, 2, 3), dtype=np.float32)
    def synthetic(city, flow):
        mask = np.array([[True, True, True], [True, False, city == "dc"]])
        return Series(a, a, mask, None, {"scale": 1., "city": city, "flow": flow})
    for module in (tr, p):
        monkeypatch.setattr(module, "series", synthetic)
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for kind in ("teacher", "ft", "kd", "init_kd"):
            job = Job("dropoff", 42, kind, "ny", 1. if "kd" in kind else 0.)
            tr.train_one(job, "cpu")
            r = p.checked_record(job)
            assert r["best_epoch"] == 1 and "test" not in r
            assert tr.load_model(job, "cpu").spatial_mask.sum().item() == (4 if kind == "teacher" else 5)
            if kind != "teacher":
                assert r["identity"]["teacher_sha256"] == p.file_hash(job.teacher.checkpoint)
    finally:
        torch.set_num_threads(prev)

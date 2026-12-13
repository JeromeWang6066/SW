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

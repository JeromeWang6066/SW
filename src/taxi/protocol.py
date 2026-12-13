"""Fixed experiment matrix, channel-specific data and scoped files."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.data.dataset import load_city_array, min_max_normalize, valid_region_mask

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "taxi_dual_flow"
WEIGHTS = ROOT / "checkpoints" / "taxi_dual_flow"
PUBLIC = ROOT / "docs" / "profiles" / "taxi_dual_flow"
DATA = ROOT / "data" / "processed"
FLOWS = ("pickup", "dropoff")
SEEDS = tuple(range(42, 47))
SOURCES = ("ny", "chi")
START, TRAIN, VAL, TEST, END = 5592, 5832, 5904, 7344, 8784
SHAPES = {"ny": (20, 23), "chi": (17, 28), "dc": (21, 20)}
# Check the provenance of the official data. Never use these as mask sizes.
EXPECTED = {
    "pickup": {"ny": (458, 1212), "chi": (270, 536), "dc": (207, 234)},
    "dropoff": {"ny": (460, 1057), "chi": (284, 473), "dc": (208, 196)},
}
SETTINGS = dict(protocol="taxi-dual-v1", batch=8, lr=0.001, weight_decay=5e-5,
                epochs=50, patience=5, grad_clip=2., history=6,
                channels=64, residual_blocks=3, lstm_hidden=128)


def digest(buffer: bytes) -> str:
    return hashlib.sha256(buffer).hexdigest()


def file_hash(path: Path) -> str:
    return digest(path.read_bytes())


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data) -> None:
    encoded = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(encoded, encoding="utf-8", newline="\n")
    temp.replace(path)


@dataclass(frozen=True)
class Job:
    flow: str
    seed: int
    kind: str
    source: str = ""
    lam: float = 0.

    @property
    def city(self):
        return self.source if self.kind == "teacher" else "dc"

    @property
    def method(self):
        return self.kind if not self.lam else f"{self.kind}-{self.lam:g}"

    @property
    def key(self):
        return f"{self.flow}/seed{self.seed}/{self.source or 'dc'}_{self.method}"

    @property
    def teacher(self):
        if self.source and self.kind != "teacher":
            return Job(self.flow, self.seed, "teacher", self.source)
        return None

    @property
    def checkpoint(self):
        return WEIGHTS / (self.key + ".pt")

    @property
    def record(self):
        return LOG / (self.key + ".json")


def matrix(seeds=SEEDS):
    for seed in seeds:
        if seed not in SEEDS:
            raise ValueError(f"unplanned seed {seed}")
        for flow in FLOWS:
            for city in SOURCES:
                yield Job(flow, seed, "teacher", city)
            yield Job(flow, seed, "scratch")
            for city in SOURCES:
                yield Job(flow, seed, "ft", city)
                for lam in ((1., .1, .5, 5.) if city == "chi" else (1.,)):
                    for kind in ("kd", "init_kd"):
                        yield Job(flow, seed, kind, city, lam)


@dataclass
class Series:
    raw: np.ndarray
    norm: np.ndarray
    mask: np.ndarray
    high: np.ndarray
    meta: dict

    @property
    def scale(self):
        return self.meta["scale"]

    def truth(self, start, end, *, raw=False):
        if raw:
            return self.raw[start:end, self.mask]
        return (self.norm[start:end, self.mask] * self.scale).astype(np.float64)


@lru_cache(maxsize=6)
def series(city: str, flow: str) -> Series:
    data = load_city_array(city, DATA, flow_type=flow)
    if data.shape != (END, *SHAPES[city]) or not np.isfinite(data).all() or data.min() != 0:
        raise ValueError(f"bad taxi series {city} {flow}")
    mask = valid_region_mask(data)
    norm, upper, lower = min_max_normalize(data)
    valid = int(mask.sum())
    if (valid, upper) != EXPECTED[flow][city] or lower != 0:
        raise ValueError(f"unexpected data/mask {city} {flow} {valid} {upper}")
    high = data[TRAIN:VAL].sum(axis=0)[mask] >= 150
    if city == "dc" and int(high.sum()) != {"pickup": 50, "dropoff": 63}[flow]:
        raise ValueError("DC volume gate failed")
    meta = dict(city=city, flow=flow, shape=list(data.shape), valid=valid, scale=upper,
                minimum=lower, raw_sha256=digest(data.tobytes()), mask_sha256=digest(mask.tobytes()))
    if city == "dc":
        meta.update(high=int(high.sum()), gate_sha256=digest(high.tobytes()))
    return Series(data, norm, mask, high, meta)


def identity(job: Job):
    return dict(job=asdict(job), data=series(job.city, job.flow).meta, settings=SETTINGS,
                teacher_sha256=file_hash(job.teacher.checkpoint) if job.teacher else None)


def checked_record(job: Job):
    record = read(job.record)
    if (record["identity"] != identity(job) or record["status"] != "trained"
            or file_hash(job.checkpoint) != record["sha256"]):
        raise ValueError(f"stale or mismatched job: {job.key}")
    return record

"""Train once per job. Select by validation only and never score test here."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from src.models.kd import KDWrapper
from src.models.st_net import STNet
from src.utils.seed import set_seed
from .protocol import (
    FLOWS, LOG, ROOT, SETTINGS, SOURCES, TRAIN, VAL, TEST, Job, Series,
    checked_record, file_hash, identity, matrix, read, save, series,
)


def network(mask, device):
    return STNet(spatial_mask=torch.as_tensor(mask, device=device),
                 **{k: SETTINGS[k] for k in ("channels", "residual_blocks", "lstm_hidden")}).to(device)


def load_model(job: Job, device):
    record = checked_record(job)
    blob = torch.load(job.checkpoint, map_location=device, weights_only=True)
    if blob["identity"] != record["identity"] or blob["epoch"] != record["best_epoch"]:
        raise ValueError(f"checkpoint mismatch: {job.key}")
    data = series(job.city, job.flow)
    model = network(data.mask, device)
    model.load_state_dict(blob["model"])
    if not np.array_equal(model.spatial_mask.cpu().numpy(), data.mask):
        raise ValueError(f"mask mismatch: {job.key}")
    return model.eval()


def windows(data: Series, start: int, stop: int, device):
    """Materialize only requested labels and their strictly previous six inputs."""
    if start < 6 or stop <= start or stop > len(data.norm):
        raise ValueError("invalid label range")
    values = torch.as_tensor(data.norm[start-6:stop], device=device)
    x = values[:-1].unfold(0, 6, 1).movedim(-1, 1).contiguous()
    y = values[6:].flatten(1).index_select(1, torch.as_tensor(np.flatnonzero(data.mask), device=device))
    return x, y


@torch.no_grad()
def forward_batches(model, x, batch=64):
    model.eval()
    return torch.cat([model(inputs)[:, 0, :] for inputs in x.split(batch)])


def predict(model, data, start, stop, device, batch=64):
    x, _ = windows(data, start, stop, device)
    return (forward_batches(model, x, batch) * data.scale).double().cpu().numpy()


def preflight(device: str):
    jobs = list(matrix())
    if len(set(job.key for job in jobs)) != 150:
        raise RuntimeError("matrix must have 150 unique jobs")
    datasets = [series(city, flow).meta for city in (*SOURCES, "dc") for flow in FLOWS]
    if len({item["raw_sha256"] for item in datasets}) != 6:
        raise ValueError("duplicate raw channel")
    env = dict(torch=str(torch.__version__), numpy=np.__version__,
               device=torch.cuda.get_device_name() if device == "cuda" else device)
    print(env, flush=True)
    for data in datasets:
        print(data["city"], data["flow"], data["valid"], data["scale"], data.get("high"))
    # Re-score only old pickup validation predictions. No test examples here.
    legacy = {}
    for source in SOURCES:
        name = f"finetune_{source}2dc.pt"
        path = ROOT / "checkpoints" / name
        log = ROOT / "logs" / f"G1C-{source.upper()}2DC.json"
        if not (path.is_file() and log.is_file()):
            raise FileNotFoundError(f"local pickup regression fixture missing: {name}")
        data = series("dc", "pickup")
        net = network(data.mask, device)
        # Legacy files contain numpy metadata. Only the two existing, local fixtures.
        blob = torch.load(path, map_location=device, weights_only=False)
        net.load_state_dict(blob["model"])
        error = predict(net, data, VAL, TEST, device, batch=8) - data.truth(VAL, TEST)
        scores = {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2)))}
        expected = read(log)["val"]
        if not all(abs(scores[k] - expected[k]) <= 1e-3 for k in scores):
            raise ValueError(f"legacy validation mismatch {source}: {scores} vs {expected}")
        legacy[source] = scores
    save(LOG / "preflight.json", dict(environment=env, datasets=datasets, legacy_val=legacy,
                                      jobs=[j.key for j in jobs], passed=True))
    print("preflight passed", legacy, flush=True)


def train_one(job: Job, device: str):
    if job.record.exists():
        checked_record(job)
        print("verified", job.key, flush=True)
        return
    start = perf_counter()
    data = series(job.city, job.flow)
    meta = identity(job)
    set_seed(job.seed)
    model = network(data.mask, device)
    trainable = model
    if job.teacher:
        with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
            teacher = load_model(job.teacher, device)
        if job.kind in ("ft", "init_kd"):
            # Retain the target mask even when source and target grids differ.
            model.load_state_dict({**teacher.state_dict(), "spatial_mask": model.spatial_mask})
        if job.lam:
            trainable = KDWrapper(model, teacher, job.lam)

    opt = torch.optim.Adam(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
    x, y = windows(data, 6 if job.kind == "teacher" else TRAIN, VAL, device)
    vx, vy = windows(data, VAL, TEST, device)
    job.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    partial = job.checkpoint.with_suffix(".partial.pt")
    best = float("inf")
    best_epoch = 0
    history = []
    rng = torch.Generator().manual_seed(job.seed)
    for epoch in range(1, SETTINGS["epochs"] + 1):
        trainable.train()
        indices = torch.randperm(len(x), generator=rng).to(device)
        total = torch.zeros((), device=device)
        for rows in indices.split(SETTINGS["batch"]):
            opt.zero_grad(set_to_none=True)
            inputs = x.index_select(0, rows)
            target = y.index_select(0, rows)
            if job.lam:
                pred, soft = trainable(inputs, spatial_mask=model.spatial_mask)
            else:
                pred = model(inputs)
            loss = (pred[:, 0, :] - target).square().mean(0).sum()
            if job.lam:
                loss = trainable.total_loss(loss, pred, soft)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["grad_clip"])
            opt.step()
            total += loss.detach() * len(rows)
        error = (forward_batches(model, vx) - vy).double()
        rmse = error.square().mean().sqrt().item() * data.scale
        mae = error.abs().mean().item() * data.scale
        loss_value = total.item() / len(x)
        if not np.isfinite([loss_value, rmse, mae]).all():
            raise ArithmeticError(job.key)
        history.append(dict(loss=loss_value, rmse=rmse, mae=mae))
        if rmse < best:
            best, best_epoch = rmse, epoch
            torch.save(dict(identity=meta, epoch=epoch, model=model.state_dict()), partial)
        print(f"{job.key} epoch {epoch} val RMSE {rmse:.5f} best {best_epoch} "
              f"{perf_counter()-start:.1f}s", flush=True)
        if epoch - best_epoch >= SETTINGS["patience"]:
            break
    # Incomplete jobs restart from their own seed. Never resume stale optimizer state.
    partial.replace(job.checkpoint)
    save(job.record, dict(status="trained", identity=meta, sha256=file_hash(job.checkpoint),
                          best_epoch=best_epoch, val=history[best_epoch - 1], history=history,
                          seconds=perf_counter() - start))
    print("trained", job.key, flush=True)

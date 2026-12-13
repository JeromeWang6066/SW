#!/usr/bin/env python3
"""DC taxi runs. Run from the project root with the experiment Python."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.taxi.protocol import LOG, PUBLIC, SEEDS, matrix, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preflight", "train", "export-val", "calibrate",
                                            "prepare", "score-test", "report"], required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--lock", help="validation signature printed by calibrate")
    args = parser.parse_args()
    if args.stage in ("score-test", "report"):
        if args.seed is not None or not args.lock:
            parser.error("use the full validation --lock without --seed")
        if args.stage == "score-test":
            from src.taxi.scoring import score_test
            score_test(args.lock)
        else:
            from src.taxi.report import report
            report(args.lock)
        return
    from src.taxi.training import preflight, train_one
    from src.taxi.validation import export_val, lock_validation

    if args.stage == "preflight":
        preflight("cuda")
        return
    if not read(LOG / "preflight.json")["passed"]:
        raise RuntimeError("preflight failed")
    seeds = (args.seed,) if args.seed else SEEDS
    if seeds != (42,) and not (PUBLIC / "pilot.json").is_file():
        parser.error("first run --stage prepare --seed 42")
    if args.stage in ("prepare", "calibrate") and args.seed not in (None, 42):
        parser.error("only lock the pilot or all five seeds")
    if args.stage in ("prepare", "train"):
        for job in matrix(seeds):
            train_one(job, "cuda")
    if args.stage in ("prepare", "export-val"):
        export_val(seeds)
    if args.stage in ("prepare", "calibrate"):
        lock_validation(seeds)


if __name__ == "__main__":
    main()

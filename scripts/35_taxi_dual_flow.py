#!/usr/bin/env python3
"""DC taxi runs. Run from the project root with the experiment Python."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.taxi.protocol import LOG, SEEDS, matrix, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preflight", "train"], required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    from src.taxi.training import preflight, train_one

    if args.stage == "preflight":
        preflight("cuda")
        return
    if not read(LOG / "preflight.json")["passed"]:
        raise RuntimeError("preflight failed")
    for job in matrix([args.seed] if args.seed else SEEDS):
        train_one(job, "cuda")


if __name__ == "__main__":
    main()

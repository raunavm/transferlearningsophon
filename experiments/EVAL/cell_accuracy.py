#!/usr/bin/env python3
"""Test accuracy of fine-tuned JetClass-II cells (the argmax of features/logits.npy against features/label188.npy, on
the class-balanced test jets every cell is scored on), with the sha256 of the labels so cells can be checked to share
their test jets. Reads only.

    python3 experiments/EVAL/cell_accuracy.py --cell NAME=<cell dir> ... --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np


def accuracy(cell: pathlib.Path) -> dict:
    if not (cell / "DONE").exists():
        raise SystemExit(f"FATAL: {cell} is not DONE")
    z = np.load(cell / "features" / "logits.npy", mmap_mode="r")
    y = np.load(cell / "features" / "label188.npy").astype(np.int64)
    if z.shape != (y.size, 188):
        raise SystemExit(f"FATAL: {cell}: logits {z.shape} for {y.size} jets")
    hit = sum(int((np.asarray(z[i:i + 100_000]).argmax(1) == y[i:i + 100_000]).sum()) for i in range(0, y.size, 100_000))
    man = json.loads((cell / "ft_manifest.json").read_text())
    return {"cell": str(cell), "accuracy": hit / y.size, "n_jets": int(y.size), "n_correct": hit,
            "label_sha256": hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
            "recipe": {k: man.get(k) for k in ("init", "lr", "head_lr_mult", "lr_schedule", "max_epochs", "n_train")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"FATAL: {a.out} exists")
    cells = {k: accuracy(pathlib.Path(v)) for k, v in (c.split("=", 1) for c in a.cell)}
    if len({c["label_sha256"] for c in cells.values()}) != 1:
        raise SystemExit("FATAL: the cells are not scored on the same test jets")
    doc = {"script": "experiments/EVAL/cell_accuracy.py",
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "cells": cells}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    for k, c in cells.items():
        print(k, f"{c['accuracy']:.6f}", c["recipe"]["head_lr_mult"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

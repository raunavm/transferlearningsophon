#!/usr/bin/env python3
"""Confusion matrices of stored 188-class linear-probe predictions (ledger 38, E3): for each model, counts[i][j] = the
test jets of class i whose most probable class is j (argmax of the stored probabilities p), on the class-balanced
JetClass-II test jets every model shares. Reads only.

    python3 experiments/EVAL/probe_confusion.py --model mtx-rand2p1-s1=<npz> ... --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

K = 188


def confusion(path: pathlib.Path, chunk: int = 100_000) -> tuple[np.ndarray, str]:
    z = np.load(path)
    y = z["y"].astype(np.int64)
    p = z["p"]
    if p.shape != (y.size, K):
        raise SystemExit(f"FATAL: {path}: p {p.shape} for {y.size} jets")
    c = np.zeros((K, K), dtype=np.int64)
    for i in range(0, y.size, chunk):
        pred = np.asarray(p[i:i + chunk], dtype=np.float32).argmax(1)
        np.add.at(c, (y[i:i + chunk], pred), 1)
    return c, hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="NAME=NPZ")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"FATAL: {a.out} exists")
    models, labels = {}, set()
    for name, path in (m.split("=", 1) for m in a.model):
        c, h = confusion(pathlib.Path(path))
        labels.add(h)
        models[name] = {"input": path, "counts": c.tolist(), "accuracy": float(np.trace(c) / c.sum())}
        print(name, f"accuracy {models[name]['accuracy']:.6f}", flush=True)
    if len(labels) != 1:
        raise SystemExit("FATAL: the models are not scored on the same test jets")
    doc = {"script": "experiments/EVAL/probe_confusion.py",
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "rows": "true class (jet_label)", "columns": "argmax of the stored probabilities", "label_sha256": labels.pop(),
           "models": models}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

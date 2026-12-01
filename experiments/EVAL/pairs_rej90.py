#!/usr/bin/env python3
"""Background rejection at 90% signal efficiency of the binary linear probes of the Fig. 3(c) pairs (PI 2026-12-01,
LEDGER 37 item 1.3), from their stored test scores (.npz: rows, y, s). Signal is y == 1 (the pair's first-named side),
background y == 0, as paired_bootstrap scores Rej50.

Per model: rej90 (paired_bootstrap.RejScorer at eps_S = 0.9: eps_B interpolated on the ROC, capped at the background
count), the background count, and n_bkg_pass, the number of background jets scoring at or above the score at which the
signal efficiency first reaches 90% (the jets the cut lets through).

    python3 experiments/EVAL/pairs_rej90.py --pair bb_vs_cc --model mtx-l188-s1=<npz> ... --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
EPS_S = 0.9


def _pb():
    spec = importlib.util.spec_from_file_location("paired_bootstrap", REPO / "experiments/STATS/paired_bootstrap.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def n_pass(y: np.ndarray, s: np.ndarray, eps_s: float = EPS_S) -> int:
    """Background jets at or above the highest score threshold that keeps at least eps_s of the signal."""
    sig = np.sort(s[y == 1])[::-1]
    k = int(np.ceil(eps_s * sig.size))
    thr = sig[k - 1]
    return int((s[y == 0] >= thr).sum())


def one(pb, path: pathlib.Path) -> dict:
    z = np.load(path)
    y, s = z["y"].astype(np.int64), z["s"].astype(np.float64)
    if set(np.unique(y)) != {0, 1}:
        raise SystemExit(f"FATAL: {path}: not a binary task")
    return {"input": str(path), "rej90": float(pb.RejScorer(y == 1, s, EPS_S)()), "n_bkg": int((y == 0).sum()),
            "n_sig": int((y == 1).sum()), "n_bkg_pass": n_pass(y, s), "rows_sha256": hashlib.sha256(z["rows"].tobytes()).hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=NPZ")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"FATAL: {a.out} exists")
    pb = _pb()
    models = {k: one(pb, pathlib.Path(v)) for k, v in (m.split("=", 1) for m in a.model)}
    if len({m["rows_sha256"] for m in models.values()}) != 1:
        raise SystemExit("FATAL: the models are not scored on the same test jets")
    doc = {"script": "experiments/EVAL/pairs_rej90.py", "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "pair": a.pair, "eps_s": EPS_S, "signal": "y == 1", "models": models}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    for k, m in models.items():
        print(a.pair, k, f"rej90 {m['rej90']:.3f}", f"n_bkg_pass {m['n_bkg_pass']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

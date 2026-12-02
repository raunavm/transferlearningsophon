#!/usr/bin/env python3
"""Ledger 38 (the e/mu sentence): per-class recall of the 188-class MLP probe on the class-balanced JetClass-II test set,
for every network whose MLP scores are kept (bs3_mlp/jc2bal: mlp_scores.py, refits equal to fits_v5_mlp bit for bit),
in perclass_recall's layout (models: recall, accuracy; class_counts), so the linear probe's E1 breakdown applies as is.
Each model's accuracy is checked against fits_v5_mlp's. Optional --root/--name for the pooled-token linear probe
(v2_pooled_bal/fits_probs, its fits checked the same way).

    python3 experiments/STATS/mlp_recall.py --out /data/results/eval/perclass_recall/mlp_jc2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np

K = 188


def recall(y: np.ndarray, p: np.ndarray) -> tuple[list, float]:
    pred = p.argmax(1)
    n = np.bincount(y, minlength=K)
    if (n == 0).any():
        raise SystemExit("FATAL: a class has no test jet")
    ok = np.bincount(y[pred == y], minlength=K)
    return (ok / n).tolist(), float((pred == y).mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--probs", type=pathlib.Path, default=pathlib.Path("/data/results/eval/bs3_mlp/jc2bal/probs"))
    ap.add_argument("--fits", type=pathlib.Path, default=pathlib.Path("/data/results/eval/v2_linprobe_bal/fits_v5_mlp"))
    ap.add_argument("--fit-key", default="mlp", choices=("mlp", "linear"),
                    help="mlp: cells.best70.jc2bal.accuracy; linear: cells.best70.jc2bal.1000000.accuracy")
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="accuracy agreement with the fit (the pooled probes keep float16 probabilities: argmax ties)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    doc = {"script": "experiments/STATS/mlp_recall.py",
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "probs": str(a.probs), "models": {}}
    y0 = None
    for f in sorted(a.probs.glob("mtx-*/best70/jc2bal_N1000000.npz")):
        m = f.parent.parent.name
        z = np.load(f)
        y = z["y"].astype(np.int64)
        if not np.array_equal(z["rows"], np.arange(y.size)):
            raise SystemExit(f"FATAL: {f}: rows are not the test split in order")
        if y0 is None:
            y0 = y
        elif not np.array_equal(y, y0):
            raise SystemExit(f"FATAL: {f} is scored on other jets")
        rec, acc = recall(y, z["p"].astype(np.float64))
        c = json.loads((a.fits / f"{m}.json").read_text())["cells"]["best70"]["jc2bal"]
        stored = c["accuracy"] if a.fit_key == "mlp" else c["1000000"]["accuracy"]
        if abs(stored - acc) > a.tol:
            raise SystemExit(f"FATAL: {m}: accuracy {acc} from the scores, {stored} in the fit")
        doc["models"][m] = {"recall": rec, "accuracy": acc, "input": str(f)}
        print(f"  {m}: accuracy {acc:.5f}", flush=True)
    if y0 is None:
        raise SystemExit("FATAL: no scores found")
    doc["class_counts"] = np.bincount(y0, minlength=K).tolist()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(doc))
    tmp.replace(a.out)
    print("MLP RECALL COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""The JetClass linear probe on the mean particle token (user 2026-12-21, item 4b): probe_bal.old_cells' jc1 cells as
fits_v5 ran them (grid v5, the plateau rule, the 2M test jets), with extract_v2's pooled.npy of the same jets in place
of the class token. Nothing else of the recipe changes. The class token extracted in the same pass is compared with the
stored one of fits_v5 (--class-root; same labels, largest difference recorded), so the two read-outs score the same jets
of the same checkpoint.

    python3 experiments/EVAL/pooled_jc1.py --model mtx-l188-s1 --root /data/results/eval/v2_meantoken/jc1 \\
        --out /data/results/eval/v2_meantoken/fits_jc1 --probs-out /data/results/eval/v2_meantoken/fits_jc1_probs
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CKPT = "best70"
CLASS_ROOT = pathlib.Path("/data/results/eval/v2_linprobe")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pooled_split(class_split):
    """load_split with the mean particle token as the features, after the class token's own checks."""
    def load(d: pathlib.Path):
        _x, y, m = class_split(d)
        x = np.load(d / "pooled.npy").astype(np.float32)
        if x.shape != (y.size, 128) or not np.isfinite(x).all():
            raise SystemExit(f"FATAL: {d}/pooled.npy is {x.shape} or not finite, for {y.size} jets")
        return x, y, m
    return load


def class_check(new: pathlib.Path, old: pathlib.Path) -> dict:
    """The class token of this extraction against the stored one: the same jets and labels in the same order."""
    a, b = np.load(new / "features.npy", mmap_mode="r"), np.load(old / "features.npy", mmap_mode="r")
    ya, yb = np.load(new / "label188.npy"), np.load(old / "label188.npy")
    if a.shape != b.shape or not np.array_equal(ya, yb):
        raise SystemExit(f"FATAL: {new} and {old} do not hold the same jets")
    ma, mb = (json.loads((d / "manifest.json").read_text())["checkpoint_sha256"] for d in (new, old))
    if ma != mb:
        raise SystemExit(f"FATAL: {new} and {old} read different checkpoints")
    d = np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))
    out = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "scale": float(np.abs(b).mean())}
    if out["mean_abs_diff"] > 0.01 * out["scale"]:
        raise SystemExit(f"FATAL: {new}: the class token differs from the stored one: {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--class-root", type=pathlib.Path, default=CLASS_ROOT)
    ap.add_argument("--no-class-check", action="store_true", help="a run with no stored class token (self-supervised)")
    ap.add_argument("--token", choices=("pooled", "class"), default="pooled", help="class: the same probe on the class token of the same extraction")
    ap.add_argument("--labels-of", default="", metavar="MODEL", help="with --no-class-check: the model in --class-root whose "
                    "validation and test labels this run's must equal")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--probs-out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    out = a.out / f"{a.model}.json"
    if out.exists():
        print(f"{out} exists")
        return 0
    pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
    pb.set_grid("v5")
    check = None if a.no_class_check else {
        s: class_check(a.root / a.model / "jc1" / s / CKPT, a.class_root / a.model / "jc1" / s / CKPT)
        for s in ("val", "test")}
    for s in ("val", "test") if a.labels_of else ():
        got, want = (np.load(d / "jc1" / s / CKPT / "label188.npy") for d in (a.root / a.model, a.class_root / a.labels_of))
        if not np.array_equal(got, want):
            raise SystemExit(f"FATAL: {a.model} jc1/{s}: the labels differ from {a.labels_of}'s: not the same jets in order")
    ck = {json.loads(p.read_text())["checkpoint_sha256"] for p in (a.root / a.model / "jc1").glob(f"*/{CKPT}/manifest.json")}
    if len(ck) != 1:        # a run without a stored class token is compared with nothing else
        raise SystemExit(f"FATAL: {a.root / a.model}: the splits come from {len(ck)} checkpoints: {sorted(ck)}")
    if a.token == "pooled":
        pb.lp.load_split = pooled_split(pb.lp.load_split)
    save = pb.lp.saver(a.probs_out, a.model, CKPT)
    save.out = a.probs_out              # old_cells reads the saved probabilities back (ovo_auc)
    cells = pb.old_cells(a.model, CKPT, (pb.lp_eval_arm(), None, None, None), save,
                         ("jc1",), a.root)
    doc = {"model": a.model, "readout": "pooled particle tokens (extract_v2 pooled.npy)" if a.token == "pooled" else "class token (extract_v2 features.npy)", "checkpoint_sha256": ck.pop(), **pb.grid_record("v5"),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "class_token_check": check, **({"labels_checked_against": a.labels_of} if a.labels_of else {}), "cells": {CKPT: cells}}
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / f"{a.model}.tmp.json"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(out)
    print("POOLED JC1 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Ledger 38 E8: linear probes on the pooled particle tokens (the mean over real particles after the eighth block,
before class attention; extract_v2's pooled.npy, amendment A14), with the class-token probes' recipe (probe_bal, grid
v5), on CPU.

  jc2bal  the 188 classes: train_N1000000, the C chosen on val, scored on the class-balanced test set (903,922 jets);
          the probabilities kept as <probs>/<model>/best70/jc2bal_N1000000.npz, as fits_v5_probs keeps the class
          token's.
  bbcc    X->bb vs X->cc on the staged pair subsets (stage_bbcc_pairs.py): pair_cells' training rows, validation split
          (PAIR_SEED) and test rows, so the test jets and their rows equal the class-token probe's
          (fits_v5_probs .../jc2bal_pairs_bb_vs_cc.npz); scores kept as jc2bal_pairs_bb_vs_cc.npz.
Writes <out>/<model>.json with both cells.

    python3 experiments/EVAL/pooled_probe.py --model mtx-l188-s1 --root /data/results/eval/v2_pooled_bal \\
        --out /data/results/eval/v2_pooled_bal/fits --probs-out /data/results/eval/v2_pooled_bal/fits_probs
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CKPT = "best70"
PAIR = "bb_vs_cc"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_pooled(pb, d: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """(pooled tokens float32, labels) of one extracted split: the class-token loader's checks, then pooled.npy."""
    _x, y, _m = pb.lp.load_split(d)
    x = np.load(d / "pooled.npy").astype(np.float32)
    if x.shape != (y.size, 128) or not np.isfinite(x).all():
        raise SystemExit(f"FATAL: {d}/pooled.npy is {x.shape} or not finite, for {y.size} jets")
    return x, y


def jc2bal(pb, root: pathlib.Path, model: str, save) -> dict:
    d = root / model / "jc2bal"
    xtr, ytr = load_pooled(pb, d / "train_N1000000" / CKPT)
    xva, yva = load_pooled(pb, d / "val" / CKPT)
    xte, yte = load_pooled(pb, d / "test" / CKPT)
    t0 = time.time()
    sc, clf, rec = pb.lp.fit(xtr, ytr, xva, yva, pb.N_NATIVE)
    p = pb.lp.full_proba(clf, sc.transform(xte), pb.N_NATIVE)
    if save:
        save("jc2bal_N1000000", sc, clf, rec, np.arange(yte.size), yte, p=p)
    return {**pb.lp.native_metrics(p, yte, np.unique(ytr)), **rec,
            "accuracy_stored": float((p.astype(np.float16).argmax(1) == yte).mean()),      # of the probabilities kept: what the bootstrap reads
            "n_train": int(ytr.size), "n_val": int(yva.size),
            "seconds": round(time.time() - t0, 1)}


def bbcc(pb, root: pathlib.Path, bal: pathlib.Path, model: str, probe, save) -> dict:
    staged = np.load(bal / "pairs_bbcc_index.npz")
    pos = lambda split, rows: np.searchsorted(staged[f"{split}_rows"], rows)  # noqa: E731
    idx = pb.pair_index()
    xtr_all, ytr_all = load_pooled(pb, root / model / "jc2bal_bbcc" / "train" / CKPT)
    xte_all, yte_all = load_pooled(pb, root / model / "jc2bal_bbcc" / "test" / CKPT)
    tr, te = idx["train"][PAIR], idx["test"][PAIR]
    rows = np.concatenate([tr["signal"], tr["background"]])
    y = np.concatenate([np.ones(tr["signal"].size, np.int64), np.zeros(tr["background"].size, np.int64)])
    r = np.random.default_rng([pb.PAIR_SEED, sum(map(ord, PAIR))])         # pair_cells' validation split
    isval = r.random(rows.size) < pb.PAIR_VAL_FRACTION
    trow = np.concatenate([te["signal"], te["background"]])
    yte = np.concatenate([np.ones(te["signal"].size, np.int64), np.zeros(te["background"].size, np.int64)])
    ptr, pte = pos("train", rows), pos("test", trow)
    if not (np.array_equal(staged["train_rows"][ptr], rows) and np.array_equal(staged["test_rows"][pte], trow)):
        raise SystemExit("FATAL: the staged bb/cc rows do not hold the pair's rows")
    bb = {int(l) for l in np.unique(ytr_all[ptr][y == 1])}
    cc = {int(l) for l in np.unique(ytr_all[ptr][y == 0])}
    if len(bb) != 1 or len(cc) != 1 or bb == cc or set(np.unique(yte_all[pte][yte == 1])) != bb:
        raise SystemExit(f"FATAL: the staged labels are not one class a side: {bb}, {cc}")
    x = xtr_all[ptr]
    sc, clf, rec = pb.lp.fit(x[~isval], y[~isval], x[isval], y[isval], 2)
    p = pb.lp.full_proba(clf, sc.transform(xte_all[pte]), 2)
    if save:
        save(f"jc2bal_pairs_{PAIR}", sc, clf, rec, trow, yte, s=p[:, pb.lp.SIGNAL_COLUMN])
    return {**pb.lp.binary_metrics(p, yte, probe), **rec, "n_train": int((~isval).sum()), "n_val": int(isval.sum()),
            "n_test_signal": int(te["signal"].size), "n_test_background": int(te["background"].size)}


def same_test_jets(d: pathlib.Path, ref: pathlib.Path) -> str:
    """The stored test labels of the split `d` must be the ones of `ref` (the class-token probes' test rows), in order;
    a self-supervised run has no class-token probe of its own to be compared with. Returns ref."""
    got, want = np.load(d / "label188.npy").astype(np.int64), np.load(ref).astype(np.int64)
    if not np.array_equal(got, want):
        raise SystemExit(f"FATAL: {d}: the test labels ({got.size} jets) differ from {ref} ({want.size}): not the same jets in order")
    return str(ref)


def checkpoint(d: pathlib.Path) -> str:
    """The sha256 of the one checkpoint every split's tokens came from (extract_v2's manifests; audit 21 Dec, 1e)."""
    ck = {json.loads(p.read_text())["checkpoint_sha256"] for p in d.glob(f"*/*/{CKPT}/manifest.json")}
    if len(ck) != 1:
        raise SystemExit(f"FATAL: {d}: the splits come from {len(ck)} checkpoints: {sorted(ck)}")
    return ck.pop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--bal", type=pathlib.Path, default=pathlib.Path("/data/finetune/jc2_bal"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--probs-out", type=pathlib.Path, required=True)
    ap.add_argument("--check-labels", type=pathlib.Path, default=None, help="a label188.npy the test labels must equal")
    a = ap.parse_args(argv)
    out = a.out / f"{a.model}.json"
    if out.exists():
        print(f"{out} exists")
        return 0
    pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
    pb.set_grid("v5")
    probe = _load("probe", "experiments/EVAL/probe.py")
    checked = {} if a.check_labels is None else {
        "labels_checked_against": same_test_jets(a.root / a.model / "jc2bal" / "test" / CKPT, a.check_labels)}
    save = pb.lp.saver(a.probs_out, a.model, CKPT)
    doc = {"model": a.model, "readout": "pooled particle tokens (extract_v2 pooled.npy)", "checkpoint_sha256": checkpoint(a.root / a.model),
           **pb.grid_record("v5"), **checked,
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "cells": {CKPT: {"jc2bal": {"1000000": jc2bal(pb, a.root, a.model, save)},
                            "jc2bal_pairs": {PAIR: bbcc(pb, a.root, a.bal, a.model, probe, save)}}}}
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / f"{a.model}.tmp.json"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(out)
    c = doc["cells"][CKPT]
    print(f"{a.model}: 188-class accuracy {c['jc2bal']['1000000']['accuracy']:.5f}, bb vs cc AUC "
          f"{c['jc2bal_pairs'][PAIR]['auc']:.5f}")
    print("POOLED PROBE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

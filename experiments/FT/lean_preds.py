#!/usr/bin/env python3
"""A fine-tuning cell's lean test output (user 2026-12-13, 17:54 report, 1): per test jet the predicted class and the
true label, nothing else, in <cell>/pred_lean.npz (arrays pred, label). The half-decade sizes' rows and extensions write
it in place of pred.root (JetClass) and features/ (JetClass-II): the read-out (budget_metrics.py) and the accuracy
bootstrap (jc1_acc_boot.py) read accuracy only at those sizes (docs/ops/lean_outputs_audit_1213.txt).

    python3 experiments/FT/lean_preds.py jc1  --src <run>/pred.root --out <cell>/pred_lean.npz
    python3 experiments/FT/lean_preds.py jc2b --src <run>/features  --out <cell>/pred_lean.npz
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

JC1_CLASSES = ("label_QCD", "label_Hbb", "label_Hcc", "label_Hgg", "label_H4q", "label_Hqql",
               "label_Zqq", "label_Wqq", "label_Tbqq", "label_Tbl")


def from_pred_root(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    import uproot
    t = uproot.open(path)["Events"]
    p = np.stack([t[f"score_{c}"].array(library="np") for c in JC1_CLASSES], 1)
    onehot = np.stack([t[c].array(library="np") for c in JC1_CLASSES], 1)
    if not np.isfinite(p).all():
        raise SystemExit(f"FATAL: {path}: non-finite scores")
    if not np.all(onehot.sum(1) == 1):
        raise SystemExit(f"FATAL: {path}: labels are not one-hot")
    return p.argmax(1), onehot.argmax(1)


def from_features(fd: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    z, y = np.load(fd / "logits.npy", mmap_mode="r"), np.load(fd / "label188.npy")
    if z.shape != (y.size, 188):
        raise SystemExit(f"FATAL: {fd}: logits {z.shape} for {y.size} jets")
    if not np.isfinite(z).all():
        raise SystemExit(f"FATAL: {fd}: non-finite logits")
    return np.asarray(z).argmax(1), y


def write(out: pathlib.Path, pred: np.ndarray, label: np.ndarray) -> None:
    pred, label = pred.astype(np.int16), label.astype(np.int16)
    np.savez_compressed(out, pred=pred, label=label)
    back = np.load(out)
    if not (np.array_equal(back["pred"], pred) and np.array_equal(back["label"], label)):
        raise SystemExit(f"FATAL: {out} does not read back")


def load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["pred"].astype(np.int64), d["label"].astype(np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("jc1", "jc2b"))
    ap.add_argument("--src", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    pred, label = from_pred_root(a.src) if a.task == "jc1" else from_features(a.src)
    write(a.out, pred, label)
    print(f"{a.out}: {label.size} jets, accuracy {float((pred == label).mean()):.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

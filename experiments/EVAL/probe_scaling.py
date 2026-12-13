#!/usr/bin/env python3
"""Linear probes against the number of training jets (user 2026-12-12, item 2): 10^2, 3x10^2, 10^3 ... 10^6 jets on
JetClass-II (class-balanced), JetClass, top and quark-gluon, the reported checkpoint (best70), grid v5.

No feature is extracted again: a new size takes its rows from the largest extracted training split of the task,
  jc1, top, qg   the first n rows (make_subsets' subsets are prefixes of one permutation of the pool);
  jc2bal         the rows of train_N1000000 whose jc2bal_src is in the staged train_N<n>_s1.parquet (stage_jc2_balanced
                 --grow; the sizes are nested, so every row is in the largest set), in that file's order.
The sizes already fitted (fits_v5 for jc2bal and jc1, fits_v5_fill for top on the four-draw fill and quark-gluon on
the training mean: the paper's values) are taken as they are. Each of them below the largest is rebuilt the same way
and compared with its own extraction: the labels must be equal (else the job fails) and the largest feature
difference is recorded.

    python3 experiments/EVAL/probe_scaling.py --model mtx-l188-s1 --out /data/results/eval/probe_scaling
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
SIZES = (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
TASKS = {"jc2bal": 188, "jc1": 10, "top": 2, "qg": 2}
STORED = {"jc2bal": ("fits_v5", "jc2bal"), "jc1": ("fits_v5", "jc1"), "top": ("fits_v5_fill", "top.itop4"),
          "qg": ("fits_v5_fill", "qg.nqg")}
FITS = pathlib.Path("/data/results/eval/v2_linprobe_bal")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
lp = pb.lp


def split_dir(model: str, task: str, split: str, ckpt: str) -> pathlib.Path:
    if task == "jc2bal":
        return pb.NEW_ROOT / model / task / split / ckpt
    if task == "jc1":
        return pb.OLD_ROOT / model / task / split / ckpt
    return pb.FILL_ROOT / model / task / split / f"{ckpt}.{STORED[task][1].split('.')[1]}"


def src(path: pathlib.Path) -> np.ndarray:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["jc2bal_src"]).column("jc2bal_src").to_numpy()


def rows_for(task: str, n: int, big_src) -> np.ndarray:
    """Rows of the largest split that make the subset of n jets."""
    if task != "jc2bal":
        return np.arange(n)
    pos = {int(s): i for i, s in enumerate(big_src)}
    return np.array([pos[int(s)] for s in src(pb.BAL / f"train_N{n}_s1.parquet")], np.int64)


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p[:, 1] > 0.5) == (y == 1)).mean()) if p.shape[1] == 2 else float((p.argmax(1) == y).mean())


def task_cells(model: str, task: str, ckpt: str, stored: dict) -> tuple[dict, dict]:
    k = TASKS[task]
    have = sorted(int(n) for n in stored)
    nmax = have[-1]
    xbig, ybig, mbig = lp.load_split(split_dir(model, task, f"train_N{nmax}", ckpt))
    big_src = src(pb.BAL / f"train_N{nmax}_s1.parquet") if task == "jc2bal" else None
    if big_src is not None and big_src.size != ybig.size:
        raise SystemExit(f"FATAL: {model}/{task}: {big_src.size} source ids for {ybig.size} feature rows")
    checks = {}
    for n in have[:-1]:
        x, y, _ = lp.load_split(split_dir(model, task, f"train_N{n}", ckpt))
        r = rows_for(task, n, big_src)
        if not np.array_equal(ybig[r], y):
            raise SystemExit(f"FATAL: {model}/{task}: the rebuilt N{n} labels differ from its extraction")
        checks[str(n)] = {"labels_equal": True, "feature_max_abs_diff": float(np.abs(xbig[r] - x).max())}
    xva, yva, _ = lp.load_split(split_dir(model, task, "val", ckpt))
    xte, yte, mte = lp.load_split(split_dir(model, task, "test", ckpt))
    if mbig["checkpoint_sha256"] != mte["checkpoint_sha256"]:
        raise SystemExit(f"FATAL: {model}/{task}: train and test features come from different checkpoint files")
    cells = {}
    for n in sorted(set(SIZES) | set(have)):
        if n > nmax:
            continue
        if str(n) in stored:
            s = stored[str(n)]
            cells[str(n)] = {"accuracy": s["accuracy"], "C": s["C"], "converged": s["converged"], "n_train": n,
                             "from": STORED[task][0]}
            continue
        t0 = time.time()
        r = rows_for(task, n, big_src)
        xtr, ytr = xbig[r], ybig[r]
        # jc2bal: the staged class-balanced set of that size, as fine-tuning uses it (3x10^5 holds 293,356: B6)
        if task != "jc2bal" and ytr.size != n:
            raise SystemExit(f"FATAL: {model}/{task}/N{n} holds {ytr.size} jets")
        sc, clf, rec = lp.fit(xtr, ytr, xva, yva, k)
        p = lp.full_proba(clf, sc.transform(xte), k)
        cells[str(n)] = {"accuracy": accuracy(p, yte), "C": rec["C"], "converged": rec["converged"],
                         "search": rec["search"], "n_train": int(ytr.size), "n_classes_in_train": int(np.unique(ytr).size),
                         "from": "probe_scaling", "seconds": round(time.time() - t0, 1)}
        print(f"  {model} {task} N{n}: accuracy={cells[str(n)]['accuracy']:.5f} C={rec['C']} "
              f"({cells[str(n)]['seconds']} s)", flush=True)
    return cells, checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", default="best70")
    ap.add_argument("--fits", type=pathlib.Path, default=FITS)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    pb.set_grid("v5")
    out = {"model": a.model, "checkpoint": a.checkpoint, **pb.grid_record("v5"), "sizes": list(SIZES),
           "cells": {}, "checks": {}}
    for task, (fam, key) in STORED.items():
        stored = json.loads((a.fits / fam / f"{a.model}.json").read_text())["cells"][a.checkpoint][key]
        out["cells"][task], out["checks"][task] = task_cells(a.model, task, a.checkpoint, stored)
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / f"{a.model}.json.tmp"
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.replace(a.out / f"{a.model}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

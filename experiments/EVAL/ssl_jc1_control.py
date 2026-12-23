#!/usr/bin/env python3
"""Step 5b of the self-supervised evaluation, the linear probe on the mean particle token for JetClass, checked after the
jobs of scripts/build_meantoken_jobs.py ran on small samples (scripts/ssl_rehearsal.py, groups jc1-x and jc1-fit).

  product  the self-supervised stand-in's fit: file name, checkpoint, test labels checked, no class token; the tables' reader
           (v2_readouts.meantoken) takes it
  control  the 188-class run 1 in the self-supervised checkpoint's form, through the same two jobs: its tokens against the
           stored ones of the same jets, and its stored probe applied to them against that probe's stored probabilities
  full     pooled_jc1.py of this code on the 188-class run's stored tokens (all jets) against the stored accuracy

--stored is the real /data/results/eval, read only. Tolerances as in ssl_path_control.py; the full fit within SAME_ACC.

    python3 experiments/EVAL/ssl_jc1_control.py --stored /stored --full /data/control/jc1_full --out /data/control/jc1.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
TREE, RUN, CONTROL, REF = pathlib.Path("/data/results/eval/v2_meantoken"), "mtx-mpmcfm-s1", "mtx-ctl188-s1", "mtx-l188-s1"
SAME_ACC = 5e-5


def test_rows(n_stored: int, n: int, files: int = 20) -> np.ndarray:
    """The rows, among the stored test jets (whole files, one after the other), of the first n / files jets of each file."""
    each, big = n // files, n_stored // files
    return (np.arange(files)[:, None] * big + np.arange(each)[None]).ravel()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("stored", "full", "out"):
        ap.add_argument(f"--{k}", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("ssl_path_control", REPO / "experiments/EVAL/ssl_path_control.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    sys.path.insert(0, str(REPO / "experiments/FIGS"))
    import v2_readouts as RO
    read = lambda p: json.loads(p.read_text())      # noqa: E731
    doc, bad = {}, []

    def check(ok: bool, what: str) -> None:
        print(("ok    " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            bad.append(what)
    states = read(pathlib.Path("/data/stage_runs.json"))["states"]
    for m in (RUN, CONTROL):
        d = read(TREE / "fits_jc1" / f"{m}.json")
        (n, c), = d["cells"]["best70"]["jc1"].items()
        doc[m] = {k: c[k] for k in ("accuracy", "macro_auc_ovr", "n_train", "n_val", "n_jets")}
        check(d["model"] == m and d["readout"].startswith("pooled"), f"{m}: model and read-out")
        check({d.get("checkpoint_sha256"), c["train_checkpoint_sha256"], c["test_checkpoint_sha256"]} == {states[m]["sha256"]},
              f"{m}: the chosen epoch's checkpoint in the record")
        check(d["class_token_check"] is None and d.get("labels_checked_against") == REF, f"{m}: no class token, labels checked against {REF}")
        check((TREE / "fits_jc1_probs" / m / "best70" / f"jc1_N{n}.npz").exists(), f"{m}: probabilities kept")
    data = a.out.parent / "jc1_pull"      # as the tables' folder: meantoken/jc1/<model>.json
    (data / "meantoken/jc1").mkdir(parents=True, exist_ok=True)
    (data / f"meantoken/jc1/{RUN}.json").write_bytes((TREE / "fits_jc1" / f"{RUN}.json").read_bytes())
    check(list(RO.meantoken(data, {"MPM": [RUN]}, "jc1")) == ["MPM"], "the tables' reader takes the file")
    rows = None
    for s in ("train_N1000000", "val", "test"):
        new, = (TREE / "jc1" / CONTROL / "jc1").glob(s.split("_")[0] + "*")
        x, y = np.load(new / "best70/pooled.npy"), np.load(new / "best70/label188.npy")
        old = a.stored / "v2_meantoken/jc1" / REF / "jc1" / s / "best70"
        q, z = np.load(old / "pooled.npy", mmap_mode="r"), np.load(old / "label188.npy")
        rows = test_rows(z.size, y.size) if s == "test" else np.arange(y.size)
        check(np.array_equal(y, z[rows]), f"{CONTROL} {s}: labels of the {y.size} jets in the stored order")
        doc[f"tokens {s}"] = g = {**C.gap(x, q[rows]), "beyond_one_step": C.beyond_step(x, q[rows])}
        check(g["beyond_one_step"] < C.FLOAT32_TOL, f"{CONTROL} {s}: mean token against the stored one, {g}")
    f = np.load(a.stored / "v2_meantoken/fits_jc1_probs" / REF / "best70/jc1_N1000000.npz")      # x, y, rows: the test split's
    u = f["classes"][(((x.astype(np.float32) - f["scaler_mean"]) / f["scaler_scale"]) @ f["coef"].T + f["intercept"]).argmax(1)]
    v = f["p"][rows].argmax(1)
    doc["stored probe"] = r = {"jets": int(y.size), "accuracy": float((u == y).mean()), "stored_accuracy": float((v == y).mean()),
                               "same_class": float((u == v).mean())}
    check(np.array_equal(f["y"][rows], y) and r["same_class"] >= C.AGREE, f"{CONTROL}: stored probe on the new tokens, {r}")
    (new, old) = (read(p / f"{REF}.json")["cells"]["best70"]["jc1"]["1000000"] for p in (a.full, a.stored / "v2_meantoken/fits_jc1"))
    doc["full"] = r = {k: [new[k], old[k]] for k in ("accuracy", "macro_auc_ovr", "C", "n_jets", "n_train")}
    check(abs(new["accuracy"] - old["accuracy"]) < SAME_ACC and new["C"] == old["C"] and new["n_jets"] == old["n_jets"],
          f"{REF}: fit of all stored tokens [now, stored], {r}")
    doc["failed"] = bad
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print("JC1 CONTROL " + (f"FAILED: {bad}" if bad else "PASSED"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

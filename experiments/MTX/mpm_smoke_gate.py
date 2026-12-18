#!/usr/bin/env python3
"""The masked-particle-modelling smoke gates (user 18 Dec; debate must-do, fixed before the smoke ran).

Bug checks, never tuning: no setting is chosen by them, and the bottom-charm metric is reported, never used to
choose. All must pass before the three-seed launch.

  1 reconstruction   the validation L1 of the model below the best constant (median) predictor's L1 on the same
                     dropped particles, over all continuous inputs AND separately for each impact parameter (d0, dz)
  2 particle ID      the validation ID accuracy above the share of the most common of the eight classes
  3 pooled probes    on the mean particle token, the 188-way linear-probe accuracy and the X->bb vs X->cc
                     rejection at 90% signal efficiency above the untrained network's (the run's own init_trunk.pt,
                     the same initial weights as every seed-1 model), on the same jets
  4 stream           every epoch's stream sha256 equal to the 188-class run of the same seed

    python3 experiments/MTX/mpm_smoke_gate.py --run-dir R --features F --reference /data/results/mtx_v2/mtx-l188-s1
F holds extract_v2.py's output: F/train/{bestval,init}/ and F/test/{bestval,init}/ (pooled.npy, label188.npy).
Writes R/smoke_gate.json; exit 0 only if every gate passes.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

# The decoder's continuous targets, in the arm config's order (configs/arms/L188.yaml pf_features without the
# charge and the five particle-type flags; mpm.feature_groups).
CONT_NAMES = ("part_pt_scale_log", "part_e_scale_log", "part_logptrel", "part_logerel", "part_deltaR", "part_d0",
              "part_d0err", "part_dz", "part_dzerr", "part_deta", "part_dphi")
IMPACT = ("part_d0", "part_dz")
BB, CC = 0, 1          # native labels of X->bb and X->cc (configs/labelmaps/flavour_pair_map.v2.csv)
PROBE_C = 1.0
PROBE_ITER = 300


def rej_at(sig: np.ndarray, bkg: np.ndarray, eff: float = 0.9) -> float:
    """1 / background efficiency at the threshold that keeps `eff` of the signal (higher score = signal)."""
    thr = np.quantile(sig, 1.0 - eff)
    eb = float(np.mean(bkg >= thr))
    return float("inf") if eb == 0 else 1.0 / eb


def _load(d: pathlib.Path):
    return np.load(d / "pooled.npy").astype(np.float32), np.load(d / "label188.npy").astype(np.int64)


def probes(train: pathlib.Path, test: pathlib.Path) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    xa, ya = _load(train)
    xb, yb = _load(test)
    sc = StandardScaler().fit(xa)
    xa, xb = sc.transform(xa), sc.transform(xb)
    multi = LogisticRegression(C=PROBE_C, max_iter=PROBE_ITER).fit(xa, ya)
    acc = float(np.mean(multi.predict(xb) == yb))
    pa, pb = np.isin(ya, (BB, CC)), np.isin(yb, (BB, CC))
    binary = LogisticRegression(C=PROBE_C, max_iter=PROBE_ITER).fit(xa[pa], (ya[pa] == BB).astype(int))
    s = binary.decision_function(xb[pb])
    rej = rej_at(s[yb[pb] == BB], s[yb[pb] == CC])
    return {"acc188": acc, "rej90_bb_vs_cc": rej, "n_train": int(len(ya)), "n_test": int(len(yb)),
            "n_test_bb": int(np.sum(yb == BB)), "n_test_cc": int(np.sum(yb == CC))}


def epochs(run: pathlib.Path) -> dict:
    return {int(p.stem.split("-")[1]): json.loads(p.read_text()) for p in sorted((run / "metrics").glob("epoch-*.json"))}


def gates(run: pathlib.Path, feats: pathlib.Path, ref: pathlib.Path) -> dict:
    mine, theirs = epochs(run), epochs(ref)
    last = mine[max(mine)]["val"]
    out = {"epochs": sorted(mine), "val": last}
    mod, med = last["gate_l1_model_per_feature"], last["gate_l1_median_per_feature"]
    ip = {n: {"model": mod[CONT_NAMES.index(n)], "median": med[CONT_NAMES.index(n)]} for n in IMPACT}
    out["reconstruction"] = {"pass": last["gate_l1_model"] < last["gate_l1_median_predictor"]
                             and all(v["model"] < v["median"] for v in ip.values()),
                             "model": last["gate_l1_model"], "median_predictor": last["gate_l1_median_predictor"],
                             "mean_predictor": last["gate_l1_mean_predictor"], "impact_parameters": ip,
                             "per_feature": {n: {"model": mod[i], "median": med[i]} for i, n in enumerate(CONT_NAMES)}}
    out["validation_loss_by_epoch"] = {e: mine[e]["val"]["loss"] for e in sorted(mine)}
    out["particle_id"] = {"pass": last["id_acc"] > last["id_majority_share"],
                          "model": last["id_acc"], "majority": last["id_majority_share"]}
    m = probes(feats / "train" / "bestval", feats / "test" / "bestval")
    u = probes(feats / "train" / "init", feats / "test" / "init")
    out["pooled_probes"] = {"pass": m["acc188"] > u["acc188"] and m["rej90_bb_vs_cc"] > u["rej90_bb_vs_cc"],
                            "model": m, "untrained": u}
    same = {e: mine[e]["stream_sha256"] == theirs[e]["stream_sha256"] for e in mine if e in theirs}
    out["stream"] = {"pass": bool(same) and all(same.values()) and len(same) == len(mine), "epochs": same}
    out["all_pass"] = all(out[k]["pass"] for k in ("reconstruction", "particle_id", "pooled_probes", "stream"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=pathlib.Path)
    ap.add_argument("--features", required=True, type=pathlib.Path)
    ap.add_argument("--reference", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    res = gates(a.run_dir, a.features, a.reference)
    (a.run_dir / "smoke_gate.json").write_text(json.dumps(res, indent=1) + "\n")
    for k in ("reconstruction", "particle_id", "pooled_probes", "stream"):
        print(f"GATE {k}: {'PASS' if res[k]['pass'] else 'FAIL'} "
              f"{json.dumps({x: y for x, y in res[k].items() if x != 'pass'})}")
    print("SMOKE GATES", "PASSED" if res["all_pass"] else "FAILED")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

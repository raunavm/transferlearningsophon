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

--cfm: the gates of the flow-matching model (experiments/MTX/mpm_cfm.py; docs/ops/ssl_redecision_1219.txt, written
before its smoke), on run 1's first epochs (the smoke is run 1, stopped after epoch 1, then resumed iff all pass):
  g1 reconstruction  the detached diagnostic head's validation cross-entropy, in nats, below the marginal entropy of
                     the same rows' bins for each of the 7 targets, and for |d0| and |dz| (mirror bins summed) below
                     H(bin | pT decile of the masked particle) on the same rows (audit S4); all three recorded
  g2 flavour order   MEAN |tanh d0| of the CFM samples (EMA weights, 50-step midpoint, mapped back through the pinned
                     quantile table) of masked charged tracks in QCD jets (audit S3), passed by the user's rule
                     (20 Dec): n-weighted mean of bb and b above light by > 3 sigma, no adjacent pair inverted by
                     > 2 sigma, sigma_f = 0.25 / sqrt(n_f); the strict order bb > b > c > light and the targets'
                     means and medians on the same rows recorded beside it
  g3 particle ID     as gate 2 above
  g4 pooled probe    X->bb vs X->cc Rej90 on the mean particle token above the untrained network's, AND lower when the
                     four impact-parameter inputs (d0, d0err, dz, dzerr) are zeroed at probe time (extract_v2.py
                     --variants mqg: F/<split>/<tag>.mqg/), the probe refitted on the zeroed features: the drop
                     exceeds the untrained network's and twice its binomial uncertainty (audit S2)
  g5 stream          as gate 4 above
  g6 cost            measured GPU-h per epoch e (training + validation seconds, the slower epoch) on the card the
                     smoke ran on (recorded per epoch), and the arm's projection arm_epochs x e + other GPU-h within
                     the cap (user 20 Dec: no device pin; the budget is then enforced by metering)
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
    return rej_counts(sig, bkg, eff)[0]


def rej_counts(sig: np.ndarray, bkg: np.ndarray, eff: float = 0.9) -> tuple:
    """(rejection, background jets passing, background jets) at the threshold keeping `eff` of the signal."""
    thr = np.quantile(sig, 1.0 - eff)
    k, n = int(np.sum(bkg >= thr)), int(len(bkg))
    return (float("inf") if k == 0 else n / k), k, n


def rej_sigma(k: int, n: int) -> float:
    """Binomial uncertainty of the rejection n / k: sigma_p / p^2 with p = k / n, sigma_p = sqrt(p (1 - p) / n)."""
    if k == 0:
        return float("inf")
    p = k / n
    return float(np.sqrt(p * (1 - p) / n) / p ** 2)


def _load(d: pathlib.Path):
    return np.load(d / "pooled.npy").astype(np.float32), np.load(d / "label188.npy").astype(np.int64)


def probes(train: pathlib.Path, test: pathlib.Path, multiclass: bool = True) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    xa, ya = _load(train)
    xb, yb = _load(test)
    sc = StandardScaler().fit(xa)
    xa, xb = sc.transform(xa), sc.transform(xb)
    acc = None
    if multiclass:
        multi = LogisticRegression(C=PROBE_C, max_iter=PROBE_ITER).fit(xa, ya)
        acc = float(np.mean(multi.predict(xb) == yb))
    pa, pb = np.isin(ya, (BB, CC)), np.isin(yb, (BB, CC))
    binary = LogisticRegression(C=PROBE_C, max_iter=PROBE_ITER).fit(xa[pa], (ya[pa] == BB).astype(int))
    s = binary.decision_function(xb[pb])
    rej, k, n = rej_counts(s[yb[pb] == BB], s[yb[pb] == CC])
    return {"acc188": acc, "rej90_bb_vs_cc": rej, "n_bkg_pass": k, "n_bkg": n, "rej90_sigma": rej_sigma(k, n),
            "n_train": int(len(ya)), "n_test": int(len(yb)),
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


CFM_TARGETS = ("pt", "deta", "dphi", "d0", "d0err", "dz", "dzerr", "abs_d0", "abs_dz")   # mpm_cfm.TARGETS + |d0|, |dz|
CFM_PT_BASELINE = ("abs_d0", "abs_dz")             # g1 against H(bin | pT decile) for these, the marginal for the rest
FLAVOURS = ("bb", "b", "c", "light")                                                       # mpm_cfm.FLAVOURS
CFM_GATES = ("reconstruction", "flavour_order", "particle_id", "pooled_probes", "stream", "cost")
IP_DROP_SIGMAS = 2.0
# g2's rule (user 20 Dec, 3a; DECISIONS_LEDGER 20 Dec ~01:45, written before any gate value): a strict order fails a
# healthy model by chance (5% at half the true separation, 29% at a quarter). 0.25 = SD of |tanh d0| on charged
# particles (ipcheck_tokens.json target_sd_held abs_tanh_d0 = 0.248).
G2_SD = 0.25
G2_HEAVY_SIGMAS = 3.0
G2_INVERT_SIGMAS = 2.0


def flavour_rule(s: dict) -> dict:
    """g2: sigma_f = 0.25 / sqrt(n_f). PASS iff the n-weighted mean of bb and b exceeds light by more than 3 sigma of
    the difference AND no adjacent pair (bb, b), (b, c), (c, light) is inverted by more than 2 sigma of its
    difference. n_f = the masked charged tracks sampled in QCD jets of flavour f."""
    n = [int(s.get(f, {}).get("n") or 0) for f in FLAVOURS]
    m = [s.get(f, {}).get("sample_abs_d0_mean") for f in FLAVOURS]
    if None in m or min(n) <= 0:
        return {"pass": False, "reason": "a flavour has no samples", "n": dict(zip(FLAVOURS, n))}
    sig = [G2_SD / np.sqrt(k) for k in n]
    nh = n[0] + n[1]
    heavy = (n[0] * m[0] + n[1] * m[1]) / nh
    margin, margin_sigma = heavy - m[3], float(np.hypot(G2_SD / np.sqrt(nh), sig[3]))
    pairs = {f"{FLAVOURS[i]}-{FLAVOURS[i + 1]}": {"diff": m[i] - m[i + 1], "sigma": float(np.hypot(sig[i], sig[i + 1]))}
             for i in range(len(FLAVOURS) - 1)}
    inverted = [k for k, p in pairs.items() if -p["diff"] > G2_INVERT_SIGMAS * p["sigma"]]
    return {"pass": bool(margin > G2_HEAVY_SIGMAS * margin_sigma and not inverted), "n": dict(zip(FLAVOURS, n)),
            "heavy_mean": heavy, "heavy_minus_light": margin, "heavy_minus_light_sigma": margin_sigma,
            "heavy_minus_light_n_sigma": margin / margin_sigma, "adjacent": pairs, "inverted_beyond_2_sigma": inverted}


def ip_drop(m: dict, mz: dict, u: dict, uz: dict) -> dict:
    """g4's second half (audit S2): the trained trunk's Rej90 drop when the four impact-parameter inputs are zeroed
    exceeds the untrained trunk's drop AND twice its binomial uncertainty (the two Rej90 sigmas in quadrature, from
    the background jets passing each threshold)."""
    drop, drop_u = m["rej90_bb_vs_cc"] - mz["rej90_bb_vs_cc"], u["rej90_bb_vs_cc"] - uz["rej90_bb_vs_cc"]
    sigma = float(np.hypot(m["rej90_sigma"], mz["rej90_sigma"]))
    finite = all(np.isfinite(x) for x in (drop, drop_u, sigma))
    return {"pass": bool(finite and drop > drop_u and drop > IP_DROP_SIGMAS * sigma), "drop": drop,
            "drop_untrained": drop_u, "sigma": sigma, "n_sigma": drop / sigma if finite and sigma > 0 else None,
            "counts": {k: {"n_bkg_pass": r["n_bkg_pass"], "n_bkg": r["n_bkg"]}
                       for k, r in (("model", m), ("model_ip_zeroed", mz), ("untrained", u),
                                    ("untrained_ip_zeroed", uz))}}


def cfm_gates(run: pathlib.Path, feats: pathlib.Path, ref: pathlib.Path, n_epochs: int, cap: float,
              other_gpu_h: float, arm_epochs: int) -> dict:
    mine, theirs = epochs(run), epochs(ref)
    if sorted(mine) != list(range(n_epochs)):
        raise SystemExit(f"FATAL: {run} holds epochs {sorted(mine)}, the smoke is epochs 0-{n_epochs - 1}")
    last = mine[n_epochs - 1]["val"]
    out = {"epochs": sorted(mine), "val": last}
    # g1 (audit S4): |d0| and |dz| must beat what the masked particle's pT decile alone predicts
    d = last["diag"]
    per = {}
    for n in CFM_TARGETS:
        base = "cond_entropy_pt_decile_nats" if n in CFM_PT_BASELINE else "marginal_entropy_nats"
        per[n] = {"ce_nats": d[n]["ce_nats"], "marginal_entropy_nats": d[n]["marginal_entropy_nats"],
                  "cond_entropy_pt_decile_nats": d[n]["cond_entropy_pt_decile_nats"], "baseline": base,
                  "gain_nats": d[n][base] - d[n]["ce_nats"], "rows": d[n]["rows"]}
        per[n]["pass"] = d[n]["ce_nats"] < d[n][base]
    out["reconstruction"] = {"pass": all(v["pass"] for v in per.values()), "per_target": per}
    # g2 (audit S3): MEAN |tanh d0| of the CFM samples by flavour, passed by the user's rule (flavour_rule); the strict
    # order bb > b > c > light and the targets' order recorded beside it
    s = last["gate_samples"]
    mean = [s.get(f, {}).get("sample_abs_d0_mean") for f in FLAVOURS]
    true = [s.get(f, {}).get("true_abs_d0_mean") for f in FLAVOURS]

    def ordered(v):
        return None not in v and all(a > b for a, b in zip(v, v[1:]))
    rule = flavour_rule(s)
    out["flavour_order"] = {"pass": rule["pass"], "rule": rule, "strict_order_pass": ordered(mean),
                            "sample_mean_abs_d0": dict(zip(FLAVOURS, mean)),
                            "true_mean_abs_d0": dict(zip(FLAVOURS, true)), "true_order_holds": ordered(true),
                            "samples": s,
                            "weights": "EMA (0.999) copy of the velocity MLP, 50-step midpoint integration"}
    out["particle_id"] = {"pass": last["id_acc"] > last["id_majority_share"], "model": last["id_acc"],
                          "majority": last["id_majority_share"], "recall_per_class": last["id_recall_per_class"]}
    m = probes(feats / "train" / "bestval", feats / "test" / "bestval")
    u = probes(feats / "train" / "init", feats / "test" / "init")
    mz = probes(feats / "train" / "bestval.mqg", feats / "test" / "bestval.mqg", multiclass=False)
    uz = probes(feats / "train" / "init.mqg", feats / "test" / "init.mqg", multiclass=False)
    ipz = ip_drop(m, mz, u, uz)
    out["pooled_probes"] = {"pass": m["rej90_bb_vs_cc"] > u["rej90_bb_vs_cc"] and ipz["pass"], "ip_zeroed": ipz,
                            "model": m, "untrained": u, "model_ip_zeroed": mz, "untrained_ip_zeroed": uz}
    same = {e: mine[e]["stream_sha256"] == theirs[e]["stream_sha256"] for e in mine if e in theirs}
    out["stream"] = {"pass": bool(same) and all(same.values()) and len(same) == len(mine), "epochs": same}
    # g6: projected on the card measured (every epoch must record its card)
    per_epoch = {e: (mine[e]["train"]["seconds"] + mine[e]["val"]["seconds"]) / 3600 for e in sorted(mine)}
    devices = {k: mine[k].get("device") for k in sorted(mine)}
    recorded = all(devices.values())
    e = max(per_epoch.values())
    proj = arm_epochs * e + other_gpu_h
    out["cost"] = {"pass": recorded and proj <= cap, "gpu_h_per_epoch": per_epoch, "e": e, "arm_epochs": arm_epochs,
                   "other_gpu_h": other_gpu_h, "projection_gpu_h": proj, "cap_gpu_h": cap,
                   "devices": devices, "devices_recorded": recorded}
    out["all_pass"] = all(out[k]["pass"] for k in CFM_GATES)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=pathlib.Path)
    ap.add_argument("--features", required=True, type=pathlib.Path)
    ap.add_argument("--reference", required=True, type=pathlib.Path)
    ap.add_argument("--cfm", action="store_true", help="the flow-matching model's gates (g1-g6)")
    ap.add_argument("--epochs", type=int, default=2, help="--cfm: the smoke's epochs")
    ap.add_argument("--cap", type=float, default=None, help="--cfm: the arm's GPU-h cap")
    ap.add_argument("--other-gpu-h", type=float, default=None, help="--cfm: the arm's GPU-h outside pretraining")
    ap.add_argument("--arm-epochs", type=int, default=240, help="--cfm: pretraining epochs of the arm (3 x 80)")
    a = ap.parse_args(argv)
    if a.cfm:
        if a.cap is None or a.other_gpu_h is None:
            ap.error("--cfm needs --cap and --other-gpu-h")
        res = cfm_gates(a.run_dir, a.features, a.reference, a.epochs, a.cap, a.other_gpu_h, a.arm_epochs)
        (a.run_dir / "smoke_gate.json").write_text(json.dumps(res, indent=1) + "\n")
        for k in CFM_GATES:
            print(f"GATE {k}: {'PASS' if res[k]['pass'] else 'FAIL'} "
                  f"{json.dumps({x: y for x, y in res[k].items() if x != 'pass'})}")
        print("SMOKE GATES", "PASSED" if res["all_pass"] else "FAILED")
        return 0 if res["all_pass"] else 1
    res = gates(a.run_dir, a.features, a.reference)
    (a.run_dir / "smoke_gate.json").write_text(json.dumps(res, indent=1) + "\n")
    for k in ("reconstruction", "particle_id", "pooled_probes", "stream"):
        print(f"GATE {k}: {'PASS' if res[k]['pass'] else 'FAIL'} "
              f"{json.dumps({x: y for x, y in res[k].items() if x != 'pass'})}")
    print("SMOKE GATES", "PASSED" if res["all_pass"] else "FAILED")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

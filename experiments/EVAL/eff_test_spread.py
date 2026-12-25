"""Test-sample spread of the signal efficiency at 1% background efficiency (figure 2, table C2): the balanced JetClass-II
test jets are resampled with replacement within each class, the same resamples for every model and read-out, and the
efficiency is read off the ROC curve as experiments/FT/roc_points.curve does (np.interp(0.01, fpr, tpr)).

    python3 experiments/EVAL/eff_test_spread.py --out /data/results/eval/eff_test_spread.json

Output: {read-out: {pair: {"n_signal", "n_background", "sets": {set: {"mean", "sd_test"}},
"differences": {"a-b": {"mean", "sd_test"}}}}} in percentage points; mean over the set's runs, sd_test over the
resamples of that mean."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
READOUTS = {"Lin": "probe", "Attn": "attn", "Ft": "ft"}
PAIRS = ("bb_vs_cc", "qcd_b_vs_light")
SETS = {"L188": ("l188-s1", "l188-s2", "l188-s3"), "L162": ("l162-s1", "l162-s2", "l162-s3"),
        "R42_Q1": ("r42q1-s1", "r42q1-s2", "r42q1-s3"), "R16_Q1": ("r16q1-s1", "r16q1-s2", "r16q1-s3"),
        "RAND": ("rand2p1-s1", "rand2p2-s2", "rand2p3-s1", "rand2p4-s2", "rand2p5-s2"),
        "FLAV_F0": ("flavf0-s1", "flavf0-s2", "flavf0-s3"), "FLAV_F1R": ("flavf1r-s1", "flavf1r-s2", "flavf1r-s3"),
        "FLAV_F1": ("flavf1-s1", "flavf1-s2", "flavf1-s3")}
DIFFS = (("L188", "L162"), ("L162", "R42_Q1"), ("R42_Q1", "R16_Q1"), ("L188", "R16_Q1"), ("R42_Q1", "RAND"),
         ("FLAV_F1", "FLAV_F1R"), ("FLAV_F1R", "FLAV_F0"), ("FLAV_F1", "FLAV_F0"))
EPS_B = 0.01


def draws(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """(n, jets): how often each jet enters each resample, its class's count kept."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n, y.size), np.int32)
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        w[:, i] = rng.multinomial(i.size, np.full(i.size, 1 / i.size), size=n)
    return w


def eff(sig: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The signal efficiency (%) at EPS_B of each weighting of the jets (rows of w)."""
    o = np.argsort(-d, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(d[o])), d.size - 1]             # the last jet of each run of equal scores
    s = sig[o]
    out = []
    for r in w:
        r = r[o]
        tp, fp = np.r_[0, np.cumsum(r * s)[last]], np.r_[0, np.cumsum(r * ~s)[last]]
        out.append(100 * np.interp(EPS_B, fp / fp[-1], tp / tp[-1]))
    return np.array(out)


def summary(e: dict) -> dict:
    """e: {set: (1 + resamples,) mean efficiency over the set's runs, entry 0 the full sample}."""
    one = lambda v: {"mean": float(v[0]), "sd_test": float(np.std(v[1:], ddof=1))}      # noqa: E731
    return {"sets": {a: one(v) for a, v in e.items()},
            "differences": {f"{a}-{b}": one(e[a] - e[b]) for a, b in DIFFS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--resamples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("roc_points", REPO / "experiments/FT/roc_points.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    spec = importlib.util.spec_from_file_location("build_ft_budget_jobs", REPO / "scripts/build_ft_budget_jobs.py")
    bfb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bfb)
    cells = {**bfb.paper_cells("jc2b", 1_000_000), **bfb.flav_third_cells()}
    sides = rp.pair_sides188()
    y_ref, jets, res = None, {}, {w: {p: {} for p in PAIRS} for w in READOUTS}
    for w, mode in READOUTS.items():
        for arm, runs in SETS.items():
            acc = {p: [] for p in PAIRS}
            for run in runs:
                m = f"mtx-{run}"
                if mode == "ft":
                    c = pathlib.Path(cells[m]) / "features"
                    z, y = np.load(c / "logits.npy", mmap_mode="r"), np.load(c / "label188.npy").astype(np.int64)
                else:
                    z, y, _ = (rp.probe_logits188 if mode == "probe" else rp.attn_logits188)(m)
                if y_ref is None:
                    y_ref = y
                    for p in PAIRS:
                        s, b = (list(x) for x in sides[p])
                        i = np.flatnonzero(np.isin(y, s + b))
                        jets[p] = (i, np.isin(y[i], s), s, b,
                                   np.vstack([np.ones((1, i.size), np.int32), draws(y[i], a.resamples, a.seed)]))
                if not np.array_equal(y, y_ref):
                    raise SystemExit(f"FATAL: {m} {mode}: not the same test jets")
                for p, (i, sig, s, b, wt) in jets.items():
                    zi = np.asarray(z[i], dtype=np.float64)
                    d = rp._lse(zi[:, s]) - rp._lse(zi[:, b])
                    e = eff(sig, d, wt)
                    want = 100 * rp.curve(sig.astype(np.int64), d, s, b, "", None, pathlib.Path(__file__))[
                        "eps_s_at_eps_b_0.01"]
                    if abs(e[0] - want) > 1e-6:
                        raise SystemExit(f"FATAL: {m} {mode} {p}: {e[0]} here, {want} from roc_points.curve")
                    acc[p].append(e)
                print(f"{mode} {m}", flush=True)
            for p in PAIRS:
                res[w][p][arm] = np.mean(acc[p], 0)
    doc = {w: {p: {"n_signal": int(jets[p][1].sum()), "n_background": int((~jets[p][1]).sum()), **summary(e)}
               for p, e in v.items()} for w, v in res.items()}
    doc["resamples"], doc["seed"], doc["runs"] = a.resamples, a.seed, {k: [f"mtx-{r}" for r in v] for k, v in SETS.items()}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.rename(a.out)
    print("EFF TEST SPREAD COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

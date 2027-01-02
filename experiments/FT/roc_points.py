#!/usr/bin/env python3
"""Per-class ROC curves for the paper's ROC figures (ROC redesign, PI 2026-11-02): one JSON per
(family, model), background rejection 1/eps_B at each signal efficiency of a fine grid, with the
20-background-jet cut. ft_curves.py's outputs, grid and tests stay as they are; its readers and
discriminants are reused here.

  families (OUT_ROOT/<family>/<model>.json; the job writes <family>/DONE after the family)
    jc1_ft     fine-tuning on JetClass at 10^6 jets (pred.root): each of the nine signal classes
               against QCD on D = p_S/(p_S+p_QCD), p renormalised over the 10 classes (ParT Eq. 2)
    jc1_probe  the linear probes on JetClass at 10^6 (jc1_N1000000.npz), the same nine curves
    jc1_ft_ovr, jc1_probe_ovr  the same cells and probes, class against the rest (F6J, F6Jp, 2026-11-03): each
               of the ten classes against every other class on p_c, p renormalised over the 10 classes
               (keys: the class names, label_QCD first, then the nine signal classes)
    pairs      the linear probes on the class pairs of the balanced JetClass-II sets
               (jc2bal_pairs_<pair>.npz: P(signal), signal = the pair's first side)
    top_ft     fine-tuning on top tagging at the full set: softmax(logits)[1]
    qg_ft      ... on quark/gluon at the full set, Pythia ("qg") and Herwig ("qg_herwig")
    jc2_ovr    the linear probes on the balanced JetClass-II test set at 10^6, one-vs-rest:
               p_c against every other class, all 188 native classes (keys "0" ... "187")
    jc2_ft_ovr the same for fine-tuning at 10^6, softmax(logits) (2026-11-05)
    pairs_ft   fine-tuning on the balanced JetClass-II set at 10^6, the seven class pairs of the pair table
               (FT_PAIRS = mlst_results.PAIRS' keys, 2026-11-08), scored on the natural-composition test jets the
               pretraining heads' sculpting uses (the first 2,000,000 TEST2M jets: --head-root/<model>/
               head_outputs.npz, build_head_jobs.py ft_head_spec), on the jets of the pair's two sides:
               D = g_a/(g_a+g_b), g the summed softmax of a side's native classes (pair_sides: the linear probes'
               linear_probe_v2.native_pair_groups, and probe_bal.SIBLING_PAIRS); ranked by log(g_a/g_b) =
               logsumexp(z_a) - logsumexp(z_b), monotone in D and free of the float ties of D near 1. The head
               outputs must come from the cell's net_best_epoch_state.pt (sha256). Each doc records its
               source_tree (budget, budget_long or budget_long_fulldecay); the pretrained runs and the
               from-scratch seeds (scratch-s<k>, budget_long_fulldecay) go into the one pairs_ft directory.
    top_probe, qg_probe  the linear probes at the full sets, the "s" each file stores, with --ckpt naming
               the substitution of the missing inputs (2026-11-05); keys as top_ft and qg_ft
    pairs188_probe, pairs188_ft  the class pairs of both modes with one read-out on the same jets (PI 2026-11-21):
               the 188-way output on the class-balanced JetClass-II test set (at most 5,000 jets a class), ranked by
               log(g_a/g_b) = logsumexp(z_a) - logsumexp(z_b), z the 188 logits: the v5 linear probe's, recomputed in
               float64 from its saved coefficients and scaler on the stored test features (the saved p is float16);
               the fine-tuned cell's at each row's recorded rate (build_ft_budget_jobs.paper_cells, 1e6). PAIRS188:
               the pair table's pairs and the two pre-registered pairs that were missing (X->bb vs X->YY->bbbb,
               X->YY->bbqq vs X->YY->cq tau_h nu). The dedicated two-class pair probes (pairs) leave the paper.
    pairs188_pooled  the same pairs from the linear probe on the mean particle token (pooled_probe.py), its 188
               logits recomputed as the class token's (probe_logits188 pooled=True).
    pairs188_attn  the same pairs from the attentive probe's 188 logits (experiments/EVAL/attentive_probe.py,
               ATTN_ROOT/<model>/test_logits.npz, float16; LEDGER 2026-12-18 ~22:0x, 3), on the same test jets; any
               model of that job (paper runs, initbn-s<k>, mtx-mpmcfm-s<k>). pairs188 --mode ft also takes the
               self-supervised runs (SSL_RUNS, mtx-mpmcfm-s<k>): their JetClass-II cell at 10^6 of build_ft_budget_jobs.ssl_readout_cells,
               checked against budget_metrics.py --expect-ssl's read-out (SSL_FT_METRICS); written apart from the
               supervised cells, --out-dir .../pairs188_ft_ssl.

ROC AND THE CUT. fpr, tpr = roc_curve(y, D, drop_intermediate=False) with fps = rint(fpr N_B);
eps_B at each grid point by linear interpolation (ft_curves' convention), rejection 1/eps_B (null
where eps_B = 0, never capped). The cut is the first ROC vertex at which at least MIN_BKG_PASS
background jets pass (more than 20 only with tied scores): every grid point at or above its eps_S
has at least 20 background jets behind it, and a reader draws only those. The cut is null when no
vertex below full signal efficiency reaches 20 background jets (the curve lies beyond the limit at
every eps_S the grid holds). The grid stops at 0.9999: interpolating at eps_S = 1 returns the last
vertex, eps_B = 1.

Every file is written whole (tmp + os.replace) and a file that exists is skipped, never
overwritten, so a retried pod resumes; one that lacks a curve its inputs now give is refused, since
skipping it would leave the curve out silently. A --files name without a wildcard must exist for
every model (2026-11-03: a pair missing from one --probs-root was dropped without a word). --out-dir must be OUT_ROOT/<family>[_<variant>] (or <--allow-out>/<family>
in tests).

    python3 experiments/FT/roc_points.py ft --family jc1_ft --tree /data/results/ft_v2/best70/leg2 \\
        --task jc1 --n 1000000 --inits l188-s1 ... --out-dir /data/results/ft_v2/curves_v2/jc1_ft
    python3 experiments/FT/roc_points.py probes --family pairs \\
        --probs-root .../fits_v4_probs .../fits_v4_sib_probs --fits-root .../fits_v4 .../fits_v4_sib \\
        --files 'jc2bal_pairs_*' --models mtx-l188-s1 ... --out-dir /data/results/ft_v2/curves_v2/pairs
    python3 experiments/FT/roc_points.py ft --family pairs_ft --tree /data/results/ft_v2/budget/leg_jc2b \
        --task jc2b --n 1000000 --inits l188-s1 ... --out-dir /data/results/ft_v2/curves_v2/pairs_ft
    python3 experiments/FT/roc_points.py pairs188 --mode attn --models mtx-l188-s1 ... initbn-s1 ... mtx-mpmcfm-s1 ... \
        --out-dir /data/results/ft_v2/curves_v2/pairs188_attn
    python3 experiments/FT/roc_points.py pairs188 --mode ft --models mtx-mpmcfm-s1 mtx-mpmcfm-s2 mtx-mpmcfm-s3 \
        --out-dir /data/results/ft_v2/curves_v2/pairs188_ft_ssl
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import functools
import hashlib
import importlib.util
import json
import os
import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FC = _load("ft_curves", "experiments/FT/ft_curves.py")       # cell readers, versus/summed, write_json
LP, BM = FC.LP, FC.BM
PB = _load("probe_bal", "experiments/EVAL/probe_bal.py")     # SIBLING_PAIRS

OUT_ROOT = pathlib.Path("/data/results/ft_v2/curves_v2")
EPS_GRID = tuple(round(0.001 * i, 3) for i in range(1, 11)) + tuple(round(0.015 + 0.005 * i, 3) for i in range(197))
# PI 2026-11-19: up to 0.9999, for JetClass's leptonic classes against QCD (H->lvqq', t->blv), whose curves lie above
# 0.97 (fine-tuned t->blv above 0.996): Figs. 6 and 7 draw them on an axis from 0.95 to 1
EPS_GRID += (0.996, 0.997, 0.998, 0.999, 0.9995, 0.9999)
MIN_BKG_PASS = 20               # the fewest background jets behind a drawn point (mlst_v4.JC1_MIN_BKG)
FT_TASK = {"jc1_ft": "jc1", "jc1_ft_ovr": "jc1", "top_ft": "top", "qg_ft": "qg", "jc2_ft_ovr": "jc2b",
           "pairs_ft": "jc2b"}     # the fine-tuning families and their task
# the nine JetClass signal classes in the paper table's order (mlst_v4.JC1_COLS)
JC1_SIGNALS = ("label_Hbb", "label_Hcc", "label_Hgg", "label_H4q", "label_Hqql", "label_Tbqq", "label_Tbl",
               "label_Wqq", "label_Zqq")
JC1_OVR = ("label_QCD",) + JC1_SIGNALS      # the ten curves of the class-against-the-rest families
DISCR = {"jc1": "p_S/(p_S+p_QCD), p renormalised over the 10 classes (ParT Eq. 2)",
         "binary": "softmax(logits)[1]",
         "pairs": "binary linear probe P(signal)",
         "jc2_ovr": "p_c, one-vs-rest: background = every other class of the balanced test set",
         "jc1_ovr": "p_c, p renormalised over the 10 classes, one-vs-rest: background = every other class",
         "pairs_ft": "g_a/(g_a+g_b), g = summed softmax of a side's classes; ranked by logsumexp(z_a) - logsumexp(z_b)",
         "pairs188": "g_a/(g_a+g_b), g = the summed 188-way softmax of a side's classes; ranked by logsumexp(z_a) - "
                     "logsumexp(z_b)"}
FT_MANIFEST_KEYS = ("subset", "ft_seed", "lr", "head_lr_mult", "recipe", "gpu_device_name")
PAIR_SIDES = {**LP.PAIRS, **LP.QCD_PAIRS, **PB.SIBLING_PAIRS}
# the pairs of the pair table (mlst_results.PAIRS, in its order; signal first)
FT_PAIRS = ("bc_vs_bq_cs", "bb_vs_cc", "bbqq_vs_ccqq", "ee_vs_mm", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
# PI 2026-11-21: the pairs of both modes from the 188-way output; the two pre-registered pairs added
EXTRA_PAIRS = {"bb_vs_bbbb": (("label_X_bb",), ("label_X_YY_bbbb",)),
               "bbqq_vs_cqtauhv": (("label_X_YY_bbqq",), ("label_X_YY_cqtauhv",)),
               # user 2026-12-15 (RW-C 1a): X->gg vs X->qq of the pair table, whose binary probe tests on these jets
               "gg_vs_qq": (("label_X_gg",), ("label_X_qq",))}
PAIRS188 = FT_PAIRS + tuple(EXTRA_PAIRS)
PROBE_BAL = pathlib.Path("/data/results/eval/v2_linprobe_bal")
POOL_BAL = pathlib.Path("/data/results/eval/v2_pooled_bal")      # build_jc2bal_jobs.POOL_ROOT
FT_HEAD_ROOT = pathlib.Path("/data/results/eval/v2_ft_head")     # build_head_jobs.FT_HEAD_ROOT
FT_CKPT = "net_best_epoch_state.pt"
# the one-rule read-out (FIXED_N cells) the tables print, keyed by path below the tree's root
FT_METRICS = functools.cache(lambda: json.loads(pathlib.Path("/data/results/ft_v2/fixed/fixed_metrics.json").read_text()))
# the self-supervised runs (configs/arms/v2_ssl_runs.txt) and their cells (build_ft_budget_jobs SSL_*): their read-out,
# keyed leg_jc2b/<run without mtx->/N<N>/s1
SSL_RUNS = tuple(ln.strip() for ln in (REPO / "configs" / "arms" / "v2_ssl_runs.txt").read_text().splitlines()
                 if ln.strip() and not ln.startswith("#"))
# (the draft holds the largest samples alone: build_ft_budget_jobs.SSL_NOT_READ)
SSL_FT_METRICS = functools.cache(lambda: json.loads(next(p for f in ("ssl_metrics.json", "ssl_metrics_draft.json") if (
    p := pathlib.Path("/data/results/ft_v2/ssl") / f).exists()).read_text()))
# the matching branches of the runs with generator matching, fine-tuned beside the label-only models (build_gen_eval_jobs)
GEN_RUN, GEN_CELL = re.compile(r"mtx-(l188|r16q1)gcont-s\d"), "/data/results/ft_v2/fixed_rate/leg_jc2b/{}/N1000000/s1"
ATTN_ROOT = pathlib.Path("/data/results/eval/v2_attn")      # attentive_probe.py --out (build_jc2bal_jobs.ATTN_ROOT)
CKPTS = {"init": "init", "init_bn": "initbn"}   # an untrained trunk's checkpoint -> its model name prefix
SIZE = re.compile(r"_N(\d+)$")


@functools.lru_cache(maxsize=None)        # one source file serves every curve of a model
def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def curve(y: np.ndarray, d: np.ndarray, signal, background, discriminant: str, n_train, source: pathlib.Path) -> dict:
    """One ROC curve (y = 1 signal) on the grid, with the cut; see the docstring."""
    from sklearn.metrics import auc, roc_curve
    y = np.asarray(y).astype(np.int64)
    n_s, n_b = int((y == 1).sum()), int((y == 0).sum())
    if n_s == 0 or n_b == 0 or n_s + n_b != y.size:
        raise SystemExit(f"FATAL: {source}: {n_s} signal and {n_b} background jets of {y.size}")
    fpr, tpr, _ = roc_curve(y, d, drop_intermediate=False)
    fps = np.rint(fpr * n_b)
    eps_b = np.interp(np.asarray(EPS_GRID, dtype=np.float64), tpr, fpr)
    hit = np.flatnonzero(fps >= MIN_BKG_PASS)
    i = int(hit[0]) if hit.size else None
    cut = None if i is None or tpr[i] >= 1.0 else {
        "eps_s": float(tpr[i]), "eps_b": float(fpr[i]), "rejection": float(1.0 / fpr[i]), "n_bkg_pass": int(fps[i])}
    return {"signal": list(signal), "background": list(background), "discriminant": discriminant,
            "n_signal": n_s, "n_background": n_b, "n_train": n_train, "auc": float(auc(fpr, tpr)),
            "rejection": [float(1.0 / e) if e > 0 else None for e in eps_b],
            "n_bkg_pass": np.rint(eps_b * n_b).astype(int).tolist(), "cut": cut,
            "n_bkg_pass_full_eff": int(fps[np.flatnonzero(tpr >= 1.0)[0]]),
            # user 2026-12-15 (RW-C 1a): the signal efficiency at 1% background efficiency (the metric of 4.4)
            "eps_s_at_eps_b_0.01": float(np.interp(0.01, fpr, tpr)),
            "label_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
            "source": {"file": str(source), "sha256": sha256(source)}}


def seed_of(model: str) -> int:
    return int(model.rsplit("-s", 1)[1])


def curve_doc(family: str, model: str, method: str, checkpoint, ft_manifest, curves: dict) -> dict:
    return {"family": family, "model": model, "seed": seed_of(model), "method": method, "checkpoint": checkpoint,
            "ft_manifest": ft_manifest, "script": "experiments/FT/roc_points.py",
            "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
            "repo_ref": os.environ.get("REPO_REF"), "eps_grid": list(EPS_GRID), "min_bkg_pass": MIN_BKG_PASS,
            "curves": curves}


def jc1_scores(p: np.ndarray, names, source: pathlib.Path) -> np.ndarray:
    """p renormalised over the 10 classes, its columns checked against JetClass's order."""
    if list(names) != list(LP.JC1_CLASSES):
        raise SystemExit(f"FATAL: {source}: JetClass columns {list(names)} are not {list(LP.JC1_CLASSES)}")
    p = p.astype(np.float64)
    return p / p.sum(1, keepdims=True)


def jc1_curves(p: np.ndarray, y: np.ndarray, names, n_train, source: pathlib.Path) -> dict:
    """The nine signal classes against QCD; p renormalised over the 10 classes."""
    p = jc1_scores(p, names, source)
    qcd = list(names).index("label_QCD")
    bkg = FC.summed(p, y, (qcd,))
    out = {}
    for s in JC1_SIGNALS:
        t, d = FC.versus(p, y, list(names).index(s), bkg)
        out[s] = curve(t, d, [s], ["label_QCD"], DISCR["jc1"], n_train, source)
    return out


def jc1_ovr_curves(p: np.ndarray, y: np.ndarray, names, n_train, source: pathlib.Path) -> dict:
    """Each of the ten classes against every other class, on p_c; p renormalised over the 10 classes."""
    p = jc1_scores(p, names, source)
    col = {c: list(names).index(c) for c in JC1_OVR}
    return {c: curve(y == col[c], p[:, col[c]], [c], ["every other class"], DISCR["jc1_ovr"], n_train, source)
            for c in JC1_OVR}


def native_names() -> dict:
    with (REPO / "configs" / "labelmaps" / "rung_label_maps.v1.csv").open() as f:
        return {int(r["jet_label"]): r["class_name"] for r in csv.DictReader(f)}


def ovr_curves(p: np.ndarray, y: np.ndarray, n_train, source: pathlib.Path) -> dict:
    """Each native class present against every other class of the test set, on p_c."""
    if p.ndim != 2 or p.shape != (y.size, LP.DATASETS["jc2_188"][0]):
        raise SystemExit(f"FATAL: {source}: scores {p.shape} for {y.size} jets, not the 188-class task")
    p = p.astype(np.float64)
    p /= p.sum(1, keepdims=True)
    names = native_names()
    return {str(c): curve((y == c).astype(np.int64), p[:, c], [names[int(c)]], ["every other class"],
                          DISCR["jc2_ovr"], n_train, source) for c in np.unique(y)}


def _lse(z: np.ndarray) -> np.ndarray:
    m = z.max(1)
    return m + np.log(np.exp(z - m[:, None]).sum(1))


def pair_sides() -> dict:
    """{pair: (signal native classes, background native classes)} of FT_PAIRS, as the linear probes define them."""
    nat = {v: k for k, v in native_names().items()}
    sides = {**LP.native_pair_groups(native_names()),
             **{k: tuple(tuple(nat[c] for c in s) for s in v) for k, v in PB.SIBLING_PAIRS.items()}}
    return {k: sides[k] for k in FT_PAIRS}


def pair_sides188() -> dict:
    """{pair: (signal native classes, background native classes)} of PAIRS188."""
    nat = {v: k for k, v in native_names().items()}
    missing = [c for a, b in EXTRA_PAIRS.values() for c in a + b if c not in nat]
    if missing:
        raise SystemExit(f"FATAL: no native class {missing}")
    sides = {**LP.native_pair_groups(native_names()),
             **{k: tuple(tuple(nat[c] for c in side) for side in v) for k, v in {**PB.SIBLING_PAIRS, **EXTRA_PAIRS}.items()}}
    return {k: sides[k] for k in PAIRS188}


def pair188_curves(z: np.ndarray, y: np.ndarray, n_train, source: pathlib.Path) -> dict:
    """Each pair of PAIRS188 on its two sides' jets, ranked by logsumexp(z_a) - logsumexp(z_b) of 188 logits."""
    if z.shape != (y.size, LP.DATASETS["jc2_188"][0]):
        raise SystemExit(f"FATAL: {source}: logits {z.shape} for {y.size} jets, not the 188-class task")
    names, out = native_names(), {}
    for key, (a, b) in pair_sides188().items():
        a, b = list(a), list(b)
        m = np.isin(y, a) | np.isin(y, b)
        zm = z[m].astype(np.float64)
        out[key] = curve(np.isin(y[m], a).astype(np.int64), _lse(zm[:, a]) - _lse(zm[:, b]), [names[c] for c in a],
                         [names[c] for c in b], DISCR["pairs188"], n_train, source)
    return out


def probe_logits188(model: str, ck: str = "best70", pooled: bool = False) -> tuple:
    """(188 logits in float64, true classes, source) of a v5 linear probe on the balanced JetClass-II test jets:
    recomputed in float64 from the saved coefficients, intercept and scaler on the stored test features (as
    experiments/EVAL/perclass_recall.probe_pred), a class the probe never saw at -inf; its argmax accuracy must equal
    the fit's stored accuracy. pooled: the same probe on the mean particle token (experiments/EVAL/pooled_probe.py,
    POOL_BAL: fits_probs, fits, pooled.npy)."""
    root, probs, fits, feat = ((POOL_BAL, "fits_probs", "fits", "pooled.npy") if pooled
                               else (PROBE_BAL, "fits_v5_probs", "fits_v5", "features.npy"))
    npz = root / probs / model / ck / "jc2bal_N1000000.npz"
    fdir = root / model / "jc2bal" / "test" / ck
    fit = root / fits / f"{model}.json"
    d = np.load(npz)
    y = np.load(fdir / "label188.npy").astype(np.int64)
    x = np.load(fdir / feat, mmap_mode="r")
    if not (np.array_equal(d["rows"], np.arange(y.size)) and np.array_equal(d["y"].astype(np.int64), y)):
        raise SystemExit(f"FATAL: {npz} and {fdir} do not hold the same test jets in order")
    k = LP.DATASETS["jc2_188"][0]
    z = np.full((y.size, k), -np.inf, np.float64)     # float64 as the fit: float32 flips the argmax of a few jets
    cols = d["classes"].astype(np.int64)
    for i in range(0, y.size, 200_000):
        a = np.asarray(x[i:i + 200_000], dtype=np.float32).copy()
        a -= d["scaler_mean"]
        a /= d["scaler_scale"]
        z[i:i + 200_000, cols] = a.astype(np.float64) @ d["coef"].T + d["intercept"]
    stored = json.loads(fit.read_text())["cells"][ck]["jc2bal"]["1000000"]["accuracy"]
    if abs(stored * y.size - int((z.argmax(1) == y).sum())) > 0.5:
        raise SystemExit(f"FATAL: {model}: the recomputed probe's accuracy is not the fit's {stored}")
    return z, y, npz


def attn_logits188(model: str) -> tuple:
    """(the attentive probe's 188 logits, float16, true classes, source) on the balanced JetClass-II test jets. float16
    keeps the order of the float32 logits the probe scored with except at ties, so its argmax may differ from theirs only
    on jets whose top float16 logit is tied: the accuracy in metrics.json must be met within that many jets."""
    d = ATTN_ROOT / model
    m = json.loads((d / "metrics.json").read_text())
    f = np.load(d / "test_logits.npz")
    y, z = f["y"].astype(np.int64), f["logits"]
    if not np.array_equal(f["rows"], np.arange(y.size)) or m["n_test"] != y.size \
            or hashlib.sha256(y.astype(np.int16).tobytes()).hexdigest() != m["test_label188_sha256"]:
        raise SystemExit(f"FATAL: {d}: test_logits.npz is not the jets of its metrics.json in order")
    top = z.max(1)
    tied = int(((z == top[:, None]).sum(1) > 1).sum())
    if abs(int((z.argmax(1) == y).sum()) - m["test_accuracy"] * y.size) > tied + 0.5:
        raise SystemExit(f"FATAL: {model}: the stored logits give accuracy {np.mean(z.argmax(1) == y)}, metrics.json "
                         f"{m['test_accuracy']} ({tied} jets tied)")
    return z, y, d / "test_logits.npz"


def run_pairs188(a, odir: pathlib.Path) -> None:
    """pairs188_probe / pairs188_ft / pairs188_attn: every model, the same balanced test jets in each mode (labels and
    jet pT)."""
    ref = PROBE_BAL / "mtx-l188-s1" / "jc2bal" / "test" / "best70"
    y_ref = np.load(ref / "label188.npy").astype(np.int64)
    if a.mode == "ft":
        spec = importlib.util.spec_from_file_location("build_ft_budget_jobs", REPO / "scripts/build_ft_budget_jobs.py")
        bfb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bfb)
        third = bfb.flav_third_cells() | {m: GEN_CELL.format(m.removeprefix("mtx-")) for m in a.models if GEN_RUN.fullmatch(m)}
        cells = {m: pathlib.Path(c) for m, c in {**bfb.paper_cells("jc2b", 1_000_000), **third}.items()}
        if any(m in SSL_RUNS for m in a.models):
            cells.update({f"mtx-{k.split('/')[1]}": pathlib.Path(c) for k, c in bfb.ssl_readout_cells().items()
                          if k.startswith("leg_jc2b/") and k.endswith("/N1000000/s1")})
    for model in a.models:
        out = odir / f"{model}.json"
        if out.exists():
            continue
        if a.mode == "probe":
            ck = "init" if model.startswith("init-") else "best70"        # the random network's checkpoint (CKPTS)
            z, y, src = probe_logits188(model, ck)
            method, man = "linear probe on the frozen features, 188-way output", None
        elif a.mode == "pooled":
            ck = "best70"
            z, y, src = probe_logits188(model, ck, pooled=True)
            method, man = "linear probe on the frozen mean particle token, 188-way output", None
        elif a.mode == "attn":
            ck = "init_bn" if model.startswith("initbn-") else "best70"     # build_jc2bal_jobs.attn_models
            z, y, src = attn_logits188(model)
            method, man = "attentive probe on the frozen particle tokens, 188-way output", None
        else:
            if model not in cells:
                raise SystemExit(f"FATAL: {model}: no JetClass-II cell at 10^6 (a self-supervised row not settled?)")
            cell = cells[model]
            if not (cell / "DONE").exists():
                raise SystemExit(f"FATAL: {cell} not finished")
            src = cell / "features" / "logits.npy"
            z, y = np.load(src), np.load(cell / "features" / "label188.npy").astype(np.int64)
            method, ck, man = "fine-tuned, 188-way output", FT_CKPT, ft_manifest(cell)
            # the logits are those of the paper's cell: their accuracy is the one the tables print (fixed_metrics)
            if model in SSL_RUNS:
                rec = SSL_FT_METRICS()["cells"][f"leg_jc2b/{model[len('mtx-'):]}/N1000000/s1"]
                if rec["dir"] != str(cell):
                    raise SystemExit(f"FATAL: {model}: the read-out scored {rec['dir']}, not {cell}")
                want = rec["accuracy"]
            elif model in third:       # not in fixed_metrics; the attempt that trained the cell scored its own logits
                want = float(np.mean(z.argmax(1) == y))
            else:
                rel = re.search(r"(leg_[^/]+/.+)$", str(cell)).group(1)
                want = FT_METRICS()["cells"][rel]["accuracy"]
            if abs(float(np.mean(z.argmax(1) == y)) - want) > 1e-9:
                raise SystemExit(f"FATAL: {model}: logits give accuracy {np.mean(z.argmax(1) == y)}, metrics {want}")
        if not np.array_equal(y, y_ref):
            raise SystemExit(f"FATAL: {model}: not the balanced test jets of the probes ({ref})")
        FC.write_json(out, curve_doc(a.family, model, method, ck, man, pair188_curves(z, y, None, src)))
        print(f"  {out}", flush=True)
    (odir / "DONE").touch()


def pair_ft_curves(z: np.ndarray, y: np.ndarray, n_train, source: pathlib.Path) -> dict:
    """Each pair of FT_PAIRS on its two sides' jets, ranked by logsumexp(z_a) - logsumexp(z_b) of the
    188 class logits (monotone in D = g_a/(g_a+g_b), g the summed softmax of a side)."""
    if z.ndim != 2 or z.shape != (y.size, LP.DATASETS["jc2_188"][0]):
        raise SystemExit(f"FATAL: {source}: logits {z.shape} for {y.size} jets, not the 188-class task")
    names = native_names()
    out = {}
    for key, (a, b) in pair_sides().items():
        a, b = list(a), list(b)
        m = np.isin(y, a) | np.isin(y, b)
        zm = z[m].astype(np.float64)
        out[key] = curve(np.isin(y[m], a).astype(np.int64), _lse(zm[:, a]) - _lse(zm[:, b]), [names[c] for c in a],
                         [names[c] for c in b], DISCR["pairs_ft"], n_train, source)
    return out


def ft_head(head_root: pathlib.Path, model: str, cell: pathlib.Path) -> tuple:
    """(directory, manifest) of a fine-tuned cell's outputs on the natural-composition test jets
    (head_outputs.npz): 188 class outputs and no regression, from this cell's FT_CKPT (sha256), or FATAL."""
    d = head_root / model
    man = json.loads((d / "manifest.json").read_text())
    if man.get("checkpoint_sha256") != sha256(cell / FT_CKPT):
        raise SystemExit(f"FATAL: {d} is not the head output of {cell / FT_CKPT}")
    if man.get("num_classes") != 188 or man.get("num_reg"):
        raise SystemExit(f"FATAL: {d}: {man.get('num_classes')} classes + {man.get('num_reg')} regression, not 188 + 0")
    return d, man


def source_tree(cell: pathlib.Path) -> str:
    """The fine-tuning tree of a cell <root>/<leg>/<init>/N<N>/s<S>: budget, budget_long or budget_long_fulldecay."""
    return cell.parents[3].name


def ft_cells(tree: pathlib.Path, n: int, inits) -> list:
    """[(init, seed, cell)] of every DONE cell at N=n (of these inits; ft_curves.discover's rules,
    on these cells only): a requested init with none is fatal, a cell trained to NaN is fatal."""
    out = []
    for cell in sorted(tree.glob(f"*/N{n}/s*")):
        init = cell.parent.parent.name
        if not cell.is_dir() or ".partial." in cell.name or cell.name.endswith(".lock") or (inits and init not in inits):
            continue
        if not (cell / "DONE").exists():
            print(f"  not finished, skipped: {cell}", flush=True)
            continue
        if BM.diverged(cell):
            raise SystemExit(f"FATAL: {cell} trained to a NaN loss; not a result")
        out.append((init, cell.name, cell))
    have = {i for i, _, _ in out}
    if not out or (inits and set(inits) - have):
        raise SystemExit(f"FATAL: no DONE cell at N{n} under {tree} for {sorted(set(inits or ()) - have) or 'any init'}")
    for init in have:
        if not init.startswith("scratch") and sum(i == init for i, _, _ in out) > 1:
            raise SystemExit(f"FATAL: {init} has more than one fine-tuning at N{n}; one per pretraining run")
    return out


def ft_manifest(cell: pathlib.Path):
    f = cell / "ft_manifest.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    return {k: m.get(k) for k in FT_MANIFEST_KEYS}


def ft_cell_curves(task: str, cell: pathlib.Path, n: int, ovr: bool = False) -> dict:
    if task == "jc2b":
        logits = np.load(cell / "features" / "logits.npy").astype(np.float64)
        logits -= logits.max(1, keepdims=True)
        return ovr_curves(np.exp(logits), np.load(cell / "features" / "label188.npy").astype(np.int64), n,
                          cell / "features" / "logits.npy")
    if task == "jc1":
        _, y, p, names = FC.cell_scores(cell, "jc1")
        return (jc1_ovr_curves if ovr else jc1_curves)(p, y, names, n, cell / "pred.root")
    out = {}
    for test_set in ("pythia", "herwig") if task == "qg" else ("pythia",):
        _, y, s, _ = FC.cell_scores(cell, task, test_set)
        out[task if test_set == "pythia" else "qg_herwig"] = curve(
            y, s, [BM.SIGNAL[task][1][BM.SIGNAL_COLUMN]], [BM.SIGNAL[task][1][1 - BM.SIGNAL_COLUMN]],
            DISCR["binary"], n, cell / "features" / BM.TEST_FILES[test_set][0])
    return out


def out_dir(path: pathlib.Path, family: str, allow) -> pathlib.Path:
    roots = [OUT_ROOT.resolve()] + ([allow.resolve()] if allow else [])
    p = path.resolve()
    # <family>_<variant> holds a second set of the same family (pairs_sib2, jc2_ft_ovr_long)
    if not (p.name == family or p.name.startswith(family + "_")) or p.parent not in roots:
        raise SystemExit(f"FATAL: --out-dir {path} is not {OUT_ROOT}/{family}[_<variant>]; this script writes there only")
    return p


def run_ft(a, odir: pathlib.Path) -> None:
    task = FT_TASK[a.family]
    if a.task != task:
        raise SystemExit(f"FATAL: family {a.family} is task {task}, not {a.task}")
    if task in ("top", "qg"):
        BM.check_label_order(task)
    for init, seed, cell in ft_cells(a.tree, a.n, a.inits):
        model = f"{init}-{seed}" if init.startswith("scratch") else f"mtx-{init}"
        path = odir / f"{model}.json"
        if path.exists():
            print(f"skip {path}: exists", flush=True)
            continue
        if a.family == "pairs_ft":
            src = ft_head(a.head_root, model, cell)[0] / "head_outputs.npz"
            z = np.load(src)
            curves = pair_ft_curves(z["logits"], z["label188"].astype(np.int64), a.n, src)
        else:
            curves = ft_cell_curves(task, cell, a.n, a.family == "jc1_ft_ovr")
        doc = curve_doc(a.family, model, "fine-tuning", None if init.startswith("scratch") else "best70",
                        ft_manifest(cell), curves)
        FC.write_json(path, {**doc, "source_tree": source_tree(cell)} if a.family == "pairs_ft" else doc)


def pair_n_train(fits_roots, model_dir: str, ckpt: str, pair: str, cache: dict) -> int:
    """The pair's training jets from its fit file (<fits-root>/<model>.json)."""
    for root in fits_roots:
        f = root / f"{model_dir}.json"
        if f not in cache:
            cache[f] = json.loads(f.read_text()) if f.exists() else {}
        rec = cache[f].get("cells", {}).get(ckpt, {}).get("jc2bal_pairs", {}).get(pair)
        if rec is not None:
            return int(rec["n_train"])
    raise SystemExit(f"FATAL: no fit of {model_dir} {ckpt} pair {pair} under {[str(r) for r in fits_roots]}")


def probe_curves(family: str, f: pathlib.Path, model_dir: str, ckpt: str, fits_roots, cache: dict) -> dict:
    z = np.load(f)
    y = z["y"].astype(np.int64)
    if family == "pairs":
        pair = f.stem.removeprefix("jc2bal_pairs_")
        if pair not in PAIR_SIDES:
            raise SystemExit(f"FATAL: {f}: unknown pair {pair}")
        side = lambda v: [v] if isinstance(v, str) else list(v)
        sig, bkg = PAIR_SIDES[pair]
        return {pair: curve(y, z["s"].astype(np.float64), side(sig), side(bkg), DISCR["pairs"],
                            pair_n_train(fits_roots, model_dir, ckpt, pair, cache), f)}
    n = int(SIZE.search(f.stem).group(1))
    if family == "jc1_probe":
        return jc1_curves(z["p"], y, LP.JC1_CLASSES, n, f)
    if family == "jc1_probe_ovr":
        return jc1_ovr_curves(z["p"], y, LP.JC1_CLASSES, n, f)
    if family in ("top_probe", "qg_probe"):
        task = "top" if family == "top_probe" else "qg"
        return {f.stem.removesuffix(f"_N{n}"): curve(y.astype(np.int64), z["s"].astype(np.float64), [BM.SIGNAL[task][1][BM.SIGNAL_COLUMN]],
                                                      [BM.SIGNAL[task][1][1 - BM.SIGNAL_COLUMN]], DISCR["pairs"], n, f)}
    return ovr_curves(z["p"], y, n, f)


def run_probes(a, odir: pathlib.Path) -> None:
    models = a.models or sorted({d.name for r in a.probs_root for d in r.iterdir() if d.is_dir()})
    cache = {}
    for md in models:
        for ckpt in ("init", "init_bn") if md.startswith("init-") else (a.ckpt,):
            model = f"{CKPTS[ckpt]}-{md.removeprefix('init-')}" if ckpt in CKPTS else md
            files = {}
            for root in a.probs_root:
                for f in sorted((root / md / ckpt).glob("*.npz")):
                    if any(fnmatch.fnmatch(f.stem, pat) for pat in a.files):
                        if f.name in files:
                            raise SystemExit(f"FATAL: {f.name} of {md} {ckpt} is in two --probs-roots")
                        files[f.name] = f
            missing = [pat for pat in a.files if not any(c in pat for c in "*?[") and f"{pat}.npz" not in files]
            if missing and (files or a.models):
                raise SystemExit(f"FATAL: no {missing} of {md} {ckpt} under {[str(r) for r in a.probs_root]}")
            if not files:
                if a.models:
                    raise SystemExit(f"FATAL: no {a.files} of {md} {ckpt} under {[str(r) for r in a.probs_root]}")
                continue
            path = odir / f"{model}.json"
            if path.exists():
                have = set(json.loads(path.read_text())["curves"])
                if a.family == "pairs" and (lack := {f.stem.removeprefix("jc2bal_pairs_") for f in files.values()} - have):
                    raise SystemExit(f"FATAL: {path} exists without the curves {sorted(lack)}; move it aside to rewrite it")
                print(f"skip {path}: exists", flush=True)
                continue
            curves = {}
            for f in files.values():
                curves.update(probe_curves(a.family, f, md, ckpt, a.fits_root, cache))
                print(f"  {model:16} {f.name}", flush=True)
            FC.write_json(path, curve_doc(a.family, model, "linear probe", ckpt, None, curves))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("ft")
    f.add_argument("--family", required=True, choices=tuple(FT_TASK))
    f.add_argument("--tree", required=True, type=pathlib.Path, help="<tree>/<init>/N<N>/s<S>/")
    f.add_argument("--task", required=True, choices=("jc1", "top", "qg", "jc2b"))
    f.add_argument("--n", required=True, type=int)
    f.add_argument("--inits", nargs="+", help="only these init directories (default: every one)")
    f.add_argument("--head-root", type=pathlib.Path, default=FT_HEAD_ROOT,
                   help="pairs_ft: <head-root>/<model>/head_outputs.npz, the cells on the natural test jets")
    p = sub.add_parser("probes")
    p.add_argument("--family", required=True, choices=("jc1_probe", "jc1_probe_ovr", "pairs", "jc2_ovr", "top_probe", "qg_probe"))
    p.add_argument("--ckpt", default="best70", help="the checkpoint directory; best70.<fill> for a substitution")
    p.add_argument("--probs-root", required=True, nargs="+", type=pathlib.Path)
    p.add_argument("--fits-root", nargs="*", default=[], type=pathlib.Path, help="pairs: the fit files' roots")
    p.add_argument("--files", required=True, nargs="+", help="file stems or globs, e.g. jc1_N1000000 'jc2bal_pairs_*'")
    p.add_argument("--models", nargs="+", help="default: every model directory under the --probs-roots")
    q = sub.add_parser("pairs188")
    q.add_argument("--mode", required=True, choices=("probe", "ft", "attn", "pooled"))
    q.add_argument("--models", required=True, nargs="+")
    for s in (f, p, q):
        s.add_argument("--out-dir", required=True, type=pathlib.Path)
        s.add_argument("--allow-out", type=pathlib.Path, help="tests: another root for --out-dir")
    a = ap.parse_args(argv)
    if a.cmd == "pairs188":
        a.family = f"pairs188_{a.mode}"
    odir = out_dir(a.out_dir, a.family, a.allow_out)
    {"ft": run_ft, "probes": run_probes, "pairs188": run_pairs188}[a.cmd](a, odir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

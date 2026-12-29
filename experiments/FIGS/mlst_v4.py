"""The paper's results from the v4 inputs (2026-10-31): class-balanced JetClass-II probes, the
fixed-budget fine-tuning, the benchmark tables with literature rows, and the design numbers of the
methods those inputs follow. Called by mlst_results.build; every number goes through its Emitter.

Inputs, under experiments/FIGS/data/v2/ (pulled by pull_mlst_data.py):
  linprobe/fits_v4/<model>.json      experiments/EVAL/probe_bal.py (balanced JetClass-II, pairs,
                                     JetClass/top/quark-gluon on the v4 grid, variants, hidden layer)
  linprobe/fits_v4_mlp/<model>.json  the nonlinear probes of the same script
  linprobe/fits_v4_sib/<model>.json  the X->ee vs X->mumu probe (probe_bal.py --sibling-pairs), merged
                                     into the v4 cells by load_fits
  curves_v2/<family>/<model>.json    ROC curves on a fixed signal-efficiency grid (experiments/FT/roc_points.py)
  jc2bal/census.json, manifest.json  experiments/FT/stage_jc2_balanced.py
  budget/lrsweep_metrics.json        experiments/FT/budget_metrics.py over /data/results/ft_v2/lrsweep_v2
  budget/budget_metrics.json         the same over /data/results/ft_v2/budget
A missing input leaves its macros as red markers and is listed as missing.
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/FIGS"))
import xbx_data as XD  # noqa: E402

FITS_V4, MLP_V4 = "linprobe/fits_v4", "linprobe/fits_v4_mlp"
SIB_V4 = "linprobe/fits_v4_sib"
SIB2_V4 = "linprobe/fits_v4_sib2"     # the same probe scored on every X->ee / X->mumu test jet; replaces SIB_V4
ROC_DIR = "curves_v2"
ROC_FAMILIES = ("jc1_ft", "jc1_probe", "pairs", "pairs_sib2", "top_ft", "qg_ft", "jc2_ovr")   # pairs_sib2: every X->ee / X->mumu test jet
# the long-budget JetClass cells at 1e6 (scripts/build_gallery_data_job.py --mode long-jc1): <family>_long replaces
# <family> whole once it holds every paper run and these from-scratch seeds (build_ft_budget_jobs.SCRATCH_SEEDS),
# renamed to the old reference's scratch-v2-s<k>; one recipe per figure
JC1_LONG, JC1_LONG_SCRATCH = ("jc1_ft", "jc1_ft_ovr"), ("s1", "s2", "s3")
# from scratch with its whole flat+decay schedule (build_gallery_data_job.py --mode scratch-full): <family>_fulldecay
# replaces the long docs' from-scratch seeds (PI 2026-11-07)
SCRATCH_FULL = "_fulldecay"
# The v5 refits of the frozen read-outs (PI 2026-11-14, scripts/build_refit_v5_jobs.py): each replaces its family whole
# once pulled (pick), never model by model: a v5 folder lacking a model the old one holds, or failing the refit rules
# (experiments/EVAL/refit_checks.py: a selected C or alpha at an edge of its grid, an MLP best epoch in the last tenth of
# its cap, more than one CPU model for the mass MLP), stops the build
V5 = {"linprobe/fits_v4": "linprobe/fits_v5", "linprobe/fits_v4_fill": "linprobe/fits_v5_fill",
      "linprobe/fits_v4_sib2": "linprobe/fits_v5_sib2", "linprobe/fits_v4_coarse": "linprobe/fits_v5_coarse",
      "linprobe/fits_v4_qcdhf": "linprobe/fits_v5_qcdhf", "linprobe/sophon": "linprobe/sophon_v5",
      "linprobe/fits_v3": "linprobe/fits_v5_nat", "bootstrap/probe_v4": "bootstrap/probe_v5",
      "xbx": "xbx_v5", "linprobe/fits_v4_mlp": "linprobe/fits_v5_mlp"}
ONE_CPU = ("linprobe/fits_v5_mlp",)      # the MLPs: one CPU model over the family (the mass refit: mlst_results.MASS_RES)
NO_RULES = ("linprobe/fits_v5_qcdhf", "bootstrap/probe_v5")   # no fit of their own
# one grid for every linear probe (PI 2026-11-14): these are pulled together or not at all; the probe bootstrap only
# with them, and the fine-binned mass file only with its v2 source
LINEAR_V5 = ("linprobe/fits_v4", "linprobe/fits_v4_fill", "linprobe/fits_v4_sib2", "linprobe/fits_v4_coarse",
             "linprobe/fits_v4_qcdhf", "linprobe/sophon", "linprobe/fits_v3", "xbx")
TIED_V5 = {"bootstrap/probe_v4": "linprobe/fits_v4"}


def _module(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load(d: pathlib.Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.is_dir() else {}


def _stems(d: pathlib.Path) -> set:
    return {p.relative_to(d).with_suffix("").as_posix() for p in d.rglob("*.json")} if d.is_dir() else set()


def pick(data: pathlib.Path, rel: str) -> str:
    """rel's v5 refit (V5) where it is pulled, else rel. The v5 folder must hold every file rel holds (same names,
    any subfolder) and pass the refit rules; otherwise the build stops rather than mix the two."""
    new = V5.get(rel)
    if new is None or not (data / new).is_dir():
        return rel
    lack = sorted(_stems(data / rel) - _stems(data / new))
    if lack:
        raise SystemExit(f"FATAL: {new} lacks {len(lack)} of {rel}'s files ({', '.join(lack[:6])}"
                         f"{', ...' if len(lack) > 6 else ''}): pull it whole or remove it; families are never mixed")
    if new not in NO_RULES:
        rc = _module("experiments/EVAL/refit_checks.py", "refit_checks")
        docs = {s: json.loads((data / new / f"{s}.json").read_text()) for s in _stems(data / new)}
        r = rc.check(docs, one_cpu=new in ONE_CPU)
        if not r["ok"]:
            raise SystemExit(f"FATAL: {new} fails the refit rules: {len(r['edges'])} selections at a grid edge "
                             f"{[(e['model'], e['cell'], e['edge']) for e in r['edges'][:4]]}, "
                             f"{len(r['late_best_epoch'])} MLP fits with a best epoch in the last tenth of the cap, "
                             f"CPU models {sorted(r['cpu_models'])}")
    return new


def check_v5(data: pathlib.Path) -> bool:
    """Whether the v5 refits are in use: every family of LINEAR_V5 at v5 or none; a TIED_V5 family at v5 only with its
    source at v5 (and the source then needs it); each picked family complete and within the rules (pick)."""
    got = {rel: pick(data, rel) != rel for rel in LINEAR_V5}
    if len(set(got.values())) > 1:
        raise SystemExit("FATAL: the v5 linear probes are pulled for " + ", ".join(V5[r] for r, g in got.items() if g)
                         + " but not for " + ", ".join(V5[r] for r, g in got.items() if not g)
                         + ": one grid for every linear probe, pull them together")
    for rel, src in TIED_V5.items():
        a, b = pick(data, rel) != rel, pick(data, src) != src
        if a != b:
            raise SystemExit(f"FATAL: {V5[rel] if a else rel} beside {V5[src] if b else src}: pull the two together")
    return all(got.values())


def load_xbx(data: pathlib.Path, XR) -> dict:
    """xbx_report.load of the X->bb / X->bs fits, with each model's linear probe from the v5 refit (xbx_v5, fit_xbx.py
    --linear-only) once pulled: the head and the outputs' own discriminants stay those of the first fit. The present
    study (xbx_data) has every read-out of a model in one file."""
    if XD.new(data):
        XD.check(data)
        docs = {p.relative_to(data).as_posix(): json.loads(p.read_text()) for p in sorted((data / XD.ROOT).rglob("*-s*.json"))}
        r = _module("experiments/EVAL/refit_checks.py", "refit_checks").check(docs)
        if not r["ok"]:
            raise SystemExit(f"FATAL: {XD.ROOT}: a penalty at the edge of its grid {[(e['model'], e['cell']) for e in r['edges'][:4]]}")
        return XR.load(XD.path(data, "xbx"))
    xfits = XR.load(data / "xbx") if (data / "xbx").is_dir() else {}
    if pick(data, "xbx") == "xbx":
        return xfits
    for m, sigs in XR.load(data / V5["xbx"]).items():
        for s, v in sigs.items():
            xfits[m][s]["linear"] = v["linear"]
    return xfits


def remap(doc: dict) -> dict:
    """A v4 fit file in fits_v3's layout, so the existing tables and comparisons read it: the
    balanced JetClass-II task under jc2_188, its pairs under jc2_188_pairs at the largest size."""
    out = {**doc, "cells": {}}
    for ck, c in doc["cells"].items():
        cc = {k: v for k, v in c.items() if "." not in k and k not in ("jc2bal", "jc2bal_pairs")}
        if "jc2bal" in c:
            cc["jc2_188"] = c["jc2bal"]
        if "jc2bal_pairs" in c:
            n = max(c.get("jc2bal", {"1000000": 0}), key=int)
            cc["jc2_188_pairs"] = {n: c["jc2bal_pairs"]}
        out["cells"][ck] = cc
    return out


def load_fits(data: pathlib.Path) -> tuple[dict, dict]:
    """({model: fits in v3 layout}, {model: the raw v4 file}) of the v4 probes, or ({}, {}). The
    X->ee vs X->mumu probe of fits_v4_sib joins the raw cells as one more class-balanced pair
    (cells[ckpt]["jc2bal_pairs"]["ee_vs_mm"]); fits_v4_sib2, scored on every test jet of the pair,
    replaces it where present; a model without a v4 file is not merged."""
    fits = pick(data, FITS_V4)
    raw = _load(data / fits)
    # the v5 refit has the every-test-jet X->ee vs X->mumu probe only (fits_v5_sib2)
    for sibs in ((_load(data / SIB_V4), _load(data / SIB2_V4)) if fits == FITS_V4 else (_load(data / pick(data, SIB2_V4)),)):
        for m, sib in sibs.items():
            if m not in raw:
                continue
            for ck, c in sib["cells"].items():
                raw[m]["cells"].setdefault(ck, {}).setdefault("jc2bal_pairs", {})["ee_vs_mm"] = c["jc2bal_pairs"]["ee_vs_mm"]
    out = {}
    for m, d in raw.items():
        r = remap(d)
        if m.startswith("init-"):
            # the untrained trunk and its BatchNorm twin are separate rows (mlst_results._ck)
            out[m] = {**r, "cells": {"init": r["cells"]["init"]}}
            if "init_bn" in r["cells"]:
                out["initbn" + m.removeprefix("init")] = {**r, "cells": {"init_bn": r["cells"]["init_bn"]}}
        else:
            out[m] = r
    return out, raw


def _int(fmt_int, x) -> str:
    return fmt_int(int(x))


def _pow(x: int) -> str:
    """10^5 -> \\ensuremath{10^{5}}; 2*10^5 -> \\ensuremath{2\\times10^{5}}."""
    e = int(math.floor(math.log10(x)))
    m = x // 10 ** e
    return rf"\ensuremath{{10^{{{e}}}}}" if m == 1 else rf"\ensuremath{{{m}\times10^{{{e}}}}}"


def design_macros(em, root: pathlib.Path, data: pathlib.Path, missing: list, fmt_int) -> None:
    """The numbers of the v4 methods, from the scripts that set them and the records they wrote."""
    bfb = _module("scripts/build_ft_budget_jobs.py", "build_ft_budget_jobs")
    src = root / "scripts/build_ft_budget_jobs.py"
    em.macro("FtBudgetSteps", _int(fmt_int, bfb.EPOCHS * bfb.STEPS), src, "EPOCHS * STEPS",
             "the largest number of optimizer steps below the full training set")
    em.macro("FtLongSteps", _int(fmt_int, bfb.LONG_EPOCHS * bfb.STEPS), src, "LONG_EPOCHS * STEPS",
             "the largest number of optimizer steps of the long budget at LONG_N jets (JetClass, JetClass-II)")
    counts = data / "jc2_train" / "counts.json"
    if counts.exists():
        em.macro("DesignNTrainSelected", _int(fmt_int, json.loads(counts.read_text())["n_selected"]), counts,
                 "n_selected", "selected jets of the pretrain_train files (experiments/FT/count_jc2_train.py)")
    em.macro("FtBudgetEval", _int(fmt_int, bfb.STEPS), src, "STEPS",
             "steps between validation passes at and above SMALL_N training jets")
    em.macro("FtBudgetEvalSmall", _int(fmt_int, bfb.SMALL_STEPS), src, "SMALL_STEPS",
             "steps between validation passes below SMALL_N training jets")
    em.macro("FtBudgetEvalSmallBelow", _pow(bfb.SMALL_N), src, "SMALL_N",
             "training jets below which the validation runs every SMALL_STEPS steps")
    em.macro("FtBudgetPatience", str(bfb.PATIENCE), src, "PATIENCE",
             "validation passes without improvement before training stops")
    # the one rule (PI 2026-11-15/16) and the rate search (PI 2026-11-21): steps and check interval per training size
    for n, word in ((1_000, "EThree"), (10_000, "EFour"), (100_000, "EFive"), (1_000_000, "ESix")):
        em.macro(f"FtSteps{word}", _int(fmt_int, bfb.FIXED_STEPS[n]), src, f"FIXED_STEPS[{n}]",
                 "optimizer steps of every one-rule cell at that training size")
        em.macro(f"FtCheck{word}", _int(fmt_int, bfb.FIXED_CHECK[n]), src, f"FIXED_CHECK[{n}]",
                 "steps between validation checks at that training size")
    em.macro("FtValJetsFixed", _int(fmt_int, bfb.FIXED_VAL), src, "FIXED_VAL", "validation jets of every check")
    jc2 = {n: sum(c["task"] == "jc2b" and c["init"] != "" for c in bfb.fixed_cells({n})) for n in (10_000, 100_000, 1_000_000)}
    if jc2[10_000] != jc2[100_000]:
        raise SystemExit(f"FATAL: JetClass-II fine-tunes {jc2} networks at 1e4 and 1e5")
    em.macro("FtJcTwoNetsSmall", str(jc2[10_000]), src, "fixed_cells, task jc2b, pretrained, 1e4 and 1e5",
             "pretrained networks fine-tuned on JetClass-II below 1e6: the four label sets and the two mass networks")
    em.macro("FtJcTwoNetsESix", str(jc2[1_000_000]), src, "fixed_cells, task jc2b, pretrained, 1e6",
             "pretrained networks fine-tuned on JetClass-II at 1e6: every paper run")
    em.macro("FtSearchFloor", _sci(bfb.FIXED_SEARCH_FLOOR), src, "FIXED_SEARCH_FLOOR", "the lowest rate the search tries")
    em.macro("FtHeadMult", f"{bfb.HEAD_MULT:g}", src, "HEAD_MULT", "the head's learning-rate multiplier")
    em.macro("FtHeadCap", _sci(repr(bfb.HEAD_CAP)), src, "HEAD_CAP", "the head's largest learning rate")
    em.macro("FtBudgetBatch", str(bfb.BATCH), src, "BATCH")
    import re
    wd = set(re.findall(r"weight_decay[ =]([0-9.]+)", src.read_text()))
    if len(wd) != 1:
        raise SystemExit(f"FATAL: {src} sets the weight decay to {sorted(wd)}")
    em.macro("FtBudgetWeightDecay", wd.pop(), src, "--optimizer-option weight_decay (every cell)")
    grid = lambda xs: ", ".join(_sci(x) for x in xs[:-1]) + " and " + _sci(xs[-1])
    em.macro("FtSweepPre", grid(bfb.SWEEP_PRE), src, "SWEEP_PRE", "backbone rates of the sweep")
    em.macro("FtSweepScratch", grid(bfb.SWEEP_SCRATCH), src, "SWEEP_SCRATCH", "from-scratch rates of the sweep")
    em.macro("FtSweepN", _int(fmt_int, bfb.SWEEP_N), src, "SWEEP_N", "training jets of the sweep")
    em.macro("FtValJets", _int(fmt_int, bfb.VAL_N), src, "VAL_N", "the fixed validation set")
    em.macro("FtValJetsBal", _int(fmt_int, bfb.VAL_SIZE["jc2b"]), src, "VAL_SIZE[jc2b]",
             "the balanced JetClass-II validation set")
    pb = _module("experiments/EVAL/probe_bal.py", "probe_bal")
    em.macro("LpVfourCMax", _sci(repr(max(pb.C_GRID_V4))), root / "experiments/EVAL/probe_bal.py", "C_GRID_V4",
             "largest inverse regularisation of the v4 probes")
    # the v5 refits' grid and plateau rule (PI 2026-11-14), for the methods text once the v5 families are in use
    src = root / "experiments/EVAL/linear_probe_v2.py"
    em.macro("LpVfiveCMin", _sci(repr(min(pb.lp.C_GRID_V5))), src, "C_GRID_V5", "smallest inverse regularisation, v5")
    em.macro("LpVfiveCMax", _sci(repr(max(pb.lp.C_GRID_V5))), src, "C_GRID_V5", "largest inverse regularisation, v5")
    em.macro("LpPlateauTol", _sci(repr(pb.lp.PLATEAU_TOL)), src, "PLATEAU_TOL",
             "validation cross-entropy (nats) within which the smallest C is taken, v5")
    sjb = _module("experiments/FT/stage_jc2_balanced.py", "stage_jc2_balanced")
    src = root / "experiments/FT/stage_jc2_balanced.py"
    em.macro("JcBalTestPerClass", _int(fmt_int, sjb.TEST_PER_CLASS), src, "TEST_PER_CLASS")
    em.macro("JcBalValPerClass", str(sjb.VAL_PER_CLASS), src, "VAL_PER_CLASS")
    em.macro("JcBalPairTrainPerSide", _pow(sjb.PAIR_TRAIN_PER_SIDE), src, "PAIR_TRAIN_PER_SIDE")
    em.macro("JcBalPairTestPerSide", _pow(sjb.PAIR_TEST_PER_SIDE), src, "PAIR_TEST_PER_SIDE")
    census = data / "jc2bal" / "census.json"
    if census.exists():
        c = json.loads(census.read_text())
        test = np.asarray(c["counts"]["ft_test"])
        held = np.asarray(c["counts"]["ft_heldout"])
        short = np.flatnonzero(test < sjb.TEST_PER_CLASS)
        em.macro("JcBalNShort", str(len(short)), census, "counts.ft_test",
                 f"classes with fewer than {sjb.TEST_PER_CLASS} selected test jets")
        em.macro("JcBalRarestTest", _int(fmt_int, test.min()), census, "counts.ft_test (minimum)",
                 c["class_names"][int(test.argmin())])
        em.macro("JcBalShortTrainESix", str(int((held < max(sjb.SIZES) // 188).sum())), census,
                 "counts.ft_heldout", "classes with fewer held-out jets than the 1e6 quota")
        man = data / "jc2bal" / "manifest.json"
        if man.exists():
            em.macro("JcBalNTest", _int(fmt_int, json.loads(man.read_text())["outputs"]["test.parquet"]["rows"]),
                     man, "outputs[test.parquet].rows", "jets of the balanced test set")
        else:
            missing.append("balanced JetClass-II manifest -- experiments/FIGS/data/v2/jc2bal/manifest.json")
            em.macro("JcBalNTest", r"\pending{manifest}", src, "manifest not pulled yet")
    else:
        missing.append("balanced JetClass-II census -- experiments/FIGS/data/v2/jc2bal/census.json")
        for k in ("JcBalNShort", "JcBalRarestTest", "JcBalShortTrainESix", "JcBalNTest"):
            em.macro(k, r"\pending{census}", src, "census not pulled yet")
    sweep = data / "budget" / "lrsweep_metrics.json"
    if sweep.exists():
        pre, scr = choose_rates(json.loads(sweep.read_text()))
        launched = launched_scratch_rates(root)
        want = {"top": scr["leg_top"], "qg": scr["leg_qg"], "jc1": scr["leg_top"], "jc2b": scr["leg_top"]}
        if launched != want:
            raise SystemExit(f"FATAL: the launched from-scratch rates {launched} are not the sweep's {want}")
        em.macro("FtLrPre", _sci(pre), sweep, "argmax of the summed validation metric, pretrained")
        em.macro("FtLrScratchTop", _sci(scr["leg_top"]), sweep, "argmax of the validation metric on top, from scratch",
                 "agrees with LR of the launched job-ft-budget-bench, -jc1, -jc2b, -scratch-full and -long-scratch-full "
                 "from-scratch cells")
        em.macro("FtLrScratchQg", _sci(scr["leg_qg"]), sweep, "argmax of the validation metric on quark/gluon, from scratch",
                 "agrees with LR of the launched job-ft-budget-bench and -scratch-full from-scratch cells")
    else:
        missing.append("learning-rate sweep -- experiments/FIGS/data/v2/budget/lrsweep_metrics.json")
        for k in ("FtLrPre", "FtLrScratchTop", "FtLrScratchQg"):
            em.macro(k, r"\pending{sweep}", src, "sweep not read out yet")


def _sci(lr: str) -> str:
    m, e = f"{float(lr):.0e}".split("e")
    return rf"\ensuremath{{10^{{{int(e)}}}}}" if m == "1" else rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def choose_rates(doc: dict) -> tuple[str, dict]:
    """The backbone rate of the pretrained runs, the one whose best validation metric summed over
    the swept tasks (top and quark/gluon at 1e4) is largest, and the rate from scratch of each task,
    {sweep tree: the rate with its largest best validation metric}, as launched (RUNS.csv: each task
    takes its own validation-best rate). The test scores play no part in the choice."""
    score: dict = {"pre": {}, "scratch": {}}
    for key, m in doc["cells"].items():
        tree, leaf = key.split("/")[:2]                  # leg_top, l188-s1_lr3e-4 or scratch_lr1e-3
        init, lr = leaf.rsplit("_lr", 1)
        kind = "scratch" if init == "scratch" else "pre"
        score[kind].setdefault(lr, {})[tree] = m["early_stop"]["best_metric"]
    for kind, by_lr in score.items():
        if any(len(v) != 2 for v in by_lr.values()):      # both tasks read out
            raise SystemExit(f"FATAL: the sweep's {kind} cells are incomplete: {by_lr}")
    pre, scr = score["pre"], score["scratch"]
    return max(pre, key=lambda lr: sum(pre[lr].values())), {t: max(scr, key=lambda lr: scr[lr][t]) for t in
                                                            sorted({t for v in scr.values() for t in v})}


def launched_scratch_rates(root: pathlib.Path) -> dict:
    """{task: learning rate} of the from-scratch cells (INIT empty) of the launched fixed-budget
    jobs; FATAL when one task ran at two rates."""
    import re
    out: dict = {}
    for kind in ("bench", "jc1", "jc2b", "scratch-full", "long-scratch-full"):
        text = (root / f"experiments/FT/k8s/budget/job-ft-budget-{kind}-raunav.yaml").read_text()
        for task, lr in re.findall(r"TASK=(\w+); INIT=; [^\n]*?LR=([^;]+);", text):
            if out.setdefault(task, lr) != lr:
                raise SystemExit(f"FATAL: job-ft-budget-{kind}: from-scratch {task} ran at {lr} and {out[task]}")
    return out


def _majority_gpu(comp: dict, m: str):
    c = comp.get(m)
    if not c:
        return None
    from collections import Counter
    return Counter(e["device"] for e in c["epochs"]).most_common(1)[0][0]


def gpu_bound_macro(em, fits: dict, runs: dict, comp: dict, index) -> None:
    """MlstGpuTypeBound: how far the label-set ratios of the run index whose 188-class run trained on a
    GPU type no other 188-class run used lie from those of the other indices. For each of the 162-, 43-
    and 17-class label sets, the ratio of 1 - AUC to the 188-class run of the same index (AUC averaged
    over the JetClass-II classes, largest training set of the fits the paper's ratios use); the bound is
    the largest |ratio of that index / mean ratio of the others - 1|, in per cent. A ratio between
    pretraining configurations on JetClass-II, the only form 1 - AUC takes in the paper (PI 2026-11-02);
    it includes the seed-to-seed spread, so it bounds the GPU effect from above. An observation on one
    run, not a test. MlstGpuOtherSeedsDiff: the largest relative difference between the label-set ratios
    of the other indices, the scale of the variation between seeds to read the bound against. Their
    188-class runs share a GPU type, but the coarser models in the same ratios do not, so it is not a
    same-GPU baseline."""
    def oma(m):
        c = fits.get(m, {}).get("cells", {}).get("best70", {}).get("jc2_188", {})
        return 1 - c[max(c, key=int)]["macro_auc_ovr"] if c else None
    idx = lambda m: m.rsplit("-s", 1)[1]
    gpu = {m: _majority_gpu(comp, m) for m in runs["L188"]}
    odd = [m for m, g in gpu.items() if g is not None and list(gpu.values()).count(g) == 1]
    if len(odd) != 1 or any(oma(m) is None for m in runs["L188"]):
        for k in ("MlstGpuTypeBound", "MlstGpuOtherSeedsDiff"):
            em.macro(k, r"\pending{188-class probes}", index, "no single 188-class run on its own GPU type, or a fit missing")
        return
    o = odd[0]
    dev, pair = {}, {}
    for arm in ("L162", "R42_Q1", "R16_Q1"):
        by = {idx(m): m for m in runs.get(arm, [])}
        r = {idx(m): oma(by[idx(m)]) / oma(m) for m in runs["L188"] if idx(m) in by and oma(by[idx(m)]) is not None}
        others = [v for k, v in r.items() if k != idx(o)]
        if idx(o) in r and len(others) >= 2:
            dev[arm] = abs(r[idx(o)] / float(np.mean(others)) - 1)
            pair[arm] = (max(others) - min(others)) / float(np.mean(others))
    if not dev:
        for k in ("MlstGpuTypeBound", "MlstGpuOtherSeedsDiff"):
            em.macro(k, r"\pending{label-set probes}", index, "no label set has every ratio")
        return
    worst = max(dev, key=dev.get)
    em.macro("MlstGpuTypeBound", f"{100 * dev[worst]:.1f}\\%", index,
             f"largest |label-set ratio of 1 - AUC of index {idx(o)} / mean of the other indices - 1|, JetClass-II "
             "largest set, per cent", f"{o} trained on {gpu[o]}; largest for {worst}; label sets "
             + ", ".join(f"{a} {100 * v:.2f}%" for a, v in dev.items()))
    em.macro("MlstGpuOtherSeedsDiff", f"{100 * max(pair.values()):.1f}\\%", index,
             f"largest (max - min) / mean of a label-set ratio of 1 - AUC over the indices other than {idx(o)}, "
             "JetClass-II largest set, per cent", "label sets " + ", ".join(f"{a} {100 * v:.2f}%" for a, v in pair.items()))


# ------------------------------------------------------------------ benchmark tables
LIT = REPO / "experiments/FIGS/data/literature_benchmarks.json"
BENCH_COLS = (("acc", "accuracy", 3), ("auc", "auc", 4), ("r50", "r50", None), ("r30", "r30", None))
# the printed names (round-1 fix 2026-11-13: no "f.t." anywhere, the rules and the caption brief)
METHOD_TEX = {"MIParT-L-f.t.": "MIParT-L, fine-tuned", "L-GATr-f.t.": "L-GATr, fine-tuned",
              "ParT-f.t.": "ParT, fine-tuned", "ParticleNet-f.t.": "ParticleNet, fine-tuned"}
SCRATCH_LABEL = "from scratch"     # trained, not fine-tuned: no mode tag (PI 2026-11-11)
PARAMS_HEAD = "parameters"


def our_params(k_out: int, n_inputs: int = 17) -> int:
    """Trainable parameters of our network with k_out outputs and n_inputs particle features: docs/GROUND_TRUTH.md's
    2,304,688 at the 188-class head on 17 inputs, less 513 per output (the last layer is 512 -> K) and 132 per input
    feature (the input normalization and first embedding layer) fewer; checked against the instantiated network
    (experiments/E1/ParT_sophon_arch_10c.py) by tests/test_mlst_results.py."""
    return 2_304_688 - 513 * (188 - k_out) - 132 * (17 - n_inputs)


def _params_cell(n: int) -> str:
    return f"{n / 1e6:.2f}\\,M"


# A cell of a generated table carries its runs' values as a token until mlst_results.uniform_columns prints the
# whole column at one precision: kind p (mean, SD over two or more runs), s (a single run), o (a number that is
# not a run's).
TOK_OPEN, TOK_CLOSE = "\x02", "\x03"


def tok(kind: str, *vals) -> str:
    return TOK_OPEN + kind + " " + " ".join(repr(float(v)) for v in vals) + TOK_CLOSE


def tokens(fmt_pm) -> bool:
    """fmt_pm is mlst_results' table formatter, which writes tokens."""
    return getattr(fmt_pm, "tokens", False)


def _num(s) -> float | None:
    """The leading number of a printed cell ('1602 \\pm 81', '0.9858', '{,}' separators), or None."""
    if s is None:
        return None
    import re
    m = re.match(r"\s*(-?[\d{},.]+)", str(s).replace("{,}", "").replace(",", ""))
    return float(m.group(1)) if m else None


def _rej_place(task: str) -> int:
    return 0 if task == "top" else 1


def _value_cell(vals: list, col: str, task: str, fmt_pm, two) -> str:
    """mean +- SD (two or more runs) or the value alone (one), at the precision of
    the field's tables: accuracy and AUC four decimals, rejection integers (top) or one decimal."""
    v = [x for x in vals if x is not None]
    if not v:
        return "--"
    if len(v) >= 2:
        return fmt_pm(float(np.mean(v)), float(np.std(v, ddof=1)))
    if tokens(fmt_pm):
        return tok("s", v[0])
    place = {"accuracy": 4, "auc": 4}.get(col, _rej_place(task))
    return f"{v[0]:,.{place}f}".replace(",", "{,}")


# the published rows each benchmark table shows (FIGURE_PLAN T3, T4)
LIT_ROWS = {"top": ("linear EFP", "ParticleNet", "ParT", "ParT-f.t.", "MIParT-L-f.t.", "L-GATr-f.t.", "OmniLearned-l"),
            "qg": ("constituent multiplicity", "linear EFP", "PFN-Ex", "ParticleNet", "ParT", "ParticleNet-f.t.",
                   "ParT-f.t.", "OmniLearned-m")}


def _lit_cell(x) -> str:
    """A published value as printed, with the table's thousands separator and plus-minus."""
    if x is None:
        return "--"
    parts = str(x).replace("±", " ± ").split(" ± ")
    parts = [_sep_int(p.strip()) if p.strip().isdigit() else p.strip() for p in parts]
    return r"\,$\pm$\,".join(parts)


def bench_rows(task: str, per: dict, runs: dict, rows: tuple, label: dict, scratch: str, fmt_pm, two,
               kin: tuple | None = None, herwig: bool = False, published: bool = False) -> tuple[list, list]:
    """The rows of a benchmark table on task ('top', 'qg'; 'qg_herwig': quark/gluon networks scored on Herwig jets,
    no published rows), each (label, the BENCH_COLS cells, parameters): the published rows of LIT_ROWS, and ours
    at the full training set: the label sets of rows fine-tuned, (kin = (row label, init)) the kinematic-only
    model, from scratch last. published: each published row's fourth entry is its literature_benchmarks.json kind
    ('scratch', 'pretrained', 'observable')."""
    lit_all = {r["method"]: r for r in json.loads(LIT.read_text())["top" if task == "top" else "qg_exp"]}
    tasks = [task] + (["qg_herwig"] if herwig else [])
    lit_rows = []
    for name in LIT_ROWS.get(task, ()):
        if name not in lit_all:
            continue
        r = lit_all[name]
        cells = [_lit_cell(r[k]) for k, _, _ in BENCH_COLS] + ["--"] * len(BENCH_COLS) * (len(tasks) - 1)
        lit_rows.append((METHOD_TEX.get(name, name) + rf"~\cite{{{r['cite']}}}", cells, r.get("params") or "--")
                        + ((r["kind"],) if published else ()))
    ours = []

    def recs_of(t, init):
        by = per.get(t, {})
        if not by:
            return []
        nmax = max(n for i, bn in by.items() for n in bn)
        return by.get(init, {}).get(nmax, [])
    for arm in rows:
        cells = []
        for t in tasks:
            recs = [(recs_of(t, m[len("mtx-"):]) or [None])[0] for m in runs[arm]]
            cells += [_value_cell([r[c] if r else None for r in recs], c, t, fmt_pm, two) for _, c, _ in BENCH_COLS]
        ours.append((label[arm], cells, _params_cell(our_params(2))))
    kin_row = None
    if kin:
        recs = recs_of(task, kin[1])
        kin_row = (kin[0], [_value_cell([recs[0][c]], c, task, fmt_pm, two) if recs else r"\pending{run}"
                            for _, c, _ in BENCH_COLS] + ["--"] * len(BENCH_COLS) * (len(tasks) - 1),
                   _params_cell(our_params(2, 7)))
    ours += [kin_row] if kin_row else []
    ours.append((SCRATCH_LABEL, [_value_cell([r[c] for r in recs_of(t, scratch)], c, t, fmt_pm, two)
                                 for t in tasks for _, c, _ in BENCH_COLS], _params_cell(our_params(2))))
    return lit_rows, ours


def table_bench(task: str, per: dict, runs: dict, rows: tuple, label: dict, scratch: str, fmt_pm, two,
                kin: tuple | None = None, herwig: bool = False) -> str:
    """T3 (task 'top') and T4 ('qg', ParT's exp inputs; herwig=True adds the Herwig columns): the
    published rows of LIT_ROWS, then ours on the full training set below a rule: the label sets of rows
    fine-tuned, (kin = (row label, init)) the kinematic-only model, and from scratch last (the one row order of
    the tables, PI 2026-11-12; mlst_results._headings writes the "fine-tuned" heading over them). Columns: accuracy, AUC,
    R50, R30 (the caption says which inputs are set to zero). A first column gives the
    trainable parameters: the published as the model's paper gives them, ours our_params (two outputs; the
    kinematic-only model on 7 inputs). No bold (PI 2026-11-12)."""
    tasks = [task] + (["qg_herwig"] if herwig else [])
    nc = len(BENCH_COLS) * len(tasks)
    lit_rows, ours = bench_rows(task, per, runs, rows, label, scratch, fmt_pm, two, kin, herwig)
    allrows = [(n, [p] + c) for n, c, p in lit_rows + ours]       # no bold (PI 2026-11-12: the 3-sigma rule does not support it)
    head = [r"\begin{tabular}{lc" + "c" * nc + "}", r"\toprule"]
    if herwig:
        head += [r" & & \multicolumn{4}{c}{Pythia} & \multicolumn{4}{c}{Herwig} \\",
                 r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}"]
    head += [rf" & {PARAMS_HEAD} & " + " & ".join(["accuracy & AUC & $R_{50}$ & $R_{30}$"] * len(tasks)) + r" \\",
             r"\midrule"]
    lines = head + [f"{n} & " + " & ".join(c) + r" \\" for n, c in allrows[:len(lit_rows)]]
    lines += [r"\midrule"] + [f"{n} & " + " & ".join(c) + r" \\" for n, c in allrows[len(lit_rows):]]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def table_bench_herwig(per: dict, runs: dict, rows: tuple, label: dict, scratch: str, fmt_pm, two) -> str:
    """Quark/gluon networks fine-tuned on Pythia jets (or trained from scratch) and scored on Herwig jets: ours only
    (no published Herwig rows), accuracy, AUC, R50, R30 at the full training set (PI 2026-11-12: Herwig in the
    appendix, the main-text table on Pythia only)."""
    by = per.get("qg_herwig", {})

    def recs_of(init):
        if not by:
            return []
        nmax = max(n for i, bn in by.items() for n in bn)
        return by.get(init, {}).get(nmax, [])
    lines = [r"\begin{tabular}{l" + "c" * len(BENCH_COLS) + "}", r"\toprule",
             r" & accuracy & AUC & $R_{50}$ & $R_{30}$ \\", r"\midrule"]
    for arm in rows:
        recs = [(recs_of(m[len("mtx-"):]) or [None])[0] for m in runs[arm]]
        lines.append(f"{label[arm]} & " + " & ".join(_value_cell([r[c] if r else None for r in recs], c, "qg_herwig",
                                                                  fmt_pm, two) for _, c, _ in BENCH_COLS) + r" \\")
    lines.append(f"{SCRATCH_LABEL} & " + " & ".join(_value_cell([r[c] for r in recs_of(scratch)], c, "qg_herwig", fmt_pm, two)
                                                   for _, c, _ in BENCH_COLS) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


# ParT's Table 1 columns: (our label, heading); the working point is linear_probe_v2.JC1_EPS_S's
JC1_COLS = (("label_Hbb", r"$H\to b\bar b$"), ("label_Hcc", r"$H\to c\bar c$"), ("label_Hgg", r"$H\to gg$"),
            ("label_H4q", r"$H\to 4q$"), ("label_Hqql", r"$H\to \ell\nu qq'$"), ("label_Tbqq", r"$t\to bqq'$"),
            ("label_Tbl", r"$t\to b\ell\nu$"), ("label_Wqq", r"$W\to qq'$"), ("label_Zqq", r"$Z\to q\bar q$"))
JC1_LIT_N = {"PFN": "100 M", "P-CNN": "100 M", "ParticleNet": "100 M", "ParT": "100 M"}
# a rejection is marked when fewer background jets than this pass in any run (Poisson > 22 %)
JC1_MIN_BKG = 20
_LPV = _module("experiments/EVAL/linear_probe_v2.py", "linear_probe_v2")
LPV_EPS, LPV_CLASSES = _LPV.JC1_EPS_S, _LPV.JC1_CLASSES


# ------------------------------------------------------------------ ROC curves (experiments/FT/roc_points.py)
def paper_models() -> list:
    return [l.strip() for l in (REPO / "configs/arms/v2_paper_runs.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]


# The reruns of the ROC families (PI 2026-11-18), each under curves_v2/ROC_RERUN[family]: the linear probes refitted
# (v5: scripts/build_gallery_data_job.py --mode probe-v5, probe-v5-fill) and the fine-tuning under the one rule at 1e6
# (ft_v2/fixed: --mode jc1-fixed, ft-pairs-fixed). A rerun replaces its family whole, never model by model, and the
# families of a group together (one job writes a group; a figure reads within one group), so no figure mixes the old
# inputs with the rerun's. A v5 folder must hold every model the old family holds (pick's rule); a fixed one every
# paper run and the from-scratch seeds. Pulled in part, the build stops.
ROC_RERUN = {"jc1_probe": "jc1_probe_v5", "jc1_probe_ovr": "jc1_probe_ovr_v5", "jc2_ovr": "jc2_ovr_v5",
             "pairs": "pairs_v5", "pairs_sib2": "pairs_v5", "top_probe": "top_probe_v5", "qg_probe": "qg_probe_v5",
             "jc1_ft": "jc1_ft_fixed", "jc1_ft_ovr": "jc1_ft_ovr_fixed", "pairs_ft": "pairs_ft_fixed"}
ROC_RERUN_GROUPS = (("jc1_probe", "jc1_probe_ovr", "jc2_ovr", "pairs", "pairs_sib2"), ("top_probe", "qg_probe"),
                    ("jc1_ft", "jc1_ft_ovr"), ("pairs_ft",))
ROC_FIXED = ("jc1_ft", "jc1_ft_ovr", "pairs_ft")


def _scratch_v2(d: dict) -> dict:
    """scratch-s<k> as scratch-v2-s<k>, the JetClass families' from-scratch name."""
    return {f"scratch-v2-{m.removeprefix('scratch-')}" if m.startswith("scratch-") else m: x for m, x in d.items()}


def _shared_grid(docs: dict) -> dict:
    """The docs on their shortest eps_grid when every other grid holds all of its points: roc_points.py has six more
    points above 0.995 since the first runs' pairs_v5, and the third flavor-boundary runs have them. Unchanged when a grid
    lacks a point of the shortest one; load_roc then stops."""
    grid = min((d["eps_grid"] for d in docs.values()), key=len, default=[])
    if any(not set(grid) <= set(d["eps_grid"]) for d in docs.values()):
        return docs
    out = {}
    for m, d in docs.items():
        at = [d["eps_grid"].index(e) for e in grid]
        out[m] = d if d["eps_grid"] == grid else {**d, "eps_grid": grid, "curves": {
            k: {**c, **{q: [c[q][i] for i in at] for q in ("rejection", "n_bkg_pass") if q in c}} for k, c in d["curves"].items()}}
    return out


def rerun_family(data: pathlib.Path, fam: str) -> dict | None:
    """{model: doc} of fam's rerun (ROC_RERUN) once its group is pulled, None while none of the group is; FATAL when
    only part of the group is pulled or the rerun lacks a model it must hold."""
    if fam not in ROC_RERUN:
        return None
    group = next(g for g in ROC_RERUN_GROUPS if fam in g)
    have = {f: (data / ROC_DIR / ROC_RERUN[f]).is_dir() for f in group}
    if not any(have.values()):
        return None
    if not all(have.values()):
        raise SystemExit(f"FATAL: the reruns {sorted({ROC_RERUN[f] for f in group if have[f]})} are pulled without "
                         f"{sorted({ROC_RERUN[f] for f in group if not have[f]})}: pull the group together")
    docs = _shared_grid(_load(data / ROC_DIR / ROC_RERUN[fam]))
    if fam in ROC_FIXED:
        scratch = [f"scratch-{s}" for s in JC1_LONG_SCRATCH]
        if fam in JC1_LONG:
            docs, scratch = _scratch_v2(docs), [f"scratch-v2-{s}" for s in JC1_LONG_SCRATCH]
        need = set(paper_models()) | set(scratch)
    else:
        need = set(_load(data / ROC_DIR / fam))
    if lack := sorted(need - set(docs)):
        raise SystemExit(f"FATAL: {ROC_RERUN[fam]} lacks {len(lack)} models ({', '.join(lack[:6])}): pull it whole")
    return docs


def load_family(data: pathlib.Path, fam: str) -> dict:
    """{model: doc} of curves_v2/<fam>: its rerun (rerun_family) once pulled; else, for a JC1_LONG family, the
    long-budget docs (scratch-s<k> as scratch-v2-s<k>) when they hold every paper run and every JC1_LONG_SCRATCH
    seed, else the old ones. With the long docs, <fam>_fulldecay's from-scratch seeds replace theirs once pulled
    (FATAL short of a seed)."""
    if (rerun := rerun_family(data, fam)) is not None:
        return rerun
    docs = _load(data / ROC_DIR / fam)
    if fam not in JC1_LONG:
        return docs
    v2 = _scratch_v2
    long = v2(_load(data / ROC_DIR / f"{fam}_long"))
    need = set(paper_models()) | {f"scratch-v2-{s}" for s in JC1_LONG_SCRATCH}
    if not need <= set(long):
        return docs
    full = v2(_load(data / ROC_DIR / f"{fam}{SCRATCH_FULL}"))
    if full:
        if set(full) != {f"scratch-v2-{s}" for s in JC1_LONG_SCRATCH}:
            raise SystemExit(f"FATAL: {fam}{SCRATCH_FULL} holds {sorted(full)}, not the from-scratch seeds {JC1_LONG_SCRATCH}")
        long = {**{m: d for m, d in long.items() if not m.startswith("scratch-v2-")}, **full}
    return long


def load_roc(data: pathlib.Path) -> dict:
    """{family: {model: doc}} of curves_v2/<family>/<model>.json (load_family); a family with no files has no key.
    FATAL when the docs of a family differ in eps_grid, when a doc's min_bkg_pass is not JC1_MIN_BKG,
    or when two models' curves of one key were scored on different jets (label_sha256)."""
    out = {}
    for fam in ROC_FAMILIES:
        docs = load_family(data, fam)
        if not docs:
            continue
        grids = {tuple(d["eps_grid"]) for d in docs.values()}
        if len(grids) != 1:
            raise SystemExit(f"FATAL: the {fam} curves use {len(grids)} different signal-efficiency grids")
        labels: dict = {}
        for m, d in docs.items():
            if d["min_bkg_pass"] != JC1_MIN_BKG:
                raise SystemExit(f"FATAL: {fam}/{m}: min_bkg_pass {d['min_bkg_pass']}, the paper's is {JC1_MIN_BKG}")
            for key, c in d["curves"].items():
                if labels.setdefault(key, (m, c["label_sha256"]))[1] != c["label_sha256"]:
                    raise SystemExit(f"FATAL: {fam} curve {key}: {m} and {labels[key][0]} were scored on different jets")
        out[fam] = docs
    return out


def roc_series(doc: dict, key: str) -> tuple | None:
    """(eps grid, rejection with NaN below the cut, i.e. where fewer than JC1_MIN_BKG background jets
    pass; all NaN when cut is null), or None when doc has no curve key."""
    c = doc["curves"].get(key)
    if c is None:
        return None
    eps = np.asarray(doc["eps_grid"], float)
    rej = np.array([np.nan if v is None else v for v in c["rejection"]], float)
    rej[eps < c["cut"]["eps_s"] if c["cut"] else slice(None)] = np.nan
    return eps, rej


def roc_limit(doc: dict, key: str) -> float:
    """n_background / JC1_MIN_BKG: the rejection at which every curve of that test set stops."""
    return doc["curves"][key]["n_background"] / JC1_MIN_BKG


def _jc1_cells(cells: dict, init: str, n: str, seeds) -> list:
    """The jc1 blocks of one configuration's cells at size n (ft_curves.py cells)."""
    return [cells[init][n][s]["jc1"] for s in seeds if s in cells.get(init, {}).get(n, {})]


SAME_PASS = r"$^{\ddagger}$"     # runs that pass the same QCD jets: one value, marked, no "+- 0" (PI 2026-11-12)


# ------------------------------------------------------------------ one rejection convention (PI 2026-11-14)
# A rejection is measured where at least one background jet passes the working point. Where none passes in a run
# (a zero count, a bound flag, the 1e12 sentinel of linear_probe_v2, an infinite value, or a null), the run's value
# is a lower limit, the number of background jets (the inverse of one jet's share), printed with a geq sign and
# explained once in the caption (mlst_results.MARK_NOTES); a cell whose background count is unknown is a dash.
# Figures draw no such point: every curve ends where fewer than JC1_MIN_BKG background jets pass.
class Bound(float):
    """A rejection where no background jet passed: a lower limit."""


NO_PASS = 1e11          # a stored rejection at or above this is the "nothing passed" sentinel (1e12), not a value


def rejection(value, bound: bool = False, n_pass=None, n_bkg=None):
    """A stored rejection under the one convention above: the value; Bound(value) for a capped value; Bound(n_bkg)
    where no background jet passes and the count is known; None (a dash) where it is not."""
    v = None if value is None else float(value)
    if n_pass == 0 or v is None or not math.isfinite(v) or v >= NO_PASS:
        return Bound(n_bkg) if n_bkg and (n_pass == 0 or v is not None or bound) else None
    return Bound(v) if bound else v


def background_count(entries) -> int | None:
    """The number of background jets behind per-class rejections that share one background (JetClass: QCD), from
    any entry where some pass: n_bkg_pass / eps_b."""
    for e in entries:
        if e and e.get("n_bkg_pass") and e.get("eps_b"):
            return int(round(e["n_bkg_pass"] / e["eps_b"]))
    return None


def _jc_cell(vals, place, fmt_pm, two):
    bound = any(isinstance(x, Bound) for x in vals)
    v = [x for x in vals if x is not None]
    if bound and v:
        return r"$\geq$" + _jc_cell([float(x) for x in v], place, fmt_pm, two)
    if tokens(fmt_pm) and v:        # runs that agree are an SD of zero, which mlst_results._render marks
        return tok("p", float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) >= 2 else tok("s", v[0])
    if len(v) >= 2:
        sd = float(np.std(v, ddof=1))
        if sd == 0:     # runs that agree exactly: the value at the column's precision, marked
            return f"{v[0]:,.{place}f}".replace(",", "{,}") + SAME_PASS
        return fmt_pm(float(np.mean(v)), sd)
    return f"{v[0]:,.{place}f}".replace(",", "{,}") if v else "--"


RERUN_PENDING = r"\pending{rerun}"      # a value whose fine-tuning run is being rerun (PI 2026-11-23, SP-11)


def jetclass_rows(pre: dict, ref: dict, runs: dict, rows: tuple, label: dict, scratch: str, nmax: int,
                  fmt_pm, two, literature: bool = True, vals=None) -> tuple[list, list]:
    """The rows of the JetClass tables, each (label & training jets & parameters, the cells accuracy, AUC and
    the JC1_COLS rejections, the mark after each cell): the published rows trained on 2 M jets, and ours
    fine-tuned on nmax jets, from scratch last (table_jetclass). vals(arm, metric) (arm None: from scratch), when
    given, is the source of the accuracy and AUC columns, each run's value: the fine-tuning read-out the figures and
    Table 1 read (budget_long_metrics.json, AUC on every test jet; PI 2026-11-13, L2); the curves' blocks keep the
    rejections and the check that the averages over class pairs and over the classes agree."""
    n = f"N{nmax}"
    ncol = 2 + len(JC1_COLS)
    lit = []                                   # (row prefix, value cells, marks after the values)
    if literature:
        for r in json.loads(LIT.read_text())["jetclass"]:
            if not r.get("n_train"):
                continue           # the 100 M rows are context in the caption (FIGURE_PLAN T2)
            name = r["method"].split(" (")[0]
            lit.append((rf"{name}~\cite{{{r['cite']}}} & {r['n_train']} & {r.get('params') or '--'}",
                        [r["acc"], r["auc_ovo"]] + [_sep_int(x) for x in r["rej"]], [""] * ncol))

    def row(name, blocks, arm):
        for b in blocks:
            if abs(b["macro_auc_ovo"] - b["macro_auc_ovr"]) > 1e-9:
                raise SystemExit("FATAL: JetClass one-vs-one and one-vs-rest macro AUCs differ; the test "
                                 "set's classes are not of equal size and the table must show both")
        acc, auc = (vals(arm, "accuracy"), vals(arm, "macro_auc_ovr")) if vals else (None, None)
        # PI 2026-11-23 (LEDGER SP-11): with vals, the read-out Table 1 prints is the only source of the accuracy and
        # AUC; a run it does not hold yet is pending, never the curves' value of a fine-tuning run since rerun
        cols = [(_jc_cell(acc, 3, fmt_pm, two) if acc else RERUN_PENDING) if vals else
                _jc_cell([b["accuracy"] for b in blocks], 3, fmt_pm, two),
                (_jc_cell(auc, 4, fmt_pm, two) if auc else RERUN_PENDING) if vals else
                _jc_cell([b["macro_auc_ovo"] for b in blocks], 4, fmt_pm, two)]
        marks = ["", ""]
        for c, _ in JC1_COLS:
            wp = [b["per_class"][c]["rejection"] for b in blocks]
            marks.append(r"$^\dagger$" if min(w["n_bkg_pass"] for w in wp) < JC1_MIN_BKG else "")
            nb = [background_count(x["rejection"] for x in b["per_class"].values()) for b in blocks]
            cols.append(_jc_cell([rejection(w["rejection"], w.get("is_bound"), w.get("n_bkg_pass"), n)
                                  for w, n in zip(wp, nb)], 0, fmt_pm, two))
        return f"{name} & {nmax / 1e6:g} M & {_params_cell(our_params(len(JC1_COLS) + 1))}", cols, marks
    ours = []
    for arm in rows:
        blocks = [b for m in runs[arm] for b in _jc1_cells(pre, m[len("mtx-"):], n, ["s1"])]
        if blocks:
            ours.append(row(label[arm], blocks, arm))
    seeds = sorted({s for nn in ref.get(scratch, {}).values() for s in nn})
    blocks = _jc1_cells(ref, scratch, n, seeds)
    if blocks:          # from scratch last, as in every fine-tuning table
        ours.append(row(SCRATCH_LABEL, blocks, None))
    return lit, ours


def table_jetclass(pre: dict, ref: dict, runs: dict, rows: tuple, label: dict, scratch: str, nmax: int,
                   fmt_pm, two, literature: bool = True, part: str = "all", vals=None) -> str:
    """JetClass in the form of ParT's Table 1 (T2): accuracy, AUC averaged over class pairs (one-vs-one,
    ParT's convention, which equals the one-vs-rest average on JetClass's equal class sizes, checked
    here), and each signal class's rejection of QCD at ParT's working point, marked where fewer than
    JC1_MIN_BKG QCD jets pass in any run. Published rows: those trained on 2 M jets (literature_benchmarks.json
    entries with n_train; MIParT and L-GATr when the file has them), the training size beside each
    row; ours fine-tuned on nmax jets (ft_curves.py cells: pre the pretrained runs' tree, ref the
    from-scratch reference's), mean +- SD over the runs. No bold (PI 2026-11-12). part: "all" accuracy, AUC and the
    per-class rejections, without the training jets and parameters, the same in every row (the caption states them,
    page review round 3); "summary" jets, parameters, accuracy and AUC (the main text); "rej" jets and the per-class
    rejections (the appendix). A rejection that is the same in every run is printed once with SAME_PASS."""
    if part == "summary":
        head = (r"\begin{tabular}{llccc}", r"\toprule", rf" & training jets & {PARAMS_HEAD} & accuracy & AUC \\", r"\midrule")
    elif part == "rej":
        head = (r"\begin{tabular}{ll" + "c" * len(JC1_COLS) + "}", r"\toprule",
                r" & & \multicolumn{" + str(len(JC1_COLS)) + r"}{c}{rejection of QCD} \\",
                r"\cmidrule(lr){3-" + str(2 + len(JC1_COLS)) + "}",
                r" & training & " + " & ".join(h for _, h in JC1_COLS) + r" \\",       # over two header rows: the
                r" & jets & " + " & ".join(r"$R_{%g}$" % (100 * LPV_EPS.get(c, 0.5)) for c, _ in JC1_COLS) + r" \\",  # page is full
                r"\midrule")
    else:
        head = (r"\begin{tabular}{l" + "c" * (2 + len(JC1_COLS)) + "}", r"\toprule",
                r" & & & \multicolumn{" + str(len(JC1_COLS)) + r"}{c}{rejection of QCD} \\",
                r"\cmidrule(lr){4-" + str(3 + len(JC1_COLS)) + "}",
                r" & accuracy & AUC & " + " & ".join(h for _, h in JC1_COLS) + r" \\",
                r" & & & " + " & ".join(r"$R_{%g}$" % (100 * LPV_EPS.get(c, 0.5)) for c, _ in JC1_COLS) + r" \\",
                r"\midrule")
    lines = list(head)
    ncol = 2 + len(JC1_COLS)
    lit, ours = jetclass_rows(pre, ref, runs, rows, label, scratch, nmax, fmt_pm, two, literature, vals)
    keep = (list(range(2)) if part == "summary" else list(range(2, ncol)) if part == "rej" else list(range(ncol)))
    for i, (prefix, cells, marks) in enumerate(lit + ours):
        if part == "rej":          # jets only: the parameters belong to the main-text table
            prefix = " & ".join(_depth0(prefix)[:2])
        elif part == "all":        # the name only: jets and parameters are the caption's
            prefix = _depth0(prefix)[0]
        if literature and i == len(lit):
            lines += [r"\midrule"]
        lines.append(prefix + " & " + " & ".join(cells[j] + marks[j] for j in keep) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def _depth0(prefix: str) -> list:
    """The '&'-separated parts of a row prefix outside braces."""
    out, depth, cur = [], 0, ""
    for c in prefix:
        depth += (c == "{") - (c == "}")
        if c == "&" and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        cur += c
    return out + [cur.strip()]


def table_jetclass_nbkg(pre: dict, ref: dict, runs: dict, rows: tuple, label: dict, scratch: str, nmax: int) -> str:
    """A1: the QCD jets passing each signal class's working point, the fewest over a configuration's runs."""
    n = f"N{nmax}"
    lines = [r"\begin{tabular}{l" + "c" * len(JC1_COLS) + "}", r"\toprule",
             r" & " + " & ".join(h for _, h in JC1_COLS) + r" \\", r"\midrule"]

    def row(name, blocks):
        return name + " & " + " & ".join(_sep_int(min(b["per_class"][c]["rejection"]["n_bkg_pass"] for b in blocks))
                                         for c, _ in JC1_COLS) + r" \\"
    for arm in rows:
        blocks = [b for m in runs[arm] for b in _jc1_cells(pre, m[len("mtx-"):], n, ["s1"])]
        if blocks:
            lines.append(row(label[arm], blocks))
    seeds = sorted({s for nn in ref.get(scratch, {}).values() for s in nn})
    blocks = _jc1_cells(ref, scratch, n, seeds)
    if blocks:
        lines.append(row(SCRATCH_LABEL, blocks))
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def _sep_int(x) -> str:
    """A printed integer with LaTeX's thousands separator ('10638' -> '10{,}638'), as the other tables."""
    s = str(x)
    return f"{int(s):,}".replace(",", "{,}") if s.isdigit() else s

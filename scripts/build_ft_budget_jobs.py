#!/usr/bin/env python3
"""Fine-tuning below the full training set with a fixed step budget (plan item 3.1, 2026-10-31).

The launched cells at 1e3 and 1e4 jets ran 20 epochs of 19 steps (380 optimizer steps) on top
and quark/gluon tagging and 50 x 19 = 950 on JetClass, far short of convergence at a backbone
learning rate of 1e-4; every pretraining study we compare with trains small-data fine-tuning to
convergence. Below the full set every run now gets the same budget, pretrained or from scratch:

  * at most 20,000 steps at batch 512: 40 weaver epochs of 500 steps (--samples-per-epoch 256,000)
    at 1e5 jets and above, 400 epochs of 50 steps (25,600) below. The first sweep (500-step epochs,
    2026-11-01) had its best validation at the first check in 11 of 12 cells: 500 steps are 25
    passes over 1e4 jets, so the check came after the best and could not resolve it (PI: check
    every 50 steps below 1e5);
  * a validation pass after each epoch over the whole fixed validation file (200,000 jets), so
    every evaluation sees the same jets;
  * the best-validation checkpoint (weaver's rule), with training stopped once 10 consecutive
    evaluations bring no improvement (experiments/FT/early_stop.py);
  * the training subset s1 for every run, so a from-scratch seed varies only the training seed.

Pretrained runs: the checkpoint's best70 epoch (ft_v2.py resolve), the head re-initialised, the
backbone at --lr-pre with the head at 50x capped at 5e-3, constant rate, weight decay 0.01.
From scratch: --lr-scratch with weaver's flat+decay, weight decay 0.01 (ParT's top recipe). One
fine-tuning per pretraining run (seed 1); three training seeds from scratch.

Kinds of job (each one Indexed Job, any 24 GB+ GPU (build_mtx_launch.V2_FT_GPU), one cell per index):
  lrsweep   top and quark/gluon at 1e4 jets: 188-s1 at backbone {1e-4, 3e-4, 1e-3} and from
            scratch (seed 1) at {3e-4, 1e-3, 3e-3}; picked on the validation metric
  bench     top and quark/gluon at 1e3, 1e4, 1e5 for every paper run and from scratch
  jc1       JetClass at 1e4 and 1e5 (10^3 dropped, PI 2026-10-31)
  long      10^6 jets with four times the budget (80,000 steps, 160 epochs of 500; PI 2026-11-05, reversing
            the figure plan's decision 18: the from-scratch runs were still improving at the limit). Under
            /data/results/ft_v2/budget_long/. JetClass-II: from scratch and the three pretrained runs that
            reached the limit; the others stopped early under the same rule and stand. JetClass: every run,
            since all had the old fixed 10 epochs with no stopping rule, and one recipe per figure. From
            scratch keeps flat+decay, whose decay starts at 70%, so patience counts from there
  fillcheck top at the full set from 188-s1, zero fill and mean fill (experiments/FT/fill_config.py),
            ParT's recipe: does the fill move fine-tuning? (PI 2026-11-01: stays zero-fill if R30
            moves by less than the seed spread)

Output: /data/results/ft_v2/budget/<tree>/<init>/N<N>/s<S>/ (the sweep under .../lrsweep/),
with early_stop.json, ft_manifest.json, net_best_epoch_state.pt, net_last_epoch_state.pt and the
test outputs the read-outs take: features/logits.npy (top, quark/gluon, plus Herwig) or pred.root
(JetClass). Per-epoch states stay on the pod's local disk and are never written to /data.

    python3 scripts/build_ft_budget_jobs.py --tag mtx-s2.23 lrsweep
    python3 scripts/build_ft_budget_jobs.py --tag mtx-s2.24 --lr-pre 3e-4 --lr-scratch 1e-3 bench jc1
    python3 scripts/build_ft_budget_jobs.py --tag mtx-s2.60 --lr-pre 1e-3 --lr-scratch 1e-3 long-jc2b long-jc1
"""
import argparse
import importlib.util
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ssl_guards  # noqa: E402
import storage_line  # noqa: E402

OUT_DIR = ROOT / "experiments" / "FT" / "k8s" / "budget"
BUDGET_ROOT = "/data/results/ft_v2/budget"
FILLCHECK_ROOT = "/data/results/ft_v2/fillcheck"
LONG_ROOT = "/data/results/ft_v2/budget_long"
# from scratch with its whole flat+decay schedule (2026-11-07): the long cells' patience counted from the decay's
# start stopped them 10 of 48 decay epochs in, so their best checkpoints are all from the flat phase
LONG_FULL_ROOT = "/data/results/ft_v2/budget_long_fulldecay"
BUDGET_FULL_ROOT = "/data/results/ft_v2/budget_fulldecay"    # the same below 1e6: patience from epoch 0 stopped
# every from-scratch cell there before its decay began (2026-11-07)
# pretrained below 1e5 with the stopping rule from scratch now uses (PI 2026-11-08): every one of the 153 pretrained
# cells at 1e3 and 1e4 stopped by patience, so the 188- and 17-class runs are rerun to their last epoch, best validation
PRE_FULL_ROOT, PRE_FULL_RUNS = "/data/results/ft_v2/budget_prefull", ("l188", "r16q1")
PRE_FULL_SIZES = (("top", 1000), ("qg", 1000), ("top", 10000), ("qg", 10000), ("jc1", 10000), ("jc2b", 10000))
LONG_EPOCHS, LONG_N, LONG_JC2B = 160, 1_000_000, ("r16q1-s1", "r16q1mass-s1", "r16q1mass-s2")
SWEEP_ROOT = "/data/results/ft_v2/lrsweep_v2"     # the 500-step sweep stays in .../lrsweep (RUNS.csv)
MTX_V2 = "/data/results/mtx_v2"
PAPER_RUNS = ROOT / "configs" / "arms" / "v2_paper_runs.txt"
EPOCHS, STEPS, BATCH, PATIENCE, VAL_N = 40, 500, 512, 10, 200_000
SMALL_N, SMALL_STEPS = 100_000, 50       # below SMALL_N a check every 50 steps, same 20,000-step cap
HEAD_MULT, HEAD_CAP = 50.0, 5e-3
MEANFILL_TOP = "/workspace/meanfill/TopReference_meanfill.yaml"
SWEEP_PRE, SWEEP_SCRATCH, SWEEP_N = ("1e-4", "3e-4", "1e-3"), ("3e-4", "1e-3", "3e-3"), 10_000
SCRATCH_SEEDS = (1, 2, 3)
HERWIG_TEST = ["/data/finetune/qg_herwig/qg_herwig_chunk0.parquet",
               "/data/finetune/qg_herwig/qg_herwig_chunk1.parquet"]
JC1_CLASSES = ("HToBB", "HToCC", "HToGG", "HToWW2Q1L", "HToWW4Q", "TTBar", "TTBarLep", "WToQQ", "ZToQQ",
               "ZJetsToNuNu")
# task -> (subset directory, data config, classes, network config, tree, sizes, test, memory)
TASKS = {
    "top": ("/data/finetune/top_sub", "configs/finetune/TopReference.yaml", 2,
            "experiments/MTX/ParT_sophon_arch_mtx.py", "leg_top", (1_000, 10_000, 100_000),
            "/data/finetune/top/top_test.parquet", "48Gi"),
    "topkin": ("/data/finetune/top_sub", "configs/finetune/TopReference_kin.yaml", 2,
               "experiments/MTX/ParT_sophon_arch_mtx.py", "leg_top", (1_000, 10_000, 100_000),
               "/data/finetune/top/top_test.parquet", "48Gi"),
    # top with the ten absent slots at the model's input-BatchNorm mean: the config is written in the
    # pod from the resolved checkpoint (experiments/FT/fill_config.py)
    "topmean": ("/data/finetune/top_sub", MEANFILL_TOP, 2,
                "experiments/MTX/ParT_sophon_arch_mtx.py", "leg_top", (1_200_000,),
                "/data/finetune/top/top_test.parquet", "48Gi"),
    "qg": ("/data/finetune/qg_v2_sub", "configs/finetune/EnergyFlowQG.yaml", 2,
           "experiments/MTX/ParT_sophon_arch_mtx.py", "leg_qg", (1_000, 10_000, 100_000),
           "/data/finetune/qg_v2/qg_chunk18.parquet /data/finetune/qg_v2/qg_chunk19.parquet", "48Gi"),
    "jc1": ("/data/finetune/jc1", "configs/finetune/JetClassI_sophon_noweight.yaml", 10,
            "experiments/E1/ParT_sophon_arch_10c.py", "leg2", (10_000, 100_000), "JC1_TEST", "64Gi"),
    # the class-balanced JetClass-II sets (stage_jc2_balanced.py): trained on the 188 native classes,
    # scored on every jet of the balanced test set through the native-label config
    "jc2b": ("/data/finetune/jc2_bal", "configs/finetune/JetClassII_L188_noweight.yaml", 188,
             "experiments/MTX/ParT_sophon_arch_mtx.py", "leg_jc2b", (10_000, 100_000, 1_000_000),
             "/data/finetune/jc2_bal/test.parquet", "64Gi"),
}
VAL_SIZE = {"jc2b": 20_480}        # the balanced validation file (188 x 109 at most); 200,000 elsewhere
TEST_CFG = {"jc2b": "configs/data/JetClassII_base.yaml"}
FULL = {"topkin": 1_200_000, "top": 1_200_000, "topmean": 1_200_000}   # the full training set: ParT's
# recipe, 20 epochs, no early stop (top's full set only in the fill check; bench stops at 1e5)
KIN_RUNS = ("l188kin-s1",)          # the 17-class kinematic-only run was stopped for good (2026-11-01)
FULL_MEM = "88Gi"
# One rule for every fine-tuning cell below the full top and quark/gluon sets (PI 2026-11-15): a fixed number of steps
# set only by the training size, validation on the same 200,000 jets every FIXED_CHECK steps (held in memory, one pass
# so every check scores every jet), the best validation checkpoint over the whole schedule,
# no patience. From scratch differs only in its learning rates and schedule (ParT's flat+decay, head x1).
# The image's weaver (0.4.17) holds data in memory only for training and validation together (--in-memory) and validates
# in the training batch: so the validation set is 199,680 jets (390 x 512, the largest multiple of the batch up to
# 200,000), val_fixed.parquet in every subset directory (stage_val_fixed.py), and each check scores all of it.
FIXED_ROOT = "/data/results/ft_v2/fixed"
# 1e4 and 1e3 set from the sweep's and the smoke's validation curves (PI 2026-11-16): at 1e4 every best check by 1,200
# steps (at 1e-2 the third 50-step check, so checks every 25); at 1e3 the smoke's best by 3,700 steps, the length kept
# at 20,000 (two top cells, quark/gluon untested)
FIXED_STEPS = {1_000: 20_000, 10_000: 3_000, 100_000: 20_000, 1_000_000: 80_000}
FIXED_VAL, FIXED_NO_PATIENCE = 390 * 512, 10 ** 6
# the check interval, like the steps, set only by the training size (PI 2026-11-15): every 50 steps below 1e6, every 500
# at 1e6, where every best checkpoint observed sits at 3,500 steps or later
FIXED_CHECK = {1_000: 50, 10_000: 25, 100_000: 50, 1_000_000: 500}
FIXED_VAL_FILE = {}               # every task: <subset dir>/val_fixed.parquet
FIXED_SIZES = {"top": (1_000, 10_000, 100_000), "topkin": (1_000, 10_000, 100_000), "qg": (1_000, 10_000, 100_000),
               "jc1": (10_000, 100_000, 1_000_000), "jc2b": (10_000, 100_000, 1_000_000)}
# the rates of the one-rule sweep (fixed_sweep, extended at the edge; 2026-11-15, best validation accuracy at 1e4):
# pretrained 1e-2 (top 0.9249, q/g 0.8260; 3e-3 and 3e-2 below on both), from scratch top 3e-3 and q/g 1e-3;
# from scratch 1e-3 (ParT's recipe) on JetClass and JetClass-II, which the sweep does not cover
FIXED_LR_PRE, FIXED_LR_SCRATCH = "1e-2", {"top": "3e-3", "qg": "1e-3"}
FIXED_JC2B_SMALL_RUNS = ("l188", "l162", "r42q1", "r16q1", "l162mass", "r16q1mass")   # JetClass-II below 1e6


def head_mult(lr: str) -> str:
    """The head's multiplier: the new output layer trains at HEAD_CAP (5e-3) at every backbone rate (PI 2026-11-21,
    the methods sentence). At and above 1e-4 this is the old rule, 50x the backbone rate capped at 5e-3, to the
    last digit; below 1e-4 the old rule would have slowed the head (1.5e-3 at 3e-5, 5e-4 at 1e-5)."""
    if float(lr) >= 1e-4 and min(HEAD_MULT, HEAD_CAP / float(lr)) != HEAD_CAP / float(lr):
        raise SystemExit(f"FATAL: head multiplier at {lr}")
    return repr(HEAD_CAP / float(lr))


def paper_runs() -> list:
    return [l.strip()[len("mtx-"):] for l in PAPER_RUNS.read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def cell(task: str, init: str, n: int, s: int, lr: str, root: str, sub: str = "") -> dict:
    """One cell. init '' is from scratch; sub names the cell's directory under its init. Below the
    full set: 20,000 steps in epochs of 500 steps (50 below 1e5 jets), early stop after 10 epochs
    without improvement; at the full set (FULL): ParT's 20 epochs of the whole set, kept to the end."""
    tree = TASKS[task][4]
    name = init or "scratch"
    leaf = f"{name}{sub}"
    full = FULL.get(task) == n
    steps = SMALL_STEPS if n < SMALL_N else STEPS
    return {"task": task, "init": init, "run_dir": f"{MTX_V2}/mtx-{init}" if init else "", "n": n, "s": s,
            "lr": lr, "mult": head_mult(lr) if init else "", "out": f"{root}/{tree}/{leaf}/N{n}/s{s}",
            "epochs": 20 if full else EPOCHS * STEPS // steps, "spe": n if full else steps * BATCH,
            "patience": 1000 if full else PATIENCE, "val": VAL_SIZE.get(task, VAL_N)}


def fixed_cell(task: str, init: str, n: int, s: int, lr: str, root: str = FIXED_ROOT) -> dict:
    """A cell of the one rule (FIXED_*): FIXED_STEPS[n] steps in checks of FIXED_CHECK[n] steps, no patience."""
    c = cell(task, init, n, s, lr, root)
    return {**c, "epochs": FIXED_STEPS[n] // FIXED_CHECK[n], "spe": FIXED_CHECK[n] * BATCH, "patience": FIXED_NO_PATIENCE,
            "val": FIXED_VAL, "valf": FIXED_VAL_FILE.get(task, ""), "valmem": 1}


def fixed_cells(sizes: set) -> list:
    """Every cell of the one rule at the given training sizes: each paper run (the kinematic-only run on top), and the
    three from-scratch trainings; JetClass-II below 1e6 for the label sets and mass networks only, as before."""
    out = []
    for task, task_sizes in FIXED_SIZES.items():
        for n in (m for m in task_sizes if m in sizes):
            runs = KIN_RUNS if task == "topkin" else paper_runs()
            if task == "jc2b" and n < LONG_N:
                runs = [r for r in runs if r.rsplit("-s", 1)[0] in FIXED_JC2B_SMALL_RUNS]
            out += [fixed_cell(task, r, n, 1, FIXED_LR_PRE) for r in runs]
            if task != "topkin":
                out += [fixed_cell(task, "", n, s, FIXED_LR_SCRATCH.get(task, "1e-3")) for s in SCRATCH_SEEDS]
    return out


FIXED_SWEEP_ROOT = "/data/results/ft_v2/fixed_sweep"
# the rate sweep redone under the one rule, one rate past each edge of the old sweep (PI 2026-11-15: both old choices,
# pretrained 1e-3 and quark/gluon from scratch 3e-3, sat at its edge); the same cells: top and quark/gluon at 1e4,
# l188-s1 and from-scratch seed 1. Chosen on the best validation accuracy; a choice at an edge extends the grid again.
FIXED_SWEEP_PRE, FIXED_SWEEP_SCRATCH, FIXED_SWEEP_N = ("1e-4", "3e-4", "1e-3", "3e-3"), ("3e-4", "1e-3", "3e-3", "1e-2"), 10_000
# 2026-11-15: top and q/g pretrained peaked at 3e-3, the grid edge, so the pretrained grid is extended (both rates at once)
FIXED_SWEEP_PRE_EXT = ("1e-2", "3e-2")


def fixed_sweep_cells(pre=FIXED_SWEEP_PRE, scratch=FIXED_SWEEP_SCRATCH, init="l188-s1", n=FIXED_SWEEP_N,
                      tasks=("top", "qg")) -> list:
    out = []
    for task in tasks:
        out += [fixed_cell(task, init, n, 1, lr, FIXED_SWEEP_ROOT) for lr in pre]
        out += [fixed_cell(task, "", n, 1, lr, FIXED_SWEEP_ROOT) for lr in scratch]
    for c in out:     # one directory per rate, as the old sweep (cell's sub)
        c["out"] = c["out"].replace(f"/N{n}/", f"_lr{c['lr']}/N{n}/")
    return out


# PI 2026-11-15: the pretrained rate checked at the other end of the label-set range (17 classes, seed 1), and the
# 10^3 length set from a smoke of 188 and 17 classes on top at the chosen rate on the long schedule
FIXED_SWEEP_17 = ("3e-3", "1e-2", "3e-2")


# PI 2026-11-20 (D2): JetClass-II at 1e6 under the one rule had its best check first in all three 188-class runs and a
# training accuracy that never rose above 0.39, below the linear probe's 0.4348; its rate came from the top and
# quark/gluon sweep at 1e4. The rate is swept on the row itself, 188 and 17 classes, seed 1 (1e-2 exists in FIXED_ROOT)
FIXED_SWEEP_JC2B = ("1e-4", "3e-4", "1e-3", "3e-3")


# PI 2026-11-20 ("sweep every row, so the methods sentence is true for all of them"): the rate is chosen per task and
# size, searched from the current rate in steps of about 3 until the best has a lower-scoring rate on each side.
# Pretrained (188 and 17 classes, seed 1): the rows that pass both checks run 3e-3 and 3e-2 beside the existing 1e-2
# (top and quark/gluon at 1e4 already have them in FIXED_SWEEP_ROOT); the failing rows are fixed-sweep-jc2b and -rows.
# From scratch (seed 1), every row, one step either side of its current rate (top 3e-3, elsewhere 1e-3); top and
# quark/gluon at 1e4 have them, quark/gluon at 1e3 is in -rows.
FIXED_PASSING_ROWS = (("top", 1_000), ("top", 100_000), ("qg", 100_000), ("jc1", 10_000), ("jc1", 100_000),
                      ("jc1", 1_000_000))
FIXED_SCRATCH_AROUND = {"top": ("1e-3", "1e-2"), "qg": ("3e-4", "3e-3"), "jc1": ("3e-4", "3e-3"), "jc2b": ("3e-4", "3e-3")}
FIXED_SCRATCH_ROWS = (("top", 1_000), ("top", 100_000), ("qg", 100_000), ("jc1", 10_000), ("jc1", 100_000),
                      ("jc1", 1_000_000), ("jc2b", 10_000), ("jc2b", 100_000), ("jc2b", 1_000_000))


# THE SINGLE SOURCE OF EACH ROW'S RATE (PI 2026-11-21): the rate every searched row settled on, pretrained and from
# scratch, in the order the rows settled (fixed_rate_cells' job indices follow it, so a new row is appended, never
# inserted). The builder (fixed_rate_cells), the read-out (paper_fixed_cells, experiments/FT/budget_metrics.py
# --expect-fixed) and Table A15 (experiments/FT/rate_search.py) read it; tests/test_rate_search.py fails when a row is
# read at any other rate or mixes rates. A row at its original rate (FIXED_LR_PRE, FIXED_LR_SCRATCH) keeps its
# FIXED_ROOT cells; a row at another rate is rerun whole into FIXED_RATE_ROOT. A row absent here has not settled.
FIXED_RATE_ROOT = "/data/results/ft_v2/fixed_rate"
FIXED_ROW_RATE = {("jc2b", 10_000): "1e-3",       # 2026-11-21: mean 0.3665 at 1e-3 (3e-3 0.3654, 1e-2 0.3594)
                  ("qg", 1_000): "3e-4",          # 2026-11-21: mean 0.7903 at 3e-4 (1e-4 0.7895, 1e-3 0.7874)
                  ("top", 100_000): "1e-2",       # 2026-11-21: 0.9332 at 1e-2 (3e-3 0.9327, 3e-2 diverged); no rerun
                  ("top", 10_000): "1e-2",        # 2026-11-22, 1e4 schedule: 0.9241 (3e-3 0.9210, 3e-2 diverged); no rerun
                  ("qg", 10_000): "1e-2",         # 2026-11-22, 1e4 schedule: 0.8214 (3e-3 0.8187, 3e-2 lower); no rerun
                  ("jc2b", 1_000_000): "1e-4",    # 2026-11-22: 0.43047 at 1e-4 (3e-5 0.43025, 3e-4 0.4293, 1e-5 0.4290)
                  ("jc2b", 100_000): "1e-4",      # 2026-11-22: 0.41235 at 1e-4 (3e-5 0.41226, 3e-4 0.4105, 1e-5 0.4092)
                  ("top", 1_000): "1e-3",         # 2026-11-22: 0.90862 at 1e-3 (1e-2 0.90786, 3e-4 0.9073, 3e-3 0.9068)
                  ("jc1", 10_000): "1e-3",        # 2026-11-22: 0.80917 at 1e-3 (3e-3 0.80876, 3e-4 0.80451, 1e-2 0.79976)
                  ("jc1", 1_000_000): "1e-4",     # 2026-11-23: 0.8493 at 1e-4 (3e-5 0.8482, 3e-4 0.8477, 1e-2 0.8328)
                  # 2026-11-23 16:09 UTC: 0.8365 at 3e-4 (1e-4 0.8364, 1e-3 0.8362, 3e-3 0.8360, 1e-2 0.8355)
                  ("qg", 100_000): "3e-4",
                  # 2026-11-24: 0.8364 at 1e-4 (3e-5 0.8347, 3e-4 0.8355, 1e-3 0.8337, 3e-3 0.8329, 1e-2 0.8266)
                  ("jc1", 100_000): "1e-4"}
# from scratch, seeds SCRATCH_SEEDS, where its search moved it: qg 1e3 best 1e-4 0.7826 (3e-5 0.7817, 3e-4 0.7705)
FIXED_ROW_RATE_SCRATCH = {("qg", 1_000): "1e-4",
                          # 2026-11-22: JetClass-II 1e6 best 3e-3 0.3812 (1e-3 0.3769, 3e-4 0.3736, 1e-2 diverged)
                          ("jc2b", 1_000_000): "3e-3",
                          # 2026-11-22: JetClass-II 1e5 best 3e-3 0.3077 (1e-3 0.3020, 3e-4 0.2808, 1e-2 diverged);
                          # quark/gluon 1e5 best at its original 1e-3 0.8266 (3e-3 0.8255, 3e-4 0.8250): no rerun
                          ("jc2b", 100_000): "3e-3", ("qg", 100_000): "1e-3",
                          # 2026-11-22: JetClass 1e6 best 3e-3 0.8307 (1e-3 0.8294, 1e-2 and 3e-2 diverged); JetClass-II
                          # 1e4 best 1e-2 0.1615 (3e-3 0.1608, 3e-2 diverged)
                          ("jc1", 1_000_000): "3e-3", ("jc2b", 10_000): "1e-2",
                          # 2026-11-22: quark/gluon 1e4 at its original 1e-3, 0.8056039663 (160,863 of 199,680 validation
                          # jets) against 0.8055989583 at 3e-3 (160,862; no tie) and 0.8050 at 3e-4; no rerun
                          ("qg", 10_000): "1e-3",
                          # 2026-11-23: JetClass 1e4 best 1e-2 0.7004 (3e-3 0.6910, 1e-3 0.6836, 3e-2 diverged)
                          ("jc1", 10_000): "1e-2",
                          # 2026-11-23: top 1e4 best 1e-3 0.917443 (3e-3 0.917418, its original rate, no tie; 3e-4 0.9166)
                          ("top", 10_000): "1e-3",
                          # 2026-11-23: JetClass 1e5 best 3e-3 0.78522 (1e-3 0.78401, 3e-4 0.77400, 1e-2 diverged); top 1e5
                          # best 1e-2 0.928896 (3e-3 0.928606, its original rate, no tie; 1e-3 0.92841, 3e-2 0.91224)
                          ("jc1", 100_000): "3e-3", ("top", 100_000): "1e-2",
                          # 2026-11-23 14:48 UTC: top 1e3 best 3e-2 0.8930 (1e-2 0.8859, 3e-3 0.8831, its original;
                          # 1e-3 0.8846; 1e-1 diverged). 16:08 UTC: 3e-2 diverged in the rerun, seeds 1-3 (FT-10: the
                          # row fails that rate, next best 1e-2, into FIXED_RATE2_ROOT)
                          ("top", 1_000): "1e-2"}
# the rows whose recorded rate moved from the original, in the order they settled: fixed_rate_cells' job indices follow
# it, so a row recorded later appends and never shifts the index of a launched cell
FIXED_RATE_ORDER = (("jc2b", 10_000, "pre"), ("qg", 1_000, "pre"), ("qg", 1_000, "scratch"),
                    ("jc1", 1_000_000, "scratch"), ("jc2b", 10_000, "scratch"),
                    # 2026-11-22, settled together, in the PI's rerun order (JetClass-II 1e6, JetClass-II 1e5, top 1e3 last)
                    ("jc2b", 1_000_000, "pre"), ("jc2b", 100_000, "pre"), ("top", 1_000, "pre"),
                    ("jc2b", 1_000_000, "scratch"), ("jc2b", 100_000, "scratch"),
                    # 2026-11-22 23:26 UTC
                    ("jc1", 10_000, "pre"),
                    # 2026-11-23 00:20 UTC
                    ("jc1", 10_000, "scratch"),
                    # 2026-11-23 01:05 UTC
                    ("jc1", 1_000_000, "pre"),
                    # 2026-11-23 02:09 UTC
                    ("top", 10_000, "scratch"),
                    # 2026-11-23 05:13 UTC
                    ("jc1", 100_000, "scratch"), ("top", 100_000, "scratch"),
                    # 2026-11-23 14:48 UTC
                    ("top", 1_000, "scratch"),
                    # 2026-11-23 16:09 UTC
                    ("qg", 100_000, "pre"),
                    # 2026-11-24, after edge20 (3e-5) read lower
                    ("jc1", 100_000, "pre"))
# PI rule FT-10 (2026-11-21): "a chosen rate that diverges in a rerun fails the row: next best rate". The row's
# chosen rate stays failed here (rate_search reads it), and its rerun at the next best rate goes into FIXED_RATE2_ROOT:
# the cell script never retries a folder with a DIVERGED record, and those folders stay as the record of the divergence.
FIXED_RATE2_ROOT = "/data/results/ft_v2/fixed_rate2"
FIXED_RERUN_DIVERGED = {("top", 1_000, "scratch"): ("3e-2",)}   # 2026-11-23 16:08: seeds 1-3 non-finite at checks 74, 44, 55
# PI 2026-11-21: the search goes no lower than 1e-5 (below it fine-tuning approaches training only the new output layer
# on frozen features); a row whose best is still its lowest rate there takes 1e-5
FIXED_SEARCH_FLOOR = "1e-5"
# the searched rows: every one-rule (task, size); the networks whose validation accuracy is averaged, pretrained (seed 1
# of 188 and of 17 classes) and from scratch (seed 1)
FIXED_SEARCH_ROWS = tuple((t, n) for t, sizes in FIXED_SIZES.items() if t != "topkin" for n in sizes)
FIXED_SEARCH_INITS = {"pre": ("l188-s1", "r16q1-s1"), "scratch": ("",)}


def original_rate(task: str, kind: str) -> str:
    return FIXED_LR_PRE if kind == "pre" else FIXED_LR_SCRATCH.get(task, "1e-3")


def row_rate(task: str, n: int, kind: str):
    """The recorded rate of a row (FIXED_ROW_RATE, FIXED_ROW_RATE_SCRATCH), or None while it has not settled. The
    kinematic-only network fine-tuned on top is a pretrained network of top's row."""
    return (FIXED_ROW_RATE if kind == "pre" else FIXED_ROW_RATE_SCRATCH).get(("top" if task == "topkin" else task, n))


def paper_fixed_cells() -> list:
    """Every one-rule cell the paper reads, at its row's recorded rate: the FIXED_ROOT cell where the row keeps its
    original rate (or has not settled: the preview), the FIXED_RATE_ROOT rerun where it moved."""
    out = []
    for c in fixed_cells(set(FIXED_STEPS)):
        kind = "pre" if c["init"] else "scratch"
        lr = row_rate(c["task"], c["n"], kind)
        out.append(c if lr in (None, c["lr"]) else fixed_cell(c["task"], c["init"], c["n"], c["s"], lr,
                                                              paper_root(c["task"].removesuffix("kin"), c["n"], kind)))
    return out


# searches whose best rate landed on an edge, extended outward (PI 2026-11-20: "extend outward only when the best rate
# is at an edge"): (task, n, init or "" for from scratch, rates)
FIXED_EDGE_EXT = (("qg", 1_000, "", ("3e-5", "1e-5")),)     # 2026-11-21: from scratch best at 1e-4, the lower edge


def fixed_sweep_edge_cells() -> list:
    out = []
    for task, n, init, rates in FIXED_EDGE_EXT:
        if init:
            out += [c for r in ("l188-s1", "r16q1-s1") for c in fixed_sweep_cells(rates, (), r, n, (task,))]
        else:
            out += fixed_sweep_cells((), rates, "", n, (task,))
    return out


# 2026-11-21, second round (init "pre": 188 and 17 classes seed 1; "": from scratch seed 1), by memory and pool:
# A100 first (JetClass-II 1e6), then 48Gi, then 24Gi. Edges: JetClass-II 1e6 and 1e5 pretrained best at 1e-4 (lower);
# JetClass 1e6 and JetClass-II 1e4 from scratch best at 3e-3 (upper). Ahead of the row's last cell, 1e-3 where 3e-3
# already beats 1e-2 and only 3e-2 is out (top 1e3, JetClass 1e6 pretrained), to save a round
FIXED_EDGE_EXT2 = (("jc2b", 1_000_000, "pre", ("3e-5", "1e-5")),
                   ("jc2b", 100_000, "pre", ("3e-5", "1e-5")), ("jc1", 1_000_000, "", ("1e-2", "3e-2")),
                   ("jc2b", 10_000, "", ("1e-2", "3e-2")), ("jc1", 1_000_000, "pre", ("1e-3",)),
                   ("top", 1_000, "pre", ("1e-3",)))


def fixed_sweep_edge2_cells() -> list:
    out = []
    for task, n, init, rates in FIXED_EDGE_EXT2:
        if init:
            out += [c for r in ("l188-s1", "r16q1-s1") for c in fixed_sweep_cells(rates, (), r, n, (task,))]
        else:
            out += fixed_sweep_cells((), rates, "", n, (task,))
    return out


def paper_cells(task: str, n: int) -> dict:
    """{model: cell directory} the read-outs take at (task, n): paper_fixed_cells, mtx-<init> pretrained, scratch-s<k>
    from scratch; every downstream read-out (per-pT, pairs, sculpting heads, per-class recall, UMAP) reads these."""
    return {(f"mtx-{c['init']}" if c["init"] else f"scratch-s{c['s']}"): c["out"] for c in paper_fixed_cells()
            if c["task"] == task and c["n"] == n}


def flav_third_cells() -> dict:
    """{model: cell directory} of the third flavor-boundary runs (configs/arms/v2_flav_runs.txt) fine-tuned on JetClass-II at
    1e6 with the paper cells' recipe (job-ft-budget-flav3-jc2b1e6-raunav.yaml, 25 Dec 2026)."""
    runs = [l.strip()[len("mtx-"):] for l in (ROOT / "configs/arms/v2_flav_runs.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    n = 1_000_000
    return {f"mtx-{r}": fixed_cell("jc2b", r, n, 1, row_rate("jc2b", n, "pre"), paper_root("jc2b", n))["out"] for r in runs}


def paper_root(task: str, n: int, kind: str = "pre") -> str:
    """The tree of a row's cells: FIXED_RATE_ROOT where its recorded rate moved from the original, else FIXED_ROOT."""
    lr = row_rate(task, n, kind)
    if lr in (None, original_rate(task, kind)):
        return FIXED_ROOT
    return FIXED_RATE2_ROOT if (task, n, kind) in FIXED_RERUN_DIVERGED else FIXED_RATE_ROOT


# 2026-11-21, third round: quark/gluon 1e5 pretrained best at 3e-3 (0.8360; 1e-2 0.8355, 3e-2 diverged), the lowest rate
FIXED_EDGE_EXT3 = (("qg", 100_000, "pre", ("1e-3",)),)


def fixed_sweep_edge3_cells(ext=FIXED_EDGE_EXT3) -> list:
    return [c for task, n, _init, rates in ext for r in FIXED_SEARCH_INITS["pre"]
            for c in fixed_sweep_cells(rates, (), r, n, (task,))]


# 2026-11-22: top 1e3 pretrained best at 1e-3 (0.9086; 3e-3 0.9068, 1e-2 0.9079, 3e-2 diverged), the lowest rate
FIXED_EDGE_EXT4 = (("top", 1_000, "pre", ("3e-4",)),)


def fixed_sweep_edge4_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT4)


# PI 2026-11-22: JetClass 1e4 pretrained is best at 3e-3 with no lower rate tried, and JetClass 1e5 pretrained will likely
# need 1e-3 too (both neighbouring sizes moved down): 1e-3 for both, beside the queued 3e-3 and 3e-2, to save a step
FIXED_EDGE_EXT5 = (("jc1", 10_000, "pre", ("1e-3",)), ("jc1", 100_000, "pre", ("1e-3",)))


def fixed_sweep_edge5_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT5)


# 2026-11-22, the step each row will need, launched before its last cell lands (PI's reasoning for JetClass 1e5): the
# from-scratch JetClass-II 1e5 and 1e6 rows best at 3e-3, their highest rate (1e-2); JetClass 1e6 and quark/gluon 1e5
# pretrained, whose running 1e-3 cells lead the best so far (3e-4)
FIXED_EDGE_EXT7 = (("jc2b", 100_000, "", ("1e-2",)), ("jc2b", 1_000_000, "", ("1e-2",)),
                   ("jc1", 1_000_000, "pre", ("3e-4",)), ("qg", 100_000, "pre", ("3e-4",)))


def fixed_sweep_edge7_cells() -> list:
    out = []
    for task, n, init, rates in FIXED_EDGE_EXT7:
        out += fixed_sweep_edge3_cells(((task, n, init, rates),)) if init else fixed_sweep_cells((), rates, "", n, (task,))
    return out


# 2026-11-22: JetClass 1e6 pretrained, both networks at 3e-4 already at or above their 1e-3 cells (188 classes 0.8506 at
# epoch 40 against 0.8484 at epoch 98), and 1e-3 above 3e-3: 1e-4, launched before the 3e-4 cells land
FIXED_EDGE_EXT8 = (("jc1", 1_000_000, "pre", ("1e-4",)),)


def fixed_sweep_edge8_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT8)


# 2026-11-22: JetClass 1e4 pretrained, 1e-3 above 3e-3 whatever its last checks give (17 classes 0.80275 at check 109 of
# 120, the best so far, so the mean is at least 0.80917 against 0.80876): 1e-3 is the lowest rate tried, so 3e-4
FIXED_EDGE_EXT9 = (("jc1", 10_000, "pre", ("3e-4",)),)


def fixed_sweep_edge9_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT9)


# 2026-11-22: JetClass 1e4 from scratch best at 3e-3 (0.6910; 1e-3 0.6836, 3e-4 0.6728), its highest rate: 1e-2
FIXED_EDGE_EXT10 = (("jc1", 10_000, "", ("1e-2",)),)


def fixed_sweep_edge10_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT10 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-22: JetClass 1e6 pretrained, both 1e-4 cells already above their 3e-4 cells (188 classes 0.8520 at check 70
# against 0.8506; 17 classes 0.8467 at check 104 against 0.8449 finished): 1e-4 the lowest rate tried, so 3e-5
FIXED_EDGE_EXT11 = (("jc1", 1_000_000, "pre", ("3e-5",)),)


def fixed_sweep_edge11_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT11)


# 2026-11-22: top 1e3 from scratch best at 1e-2 (0.8859; 1e-3 0.8846, 3e-3 0.8831), its highest rate: 3e-2
FIXED_EDGE_EXT12 = (("top", 1_000, "", ("3e-2",)),)


def fixed_sweep_edge12_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT12 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-22: top 1e5 from scratch best at 1e-2 (0.9289; 1e-3 0.9284, 3e-3 0.9286), its highest rate: 3e-2
FIXED_EDGE_EXT13 = (("top", 100_000, "", ("3e-2",)),)


def fixed_sweep_edge13_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT13 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-22: JetClass 1e4 from scratch best at 1e-2 (0.7004; 3e-3 0.6910, 1e-3 0.6836), its highest rate: 3e-2
FIXED_EDGE_EXT14 = (("jc1", 10_000, "", ("3e-2",)),)


def fixed_sweep_edge14_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT14 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-23: JetClass 1e5 from scratch best at 3e-3 (0.7852; 1e-3 0.7840, 3e-4 0.7740), its highest rate: 1e-2
FIXED_EDGE_EXT15 = (("jc1", 100_000, "", ("1e-2",)),)


def fixed_sweep_edge15_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT15 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-23: top 1e3 from scratch best at 3e-2 (0.89299; 1e-2 0.88592, 3e-3 0.88312), its highest rate: 1e-1
FIXED_EDGE_EXT16 = (("top", 1_000, "", ("1e-1",)),)


def fixed_sweep_edge16_cells() -> list:
    return [c for task, n, _i, rates in FIXED_EDGE_EXT16 for c in fixed_sweep_cells((), rates, "", n, (task,))]


# 2026-11-23: JetClass 1e5 pretrained best at 1e-3 (0.8337; 3e-3 0.8329, 1e-2 0.8266), its lowest rate: 3e-4
FIXED_EDGE_EXT17 = (("jc1", 100_000, "pre", ("3e-4",)),)


def fixed_sweep_edge17_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT17)


# 2026-11-23: quark/gluon 1e5 pretrained best at 3e-4 (0.8365; 1e-3 0.8362, 3e-3 0.8360, 1e-2 0.8355), its lowest rate: 1e-4
FIXED_EDGE_EXT18 = (("qg", 100_000, "pre", ("1e-4",)),)


def fixed_sweep_edge18_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT18)


# 2026-11-23 14:48 UTC: JetClass 1e5 pretrained best at 3e-4 (0.8355; 1e-3 0.8337, 3e-3 0.8329), its lowest rate: 1e-4
FIXED_EDGE_EXT19 = (("jc1", 100_000, "pre", ("1e-4",)),)


def fixed_sweep_edge19_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT19)


# 2026-11-23 19:56 UTC: JetClass 1e5 pretrained best at 1e-4 (0.8364; 3e-4 0.8355, 1e-3 0.8337), its lowest rate: 3e-5
FIXED_EDGE_EXT20 = (("jc1", 100_000, "pre", ("3e-5",)),)


def fixed_sweep_edge20_cells() -> list:
    return fixed_sweep_edge3_cells(FIXED_EDGE_EXT20)


def fixed_sweep_edge6_cells() -> list:
    """2026-11-22: top 1e4 from scratch best at 1e-3, its lowest rate (0.9174429 against 0.9174179 at 3e-3, 5 of
    199,680 validation jets): 3e-4, seed 1, in the 1e4 tree beside the row's other searched cells."""
    out = fixed_sweep_cells((), ("3e-4",), "", 10_000, ("top",))
    for c in out:
        c["out"] = c["out"].replace(FIXED_SWEEP_ROOT + "/", FIXED_SWEEP_1E4_ROOT + "/")
    return out


def fixed_rate_cells() -> list:
    """Every pretrained cell of each row in FIXED_ROW_RATE whose rate is not the original, at that row's rate, and the
    from-scratch seeds of each such row of FIXED_ROW_RATE_SCRATCH, into FIXED_RATE_ROOT. Job indices follow
    FIXED_RATE_ORDER (0-15 JetClass-II 1e4, 16-42 quark/gluon 1e3 pretrained, 43-45 its from-scratch seeds, 46-48
    JetClass 1e6 from scratch, 49-51 JetClass-II 1e4 from scratch, 52-78 JetClass-II 1e6, 79-94 JetClass-II 1e5, 95-122
    top 1e3 with the kinematic-only network, 123-125 JetClass-II 1e6 from scratch, 126-128 JetClass-II 1e5
    from scratch)."""
    moved = ({(t, n, "pre") for (t, n), lr in FIXED_ROW_RATE.items() if lr != FIXED_LR_PRE}
             | {(t, n, "scratch") for (t, n), lr in FIXED_ROW_RATE_SCRATCH.items() if lr != original_rate(t, "scratch")})
    if moved != set(FIXED_RATE_ORDER) or len(set(FIXED_RATE_ORDER)) != len(FIXED_RATE_ORDER):
        raise SystemExit(f"FATAL: FIXED_RATE_ORDER {FIXED_RATE_ORDER} is not the moved rows {sorted(moved)}")
    out = []
    for task, n, kind in FIXED_RATE_ORDER:
        if kind == "pre":
            lr = FIXED_ROW_RATE[(task, n)]
            # each cell keeps its own task: the kinematic-only network is topkin (7 inputs), not top (2026-11-23: top1e3b
            # index 11 loaded its 7-input checkpoint into the 17-input top model and failed)
            out += [fixed_cell(c["task"], c["init"], n, c["s"], lr, paper_root(task, n, kind)) for c in fixed_cells({n})
                    if c["task"] in (task, f"{task}kin") and c["init"]]
        else:
            out += [fixed_cell(task, "", n, s, FIXED_ROW_RATE_SCRATCH[(task, n)], paper_root(task, n, kind))
                    for s in SCRATCH_SEEDS]
    return out


# PI 2026-11-22: every 1e3-1e5 rerun not yet started is built in two parts with the same indices and cell folders.
# A: the networks the paper's training-size figure and table draw (the label sets, mlst_results.SETS) and from scratch,
# run to the end; B: every other pretrained network (flavour boundaries, random partitions, kinematic-only), shown only
# in the results book, run after A, and cancelled where not finished by Wed 25 Nov 18:00 UTC.
FIXED_RATE_A_INITS = ("l188-", "l162-", "l162mass-", "r42q1-", "r16q1-", "r16q1mass-")


def fixed_rate_parts(task: str, n: int, kind: str) -> dict:
    """{"a": [...], "b": [...]}: the fixed_rate_cells indices of one row of FIXED_RATE_ORDER, split as above."""
    if (task, n, kind) not in FIXED_RATE_ORDER:
        raise SystemExit(f"FATAL: {task} {n} {kind} is not a rerun row")
    parts = {"a": [], "b": []}
    for i, c in enumerate(fixed_rate_cells()):
        if (c["task"].removesuffix("kin"), c["n"], "pre" if c["init"] else "scratch") == (task, n, kind):
            parts["a" if not c["init"] or c["init"].startswith(FIXED_RATE_A_INITS) else "b"].append(i)
    return parts


# PI 2026-11-21: the top and quark/gluon 1e4 neighbours of the old sweep ran 20,000 steps checked every 50 (the 1e4 rule
# became 3,000 in checks of 25 on 2026-11-16), so they are rerun on the 1e4 schedule, seed 1, into their own tree; the
# old ones (FIXED_SWEEP_ROOT .../N10000, and the 40,000-step top 1e3 smoke cells) carry a SUPERSEDED file and are not read
FIXED_SWEEP_1E4_ROOT = "/data/results/ft_v2/fixed_sweep_1e4"


def fixed_sweep_1e4_cells() -> list:
    out = []
    for task in ("top", "qg"):
        for r in FIXED_SEARCH_INITS["pre"]:
            out += fixed_sweep_cells(("3e-3", "3e-2"), (), r, 10_000, (task,))
        out += fixed_sweep_cells((), FIXED_SCRATCH_AROUND[task], "", 10_000, (task,))
    for c in out:
        c["out"] = c["out"].replace(FIXED_SWEEP_ROOT + "/", FIXED_SWEEP_1E4_ROOT + "/")
    return out


def fixed_smoke_diverge_cells() -> list:
    """The smoke of the one divergence rule (2026-11-21): top 1e3 from 188 classes at a backbone rate of 10, which must
    stop at its first non-finite training loss, write DIVERGED and fail its index without a retry; and a normal top 1e4
    cell cut to 5 checks, the unchanged path. Into ft_v2/fixed_smoke; not results."""
    root = "/data/results/ft_v2/fixed_smoke"
    bad = fixed_cell("top", "l188-s1", 1_000, 1, "10", root)
    ok = {**fixed_cell("top", "l188-s1", 10_000, 1, FIXED_LR_PRE, root), "epochs": 5}
    return [bad, ok]


def fixed_search_plan() -> dict:
    """{(task, n, kind): {rate: [cell directory of each network averaged]}} of every searched row: the FIXED_ROOT cell
    at the row's original rate, and the cells of every search kind. The superseded cells are not in it."""
    plan = {}
    for c in fixed_cells(set(FIXED_STEPS)):
        kind = "pre" if c["init"] else "scratch"
        if c["task"] != "topkin" and c["s"] == 1 and c["init"] in FIXED_SEARCH_INITS[kind]:
            plan.setdefault((c["task"], c["n"], kind), {}).setdefault(c["lr"], []).append(c["out"])
    for c in (fixed_sweep_rows_cells() + fixed_sweep_jc2b_cells() + fixed_sweep_all_cells() + fixed_sweep_edge_cells()
              + fixed_sweep_edge2_cells() + fixed_sweep_edge3_cells() + fixed_sweep_edge4_cells()
              + fixed_sweep_edge5_cells() + fixed_sweep_edge6_cells() + fixed_sweep_edge7_cells()
              + fixed_sweep_edge8_cells() + fixed_sweep_edge9_cells() + fixed_sweep_edge10_cells()
              + fixed_sweep_edge11_cells() + fixed_sweep_edge12_cells() + fixed_sweep_edge13_cells() + fixed_sweep_edge14_cells() + fixed_sweep_edge15_cells() + fixed_sweep_edge16_cells() + fixed_sweep_edge17_cells() + fixed_sweep_edge18_cells() + fixed_sweep_edge19_cells() + fixed_sweep_edge20_cells()
              + fixed_sweep_1e4_cells()):
        kind = "pre" if c["init"] else "scratch"
        cells = plan.setdefault((c["task"], c["n"], kind), {}).setdefault(c["lr"], [])
        if c["out"] not in cells:
            cells.append(c["out"])
    return {row: dict(sorted(rates.items(), key=lambda x: float(x[0]))) for row, rates in sorted(plan.items())}


# User 2026-12-12: fine-tuning at half-decade sizes. The one rule's steps (FIXED_STEPS: 20,000 / 3,000 / 20,000 / 80,000
# at 1e3 / 1e4 / 1e5 / 1e6) follow no rule, so one is set that reproduces its 1e4 and 1e6 cells exactly: S(N) =
# max(3,000, 0.08 N) steps (at least 3,000 steps and about 41 passes over the training set), a check every
# max(25, S/160) steps, the one rule otherwise (FIXED_VAL in memory, no patience, the best check). 1e3 and 1e5 run under
# it again (their old cells keep 20,000 steps); every best check of the one rule's 1e5 cells is at or before 6,500 steps.
SIZES_ROOT, SIZES_SEARCH_ROOT = "/data/results/ft_v2/sizes", "/data/results/ft_v2/sizes_search"
SIZES_KEPT = (10_000, 1_000_000)
# User 2026-12-12 (decisions): JetClass-II and JetClass only; top and quark-gluon keep their one-rule points.
SIZES_NEW = {"jc2b": (1_000, 3_000, 30_000, 100_000, 300_000), "jc1": (1_000, 3_000, 30_000, 100_000, 300_000)}
SIZES_RUNS = ("l188", "l162", "r42q1", "r16q1")      # the nested label sets, pretraining seeds 1-3; random at 1e6 only
SIZES_MASS_RUNS = ("l162mass", "r16q1mass")   # both runs of each, at the row's rate, no search (user 2026-12-12, B4)
SIZES_FLOOR = 3_000         # raised if the 1e3 smoke shows 3,000 steps undertrain (user 2026-12-12)


def sizes_steps(n: int) -> int:
    return max(SIZES_FLOOR, round(0.08 * n))


def sizes_check(n: int) -> int:
    return max(25, sizes_steps(n) // 160)


def sizes_cell(task: str, init: str, n: int, s: int, lr: str, root: str = SIZES_ROOT, steps: int | None = None) -> dict:
    """steps: another number of steps in checks of 50 (the 1e3 smoke's 20,000-step reference only)."""
    steps, chk = (steps, 50) if steps else (sizes_steps(n), sizes_check(n))
    if steps % chk:
        raise SystemExit(f"FATAL: {steps} steps are not whole checks of {chk}")
    c = cell(task, init, n, s, lr, root)
    return {**c, "epochs": steps // chk, "spe": chk * BATCH, "patience": FIXED_NO_PATIENCE, "val": FIXED_VAL,
            "valf": FIXED_VAL_FILE.get(task, ""), "valmem": 1}


def sizes_search_cell(task: str, init: str, n: int, lr: str, steps: int | None = None) -> dict:
    """A rate-search cell (seed 1), one directory per rate as fixed_sweep_cells."""
    c = sizes_cell(task, init, n, 1, lr, SIZES_SEARCH_ROOT, steps)
    tag = f"_lr{lr}" + (f"_steps{steps}" if steps else "")
    return {**c, "out": c["out"].replace(f"/N{n}/", f"{tag}/N{n}/")}


# The rate search of a new row (user 2026-12-12): two rates, those chosen at the neighbouring one-rule sizes; where the
# neighbours chose the same rate (3e5: 1e5 and 1e6) or there is one neighbour (1e3, 3e3: 1e4), the second is the
# runner-up of that neighbour's search (for 3e5 the 1e6 row's, whose schedule the rule keeps). One more rate only where
# the best is at an edge; the same selection rule as now (experiments/FT/rate_search.py). Every pair below is a x3 or x10
# step: pretrained (seed 1 of 188 and of 17 classes) and from scratch (seed 1).
SIZES_SEARCH_START = {
    # pretrained: 1e4 chose 1e-3 (runner-up 3e-3) in both tasks; 1e5 and 1e6 chose 1e-4 (1e6 runner-up 3e-5)
    ("pre", 1_000): ("1e-3", "3e-3"), ("pre", 3_000): ("1e-3", "3e-3"), ("pre", 30_000): ("1e-4", "1e-3"),
    ("pre", 100_000): ("1e-4", "1e-3"), ("pre", 300_000): ("3e-5", "1e-4"),
    # from scratch: 1e4 chose 1e-2 (runner-up 3e-3); 1e5 and 1e6 chose 3e-3 (1e6 runner-up 1e-3)
    ("scratch", 1_000): ("3e-3", "1e-2"), ("scratch", 3_000): ("3e-3", "1e-2"), ("scratch", 30_000): ("3e-3", "1e-2"),
    ("scratch", 100_000): ("3e-3", "1e-2"), ("scratch", 300_000): ("1e-3", "3e-3")}


def sizes_search_cells(sizes=None, skip=()) -> list:
    """The first round of every new row's search (FIXED_SEARCH_INITS at SIZES_SEARCH_START), JetClass-II first; skip:
    cells already run (the smoke)."""
    done = {c["out"] for c in skip}
    out = []
    for t in ("jc2b", "jc1"):
        for n in sizes or SIZES_NEW[t]:
            for kind, inits in FIXED_SEARCH_INITS.items():
                out += [sizes_search_cell(t, i, n, lr) for lr in SIZES_SEARCH_START[(kind, n)] for i in inits]
    return [c for c in out if c["out"] not in done]


def sizes_smoke_cells() -> list:
    """User 2026-12-12: 188 classes, seed 1, on JetClass-II and JetClass at 3e5 and at 1e3 (search cells: each at a rate
    of its row's first round), and the check that 3,000 steps do not undertrain at 1e3:
      - JetClass-II and JetClass at 1e3 for 20,000 steps in checks of 50 (the one rule's 1e3 schedule; neither task
        has a one-rule 1e3 cell to compare with), at the same rate;
      - top and quark-gluon at 1e3 under the new rule at the row's recorded rate, against the existing 20,000-step paper
        cells of the same network and their seed spread."""
    out = []
    for t in ("jc2b", "jc1"):
        out += [sizes_search_cell(t, "l188-s1", 300_000, "1e-4"), sizes_search_cell(t, "l188-s1", 1_000, "1e-3"),
                sizes_search_cell(t, "l188-s1", 1_000, "1e-3", steps=FIXED_STEPS[1_000])]
    return out + [sizes_search_cell(t, "l188-s1", 1_000, FIXED_ROW_RATE[(t, 1_000)]) for t in ("top", "qg")]


# Read with `rate_search.py --sizes`. A row whose best first-round rate is at an edge gets one more rate past it
# (SIZES_SEARCH_EXT); a settled row's rate is recorded here, the single source of each new row's rate.
# 13 Dec 18:5x (rate_search.py --sizes on the first round; user 17:54 report, 2: extensions as soon as a row's best is at
# an edge): the next rate on the half-decade grid past the edge.
SIZES_SEARCH_EXT = {                               # (task, n, kind): (rate, ...)
    ("jc1", 1_000, "pre"): ("1e-2",), ("jc1", 1_000, "scratch"): ("3e-2",), ("jc1", 30_000, "scratch"): ("3e-2",),
    ("jc2b", 1_000, "pre"): ("1e-2",), ("jc2b", 1_000, "scratch"): ("1e-3",), ("jc2b", 3_000, "scratch"): ("3e-2",),
    ("jc2b", 30_000, "scratch"): ("3e-2",),
    # 13 Dec 21:45 (second read-out): JetClass 1e5 pretrained best at the lowest rate, JetClass-II 3e3 at the highest
    ("jc1", 100_000, "pre"): ("3e-5",), ("jc2b", 3_000, "pre"): ("1e-2",)}
SIZES_SEARCH_EXT[("jc2b", 1_000, "pre")] += ("3e-2",)   # 21:56: 1e-2 best, again at the high edge
SIZES_SEARCH_EXT[("jc1", 100_000, "scratch")] = ("3e-2",)  # 22:27: 1e-2 best at the high edge
SIZES_SEARCH_EXT[("jc2b", 30_000, "pre")] = ("3e-3",)     # 23:06: 1e-3 best at the high edge
SIZES_SEARCH_EXT[("jc1", 3_000, "scratch")] = ("3e-2",)   # 23:58: 1e-2 best at the high edge
SIZES_SEARCH_EXT[("jc1", 3_000, "pre")] = ("1e-2",)       # 14 Dec 02:2x: 3e-3 best at the high edge (cap 650)
SIZES_SEARCH_EXT[("jc1", 30_000, "pre")] = ("3e-3", "1e-2")  # 14 Dec 01:3x: 1e-3 best at the high edge (cap 650); 05:08: 3e-3 best again
SIZES_SEARCH_EXT[("jc2b", 100_000, "scratch")] = ("1e-3",) # 14 Dec 02:5x: 3e-3 best at the low edge (cap 650 rule)
SIZES_SEARCH_EXT[("jc2b", 100_000, "pre")] = ("3e-5",)     # 14 Dec 04:39: 1e-4 best at the low edge (cap 650 rule)
# User 14 Dec (decisions on the 00:58 report, 1): a row whose first round is still running gets the rate on both sides of
# its two searched rates now, so the best is interior when the search ends. Projection 657.5 GPU-h for every open row
# > 625, so the 3x10^5 rows only (622.6).
for _t in ("jc1", "jc2b"):
    SIZES_SEARCH_EXT[(_t, 300_000, "pre")] = ("1e-5", "3e-4")
    SIZES_SEARCH_EXT[(_t, 300_000, "scratch")] = ("3e-4", "1e-2")
SIZES_SEARCH_EXT[("jc2b", 300_000, "scratch")] += ("3e-2",)  # 14 Dec 10:1x: 1e-2 best at the high edge (cap 650 rule)
# 13 Dec 21:45: settled (a lower value or a divergence on each side of the best)
SIZES_ROW_RATE = {("jc1", 1_000): "3e-3",          # (task, n): rate; jc1 1e3 settled 22:20
                  ("jc2b", 3_000): "3e-3",         # jc2b 3e3 settled 00:22 14 Dec
                  ("jc1", 100_000): "1e-4",        # jc1 1e5 settled 00:31
                  ("jc2b", 1_000): "1e-2",         # jc2b 1e3 settled 03:1x 14 Dec (3e-2 0.2374 below)
                  ("jc2b", 30_000): "1e-3",        # jc2b 3e4 settled 04:4x 14 Dec (3e-3 0.3902 below)
                  ("jc1", 3_000): "3e-3",          # jc1 3e3 settled 05:15 14 Dec (1e-2 0.7644 below)
                  ("jc1", 300_000): "1e-4",        # jc1 3e5 settled 06:4x 14 Dec (1e-5 0.8395, 3e-5 0.8424, 3e-4 0.8423 below)
                  ("jc2b", 100_000): "1e-4",       # jc2b 1e5 settled 08:0x 14 Dec (3e-5 0.4121, 1e-3 0.4099 below)
                  ("jc2b", 300_000): "3e-5",       # jc2b 3e5 settled 08:49 14 Dec (1e-5 0.4201, 1e-4 0.4212, 3e-4 0.4187 below)
                  ("jc1", 30_000): "3e-3"}         # jc1 3e4 settled 10:0x 14 Dec (1e-3 0.8234, 1e-2 0.8171 below)
SIZES_ROW_RATE_SCRATCH = {("jc2b", 1_000): "3e-3", ("jc2b", 3_000): "1e-2", ("jc2b", 30_000): "1e-2",
                          ("jc1", 30_000): "1e-2",   # jc1 3e4 settled 23:24 (3e-2 diverged)
                          ("jc1", 1_000): "1e-2",    # jc1 1e3 settled 23:48
                          ("jc1", 100_000): "1e-2",  # jc1 1e5 settled 01:4x 14 Dec (3e-2 diverged)
                          ("jc1", 3_000): "1e-2",    # jc1 3e3 settled 02:5x 14 Dec (3e-2 diverged)
                          ("jc1", 300_000): "3e-3",  # jc1 3e5 settled 05:25 14 Dec (3e-4 0.8045 below, 1e-2 diverged)
                          ("jc2b", 100_000): "3e-3", # jc2b 1e5 settled 07:2x 14 Dec (1e-3 0.3020, 1e-2 0.3062 below)
                          ("jc2b", 300_000): "1e-2"} # jc2b 3e5 settled 10:2x 14 Dec (3e-3 0.3503 below, 3e-2 diverged)


def sizes_ext_cells(lean: bool = True) -> list:
    """lean (user 2026-12-13, 17:54 report, 1): the cell writes pred_lean.npz, not pred.root or features/ (LEAN_LINES).
    The four JetClass extensions launched at 18:34 were not lean; deleted while pending, relaunched lean at 20:18."""
    return [{**sizes_search_cell(t, i, n, lr), **({"lean": 1} if lean else {})}
            for (t, n, kind), rates in SIZES_SEARCH_EXT.items() for lr in rates for i in FIXED_SEARCH_INITS[kind]]


def sizes_search_plan() -> dict:
    """{(task, n, kind): {rate: [cell directory of each network averaged]}} of every new row, rates ascending."""
    plan = {}
    for c in sizes_search_cells() + sizes_ext_cells():
        plan.setdefault((c["task"], c["n"], "pre" if c["init"] else "scratch"), {}).setdefault(c["lr"], []).append(c["out"])
    return {row: dict(sorted(r.items(), key=lambda x: float(x[0]))) for row, r in sorted(plan.items())}


def sizes_row_rate(task: str, n: int, kind: str):
    return (SIZES_ROW_RATE if kind == "pre" else SIZES_ROW_RATE_SCRATCH).get((task, n))


# Budget rule (user 14 Dec, CLAUDE.md): over 650 GPU-h, the 3x10^3 mass-regression cells that have not started are dropped.
# 14 Dec 10:1x: JetClass-II 3e5 from scratch at the high edge -> one more cell (3e-2) -> ~652 > 650: dropped at both tasks.
# 10:2x: that cell diverged at check 10 (0.3 GPU-h, not 3.8) -> projection from measured use ~640 with them (worst ~649):
# restored (user 14 Dec: keep the 3x10^3 mass cells), in their own jobs at the end of the queue.
SIZES_MASS_DROPPED = set()


def sizes_row_cells(with_search: bool = False) -> list:
    """Every cell of each settled new row at its rate: the nested label sets' pretraining seeds 1-3 (SIZES_RUNS), both
    runs of each model pretrained with the mass regression (SIZES_MASS_RUNS, the pretrained rate) and from scratch
    seeds 1-3. The search's seed-1 cells at that rate are the row's own: with_search lists them in their
    search directories (the read-out), otherwise they are left out (the launch)."""
    out = []
    for t in ("jc2b", "jc1"):
        for n in SIZES_NEW[t]:
            pre, scr = sizes_row_rate(t, n, "pre"), sizes_row_rate(t, n, "scratch")
            row = ([sizes_cell(t, f"{r}-s{k}", n, 1, pre) for r in SIZES_RUNS for k in (1, 2, 3)]
                   + [sizes_cell(t, f"{r}-s{k}", n, 1, pre) for r in SIZES_MASS_RUNS for k in (1, 2)
                      if (t, n) not in SIZES_MASS_DROPPED] if pre else []) \
                + ([sizes_cell(t, "", n, s, scr) for s in SCRATCH_SEEDS] if scr else [])
            for c in row:
                if c["s"] == 1 and c["init"] in FIXED_SEARCH_INITS["pre" if c["init"] else "scratch"]:
                    if with_search:
                        out.append(sizes_search_cell(t, c["init"], n, c["lr"]))
                else:
                    out.append({**c, "lean": 1})       # user 2026-12-13, 17:54 report, 1
    return out


def longest_first(cells: list) -> list:
    """User 2026-12-13, 17:54 report, 3: the longest cells first in the queue (an indexed job starts low indices first)."""
    return sorted(cells, key=lambda c: -c["epochs"] * c["spe"])


# The self-supervised model (masked particle modelling, configs/arms/v2_ssl_runs.txt; LEDGER 2026-12-18 ~22:0x, 1): its
# own rate wherever the supervised models had a searched rate, i.e. JetClass-II and JetClass at all seven sizes, by the
# sizes procedure: two first-round rates on run 1 (seed 1), one more rate past an edge, settled with a lower value on each
# side; the settled cell is run 1's own, and runs 2-3 follow at that rate. The schedule at every size is the sizes rule,
# which reproduces the one rule's 1e4 and 1e6 cells exactly (tests/test_ft_budget.py), so every cell has the steps,
# checks, subset, validation and test set of the supervised cells of its size. Own roots, kind "ssl" in rate_search: never
# averaged into the supervised pretrained rows. Top and quark/gluon full sets: ParT's fixed recipe as every supervised
# model (scripts/build_ft_jobs.py --ssl-full, under SSL_FULL_ROOT), no search. Every cell of a self-supervised init
# (SSL_INIT_PREFIXES) gets MPM_INIT_LINES (spec): the conversion, the fresh-tensor check and the 39 fresh tensors at the
# head rate.
SSL_RUNS_FILE = ROOT / "configs" / "arms" / "v2_ssl_runs.txt"
SSL_ROOT, SSL_SEARCH_ROOT = "/data/results/ft_v2/ssl", "/data/results/ft_v2/ssl_search"
SSL_FULL_ROOT = "/data/results/ft_v2/best70_ssl"
SSL_FULL = (("top", 1_200_000), ("qg", 1_600_000))
SSL_TASKS = ("jc2b", "jc1")                     # JetClass-II first
SSL_SIZES = tuple(sorted(set(SIZES_NEW["jc2b"]) | set(SIZES_KEPT)))
SSL_KEEP_LOGITS = {("jc2b", 1_000_000)}       # roc_points pairs188 --mode ft reads features/logits.npy; the rest lean
# measured use of the supervised cells of the same task and size (launched specs: JetClass 24Gi, 52Gi at 1e6; JetClass-II
# 48Gi at every size)
SSL_MEM = {("jc1", 1_000_000): "52Gi"}
SSL_MEM_TASK = {"jc2b": "48Gi", "jc1": "24Gi"}


def ssl_runs() -> list:
    """['mpmcfm-s1', 'mpmcfm-s2', 'mpmcfm-s3']: the init names (mtx- dropped) of configs/arms/v2_ssl_runs.txt, run 1
    first."""
    return [l.strip()[len("mtx-"):] for l in SSL_RUNS_FILE.read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def _ssl_start() -> dict:
    """(task, n): the two first-round rates, the ones the supervised pretrained rows started from: SIZES_SEARCH_START
    at the half-decade sizes; at 1e4 and 1e6, by the same construction, the supervised row's settled rate and its
    runner-up (1e4: 1e-3, 3e-3; 1e6: 1e-4, 3e-5; FIXED_ROW_RATE)."""
    kept = {10_000: ("1e-3", "3e-3"), 1_000_000: ("3e-5", "1e-4")}
    return {(t, n): kept[n] if n in kept else SIZES_SEARCH_START[("pre", n)] for t in SSL_TASKS for n in SSL_SIZES}


SSL_SEARCH_START = _ssl_start()
# Filled as `rate_search.py SCAN --ssl` reads the rows (scripts/ops/rate_scan.sh OUT --ssl), as SIZES_SEARCH_EXT and
# SIZES_ROW_RATE were: (task, n): (rate, ...) past an edge, appended (job indices of a launched ssl-ext part follow it);
# (task, n): rate once settled.
SSL_SEARCH_EXT = {("jc2b", 1_000_000): ("3e-4", "1e-3"), ("jc2b", 300_000): ("3e-4", "1e-3"), ("jc1", 100_000): ("3e-3",),
                  ("jc1", 1_000): ("3e-4",), ("jc1", 3_000): ("1e-2",), ("jc1", 30_000): ("3e-3", "1e-2", "3e-2", "1e-1"),
                  ("jc1", 300_000): ("3e-4", "1e-3"), ("jc1", 10_000): ("3e-4",),
                  ("jc1", 1_000_000): ("3e-4",), ("jc2b", 100_000): ("3e-3",),
                  ("jc2b", 3_000): ("1e-2", "3e-2", "1e-1"), ("jc2b", 1_000): ("1e-2", "3e-2"),
                  ("jc2b", 10_000): ("1e-2",), ("jc2b", 30_000): ("3e-3", "1e-2", "3e-2")}
SSL_ROW_RATE = {("jc1", 1_000): "1e-3", ("jc1", 3_000): "3e-3", ("jc1", 10_000): "1e-3", ("jc1", 30_000): "1e-2", ("jc1", 100_000): "1e-3",
                ("jc1", 300_000): "3e-4", ("jc1", 1_000_000): "1e-4", ("jc2b", 1_000_000): "3e-4", ("jc2b", 100_000): "1e-3",
                ("jc2b", 300_000): "3e-4", ("jc2b", 10_000): "3e-3", ("jc2b", 1_000): "3e-3", ("jc2b", 3_000): "1e-2"}
# rows the read-out leaves out while their cells run; () for the paper. With any, the read-out is SSL_METRICS' draft file
SSL_NOT_READ = tuple(row for row in SSL_SEARCH_START if row[1] != 1_000_000)
# The rehearsal of the self-supervised path on small samples (scripts/ssl_rehearsal.py, configs/arms/ssl_rehearsal.json):
# SSL_REHEARSAL_ENV names a file with fewer steps, checks and validation jets for the self-supervised cells alone, and
# its own later rates and row rates. Unset, as everywhere else, nothing here changes.
SSL_REHEARSAL_ENV = "TLS_SSL_REHEARSAL"
SSL_REHEARSAL = json.loads(pathlib.Path(os.environ[SSL_REHEARSAL_ENV]).read_text()) if os.environ.get(SSL_REHEARSAL_ENV) else {}
if SSL_REHEARSAL:
    _row = lambda k: (k.split(":")[0], int(k.split(":")[1]))      # noqa: E731
    SSL_SEARCH_EXT = {_row(k): tuple(v) for k, v in SSL_REHEARSAL["search_ext"].items()}
    SSL_ROW_RATE = {_row(k): v for k, v in SSL_REHEARSAL["row_rate"].items()}
    SSL_NOT_READ = ()
SSL_METRICS = f"{SSL_ROOT}/ssl_metrics{'_draft' if SSL_NOT_READ else ''}.json"


def ssl_steps(n: int) -> int:
    return SSL_REHEARSAL.get("steps") or sizes_steps(n)


def ssl_check(n: int) -> int:
    return SSL_REHEARSAL.get("check") or sizes_check(n)


def ssl_cell(task: str, init: str, n: int, lr: str, root: str = SSL_ROOT) -> dict:
    c = sizes_cell(task, init, n, 1, lr, root)
    if SSL_REHEARSAL:
        c.update(epochs=ssl_steps(n) // ssl_check(n), spe=ssl_check(n) * BATCH, val=SSL_REHEARSAL["val"])
    return c if (task, n) in SSL_KEEP_LOGITS else {**c, "lean": 1}


def ssl_search_cell(task: str, n: int, lr: str) -> dict:
    """Run 1's cell at one rate, one directory per rate (<init>_lr<rate>), as sizes_search_cell."""
    c = ssl_cell(task, ssl_runs()[0], n, lr, SSL_SEARCH_ROOT)
    return {**c, "out": c["out"].replace(f"/N{n}/", f"_lr{lr}/N{n}/")}


def ssl_search_cells() -> list:
    return [ssl_search_cell(t, n, lr) for t in SSL_TASKS for n in SSL_SIZES for lr in SSL_SEARCH_START[(t, n)]]


def ssl_ext_cells() -> list:
    return [ssl_search_cell(t, n, lr) for (t, n), rates in SSL_SEARCH_EXT.items() for lr in rates]


def ssl_search_plan() -> dict:
    """{(task, n, "ssl"): {rate: [run 1's cell directory]}}, rates ascending (rate_search.evaluate(ssl=True))."""
    plan = {}
    for c in ssl_search_cells() + ssl_ext_cells():
        rates = plan.setdefault((c["task"], c["n"], "ssl"), {}).setdefault(c["lr"], [])
        if c["out"] not in rates:
            rates.append(c["out"])
    return {row: dict(sorted(r.items(), key=lambda x: float(x[0]))) for row, r in sorted(plan.items())}


def ssl_row_rate(task: str, n: int):
    return SSL_ROW_RATE.get((task, n))


def ssl_row_cells(with_search: bool = False) -> list:
    """Runs 2-3 at each settled row's rate, into SSL_ROOT; with_search also run 1's search cell at that rate (the
    read-out), which is run 1's result."""
    out = []
    for t in SSL_TASKS:
        for n in SSL_SIZES:
            lr = ssl_row_rate(t, n)
            if lr is None:
                continue
            if with_search:
                out.append(ssl_search_cell(t, n, lr))
            out += [ssl_cell(t, r, n, lr) for r in ssl_runs()[1:]]
    return out


def ssl_full_dir(task: str, init: str, n: int) -> str:
    """A full-set cell of scripts/build_ft_jobs.py --ssl-full (its init names: v2_ssl_inits there; mpmcfm-s<k> as here,
    mpm-s<k> would be mpm-v2-s<k>)."""
    return f"{SSL_FULL_ROOT}/{TASKS[task][4]}/{init.replace('mpm-', 'mpm-v2-', 1)}/N{n}/s1"


def ssl_readout_cells() -> dict:
    """{tree/<init>/N<n>/s1: cell directory} of every cell ssl_metrics.json holds, keyed by the run (mpmcfm-s<k>) whatever
    the folder: run 1 from its search cell at the row's rate, runs 2-3 from SSL_ROOT, the full sets from SSL_FULL_ROOT.
    Read by experiments/FT/budget_metrics.py --expect-ssl."""
    out = {f"{TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c["out"] for c in ssl_row_cells(with_search=True)
           if (c["task"], c["n"]) not in SSL_NOT_READ}
    out.update({f"{TASKS[t][4]}/{r}/N{n}/s1": ssl_full_dir(t, r, n) for t, n in SSL_FULL for r in ssl_runs()})
    return out


def ssl_parts(cells: list) -> dict:
    """{part: (memory, cells)}: one job per task and memory class, longest cells first."""
    parts = {}
    for c in cells:
        row = (c["task"], c["n"])
        part = c["task"] + ("e6" if row in SSL_MEM else "")
        parts.setdefault(part, (SSL_MEM.get(row, SSL_MEM_TASK[c["task"]]), []))[1].append(c)
    return {p: (m, longest_first(cs)) for p, (m, cs) in parts.items()}


def ssl_readout_spec(name: str, tag: str, line: int) -> str:
    """The SSL cells' CPU read-out, budget_metrics.py --expect-ssl -> SSL_METRICS (pulled as
    budget/ssl_metrics.json); refused at build time unless every row it reads has settled, and in the pod unless every cell of
    ssl_readout_cells is DONE; never overwrites one already written."""
    unsettled = [(t, n) for t in SSL_TASKS for n in SSL_SIZES if ssl_row_rate(t, n) is None and (t, n) not in SSL_NOT_READ]
    if unsettled:
        raise SystemExit(f"FATAL: SSL rows not settled (SSL_ROW_RATE): {unsettled}")
    out = SSL_METRICS
    cells = " ".join(ssl_readout_cells().values())
    return _launch().pin_runtime(f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_ft_budget_jobs.py -- read-out of the self-supervised fine-tuning cells. CPU only.
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 1
  activeDeadlineSeconds: 21600
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning:cu121
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -euo pipefail
          for T in 1 2 3 4 5; do git clone --depth 1 --branch "{tag}" https://github.com/raunavm/transferlearningsophon.git /workspace/repo && break; sleep 30; done
          cd /workspace/repo
          USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
          [ "${{USED}}" -le {line} ] || {{ echo "FATAL: /data is ${{USED}}% full"; exit 42; }}
          export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
          for c in {cells}; do [ -f "${{c}}/DONE" ] || {{ echo "FATAL: ${{c}} not DONE"; exit 42; }}; done
          if [ -e {out} ]; then echo "skip {out}: exists"; exit 0; fi
          python3 experiments/FT/budget_metrics.py --root {SSL_ROOT} --expect-ssl --out {out}.new
          python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if not d['missing'] else 'FATAL: missing %s'%d['missing'])" {out}.new
          mv {out}.new {out}
          echo "READOUT COMPLETE"
        resources:
          requests: {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
          limits:   {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
""")


def fixed_sweep_all_cells() -> list:
    """The pretrained cells of the passing rows, then the from-scratch cells of every row not yet searched."""
    out = []
    for task, n in FIXED_PASSING_ROWS:
        for r in ("l188-s1", "r16q1-s1"):
            out += fixed_sweep_cells(("3e-3", "3e-2"), (), r, n, (task,))
    for task, n in FIXED_SCRATCH_ROWS:
        out += fixed_sweep_cells((), FIXED_SCRATCH_AROUND[task], "", n, (task,))
    return out


def fixed_head_jc2b_cells() -> list:
    """PI 2026-11-20: the head's rate tied to the backbone's (multiplier 1), 188 classes at 1e-3, JetClass-II 1e6; the
    sweep never varies the head (50x the backbone capped at 5e-3 is 5e-3 at every rate of the grid)."""
    c = fixed_sweep_cells(("1e-3",), (), "l188-s1", 1_000_000, ("jc2b",))[0]
    return [{**c, "mult": "1.0", "out": c["out"].replace("_lr1e-3/", "_lr1e-3_head1x/")}]


# PI 2026-11-25 (LEDGER §31, amending CS-15 and GO-8): fine-tuned JetClass-II at 1e6 ends 3.8 sigma below the linear probe
# for 188 classes. The two protocols use the same class-balanced jets and no weights, so the reweighting and
# class-balance checks are dropped; they differ in the head and the schedule, so TWO checks on ONE 188-class run
# (seed 1), each the paper's cell (the one rule, the row's recorded rate 1e-4) with one thing changed, into their own
# tree (never read by the paper):
#   headkept  the pretrained output layer left in place, not replaced by a new random one (KEEPHEAD)
#   head1x    the new output layer at the backbone's rate (multiplier 1: 1e-4 in place of 5e-3)
CS15_ROOT = "/data/results/ft_v2/cs15"
CS15_SMOKE_ROOT = "/data/results/ft_v2/cs15_smoke"
CS15_SMOKE_CHECKS = 4       # the smoke: the head-kept cell for four checks (2,000 steps), then its scoring
# the cell script's two lines a kept head changes (spec applies KEEPHEAD_LINES only to a job with such a cell, so no
# other job's spec text moves): the checkpoint loaded whole, and the load log required to miss nothing
KEEPHEAD_LINES = (
    ("""  LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt --exclude-model-weights "mod\\.fc\\..*")\n""",
     """  if [ "${KEEPHEAD:-0}" = 1 ]; then LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt); else LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt --exclude-model-weights "mod\\.fc\\..*"); fi\n"""),
    ("""  SCHED=(--lr-scheduler none); RECIPE="head_lr_mult=${MULT} lr_schedule=constant ckpt_rule=best70"\n""",
     """  SCHED=(--lr-scheduler none); RECIPE="head_lr_mult=${MULT} lr_schedule=constant ckpt_rule=best70"\n"""
     """  [ "${KEEPHEAD:-0}" = 1 ] && RECIPE="${RECIPE} head=pretrained-kept"\n"""),
    ("""  python3 experiments/FT/smoke_checks.py load-log --log ${RUN}/stdout.log\n""",
     """  if [ "${KEEPHEAD:-0}" = 1 ]; then python3 -c "import sys; sys.path.insert(0, 'experiments/FT'); import smoke_checks as s; m, u = s.parse_load_log(open(sys.argv[1], errors='replace').read()); sys.exit(0 if not m and not u else 'FATAL: head kept, but missing %s, unexpected %s' % (m, u))" ${RUN}/stdout.log; else python3 experiments/FT/smoke_checks.py load-log --log ${RUN}/stdout.log; fi\n"""))


# Fine-tuning from the self-supervised checkpoint (user 18 Dec, debate must-do): every tensor that starts from random
# initialisation trains at the head rate. For a supervised checkpoint that is the head (mod.fc: the 512-unit hidden layer
# and the output layer); for the self-supervised one also the class token, the two class-attention blocks and the final
# norm, which pretraining never trains (experiments/FT/mpm_init.py drops those 39 tensors). Applied by spec only to a job
# with a cell whose init starts with one of SSL_INIT_PREFIXES (mpm-*: the masked particle modelling of 18 Dec and the
# dress rehearsal's init; mpmcfm-*: the flow-matching runs, 19 Dec), so no other job's spec text moves. Right after the
# conversion and before any training, smoke_checks.py fresh-check loads the converted trunk into the cell's network as
# weaver will and stops the cell (HALT) unless every converted tensor loads and equals the source's and exactly the 39 and
# the head start fresh (user 20 Dec); load-log after training stays.
SSL_INIT_PREFIXES = ("mpm-", "mpmcfm-")
MPM_FRESH_RE = r"mod\.(fc\.|cls_token|cls_blocks\.|norm\.).*"
MPM_INIT_LINES = (
    ("""  LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt --exclude-model-weights "mod\\.fc\\..*")\n""",
     """  FRESHRE='mod\\.fc\\..*'; FRESHCHK=(); INITPT=/workspace/ckpt/${INIT}.pt\n"""
     f"""  case "${{INIT}}" in {'|'.join(p + '*' for p in SSL_INIT_PREFIXES)})\n"""
     """    python3 experiments/FT/mpm_init.py --src /workspace/ckpt/${INIT}.pt --out /workspace/ckpt/${INIT}.trunk.pt || exit ${HALT}\n"""
     """    cp /workspace/ckpt/${INIT}.trunk.pt.json ${CELL}/mpm_init.json\n"""
     """    INITPT=/workspace/ckpt/${INIT}.trunk.pt; FRESHRE='mod\\.(fc\\.|cls_token|cls_blocks\\.|norm\\.).*'\n"""
     """    FRESHCHK=(--fresh-prefix mod.cls_token mod.cls_blocks. mod.norm. --expect-fresh 39)\n"""
     """    python3 experiments/FT/smoke_checks.py fresh-check --src /workspace/ckpt/${INIT}.pt --trunk ${INITPT} \\\n"""
     """      --network ${NET} --data-config ${CFG} --num-classes ${K} "${FRESHCHK[@]}" --out ${CELL}/fresh_check.json || exit ${HALT};;\n"""
     """  esac\n"""
     """  LOAD=(--load-model-weights ${INITPT} --exclude-model-weights "mod\\.fc\\..*")\n"""),
    ("""  MULTARG=(--optimizer-option lr_mult "(r'mod\\.fc\\..*', ${MULT})")\n""",
     """  MULTARG=(--optimizer-option lr_mult "(r'${FRESHRE}', ${MULT})")\n"""),
    ("""  python3 experiments/FT/smoke_checks.py load-log --log ${RUN}/stdout.log\n""",
     """  python3 experiments/FT/smoke_checks.py load-log --log ${RUN}/stdout.log ${FRESHCHK[@]+"${FRESHCHK[@]}"}\n"""),
    # weaver prints the same header when only the head matched, so the raised parameters are counted: the head's 4, and
    # the 39 for a self-supervised init (as build_ft_jobs._mult_count)
    ("""  grep -q "Parameters with lr multiplied by" ${RUN}/stdout.log || { echo "FATAL: weaver did not apply the head lr multiplier"; exit 1; }\n""",
     """  NMULT=$(awk '/Parameters with lr multiplied by/{f=1; next} f && /^ - /{n++; next} {f=0} END{print n+0}' ${RUN}/stdout.log)\n"""
     """  WANT=4; [ ${#FRESHCHK[@]} -eq 0 ] || WANT=43\n"""
     """  [ "${NMULT}" -eq "${WANT}" ] || { echo "FATAL: weaver raised the rate of ${NMULT} parameters, not ${WANT}"; exit ${HALT}; }\n"""))


# The control of that fresh class attention (user 22 Dec; ledger 2026-12-22 ~08:44 UTC, B): 188-class run 1 and 17-class
# run 1 with their class token, class-attention blocks and final norm dropped as the self-supervised model's are, so the
# same 39 tensors start from the fine-tuning run's initialisation and train at the head rate; the cell is otherwise the
# paper's JetClass-II cell of the run at 1e6 (paper_fixed_cells). The script lines are MPM_INIT_LINES' own, applied by a
# cell's flag in place of its init's name. Own tree, read by no paper script (pull_mlst_data.ft_attempts leaves it out).
FRESH_CLS_ROOT = "/data/results/ft_v2/fresh_cls"
# runs 2 and 3 (--indices 2,3,4,5) only when the self-supervised model's fine-tuned accuracy ends within 1 point of a label set
# (user 23 Dec, up to 22 GPU-h; docs/ops/ssl_tables_wiring_1221.txt step 13c)
FRESH_CLS_INITS = ("l188-s1", "r16q1-s1", "l188-s2", "l188-s3", "r16q1-s2", "r16q1-s3")


def _fresh_cls_lines() -> tuple:
    out = list(MPM_INIT_LINES)
    new = out[0][1]
    for old, repl in ((f"""case "${{INIT}}" in {'|'.join(p + '*' for p in SSL_INIT_PREFIXES)})""", """case "${FRESHCLS:-0}" in 1)"""),
                      ("mpm_init.py --src", "mpm_init.py --supervised --src"),
                      ("smoke_checks.py fresh-check --src", "smoke_checks.py fresh-check --src-prefix '' --src")):
        if new.count(old) != 1:
            raise SystemExit(f"FATAL: MPM_INIT_LINES no longer hold {old!r}")
        new = new.replace(old, repl)
    return ((out[0][0], new), *out[1:])


FRESH_CLS_LINES = _fresh_cls_lines()


def fresh_cls_cells() -> list:
    """The control cells: the paper's cell of each run with only the flag and the folder changed."""
    paper = {c["init"]: c for c in paper_fixed_cells() if (c["task"], c["n"]) == ("jc2b", 1_000_000)}
    root = paper_root("jc2b", 1_000_000)
    return [{**paper[i], "freshcls": 1, "out": paper[i]["out"].replace(root + "/", FRESH_CLS_ROOT + "/")}
            for i in FRESH_CLS_INITS]


def fresh_cls_small_cells() -> list:
    """The same control at 1,000 and 10,000 jets (user 27 Dec, up to 15 GPU-h): run 1 of 188 and of 17 classes, the
    paper's cell with only the flag, the folder and the outputs kept (accuracy alone, lean) changed."""
    paper = {(c["init"], c["n"]): c for c in paper_fixed_cells() + sizes_row_cells(with_search=True) if c["task"] == "jc2b"}
    return [{**c, "freshcls": 1, "lean": 1, "out": f"{FRESH_CLS_ROOT}/leg_jc2b/{i}/N{n}/s1"}
            for n in (1_000, 10_000) for i in ("l188-s1", "r16q1-s1") for c in [paper[i, n]]]


def fresh_cls_jc1_cells() -> list:
    """The same control on the largest JetClass sample (user 29 Dec, up to 20 GPU-h, only if the self-supervised model's
    three-run mean there ends within 1 point of 17 classes): the three 17-class runs, the paper's cell with only the flag,
    the folder and the outputs kept (accuracy alone, lean) changed."""
    paper = {c["init"]: c for c in paper_fixed_cells() if (c["task"], c["n"]) == ("jc1", 1_000_000)}
    return [{**paper[i], "freshcls": 1, "lean": 1, "out": f"{FRESH_CLS_ROOT}/leg2/{i}/N1000000/s1"}
            for i in ("r16q1-s1", "r16q1-s2", "r16q1-s3")]


def cs15_cells(smoke: bool = False) -> list:
    """The two checks' cells, in the order headkept, head1x; smoke: the head-kept cell alone, CS15_SMOKE_CHECKS checks
    long, in CS15_SMOKE_ROOT."""
    init, n, lr = "l188-s1", 1_000_000, FIXED_ROW_RATE[("jc2b", 1_000_000)]
    cells = {"headkept": {**fixed_cell("jc2b", init, n, 1, lr, CS15_ROOT), "keephead": 1},
             "head1x": {**fixed_cell("jc2b", init, n, 1, lr, CS15_ROOT), "mult": "1.0"}}
    for k, c in cells.items():
        c["out"] = c["out"].replace(f"/{init}/", f"/{init}_{k}/")
    if smoke:
        c = cells["headkept"]
        return [{**c, "epochs": CS15_SMOKE_CHECKS, "out": c["out"].replace(CS15_ROOT, CS15_SMOKE_ROOT)}]
    return list(cells.values())


# PI 2026-11-30 (LEDGER 36, Part E): the head-rate recipe of CS-15 (the new output layer at the backbone's rate) on the
# other 188-class runs and the three 17-class runs, so that the fine-tuned 188 - 17 gap is measured under both recipes;
# 188 run 1 is CS-15's head1x cell. Same tree and naming as cs15_cells; one Indexed job, retries 1 a cell.
PART_E_INITS = ("l188-s2", "l188-s3", "r16q1-s1", "r16q1-s2", "r16q1-s3")
PART_E_RETRIES = 1


def part_e_cells() -> list:
    """The five Part E cells: cs15_cells' head1x cell with only the pretrained run changed."""
    ref = cs15_cells()[1]
    out = []
    for init in PART_E_INITS:
        c = {**fixed_cell("jc2b", init, 1_000_000, 1, ref["lr"], CS15_ROOT), "mult": ref["mult"]}
        c["out"] = c["out"].replace(f"/{init}/", f"/{init}_head1x/")
        out.append(c)
    return out


def fixed_sweep_jc2b_cells() -> list:
    return [c for r in ("l188-s1", "r16q1-s1")
            for c in fixed_sweep_cells(FIXED_SWEEP_JC2B, (), r, 1_000_000, ("jc2b",))]


# PI 2026-11-20 (D2, "those rows get the same sweep"): every other row where a fine-tuned network ends below its own
# linear probe (JetClass-II at 1e4 and 1e5) or has its best check first (quark/gluon at 1e3, 18 of 29 cells, two of
# the three from-scratch seeds among them, so from scratch is swept there too around its 1e-3)
FIXED_SWEEP_ROWS = (("jc2b", 10_000), ("jc2b", 100_000), ("qg", 1_000))
FIXED_SWEEP_SCRATCH_QG1E3 = ("1e-4", "3e-4", "3e-3")


def fixed_sweep_rows_cells() -> list:
    out = []
    for task, n in FIXED_SWEEP_ROWS:
        scratch = FIXED_SWEEP_SCRATCH_QG1E3 if (task, n) == ("qg", 1_000) else ()
        out += fixed_sweep_cells(FIXED_SWEEP_JC2B, scratch, "l188-s1", n, (task,))
        out += fixed_sweep_cells(FIXED_SWEEP_JC2B, (), "r16q1-s1", n, (task,))
    return out


def fixed_smoke_1e3_cells() -> list:
    return [c for r in ("l188-s1", "r16q1-s1") for c in fixed_sweep_cells((FIXED_LR_PRE,), (), r, 1_000, ("top",))]


def fixed_bench_cells() -> list:
    """Validation-cost benchmark (PI 2026-11-15): top 1e4 from 188-s1 for 10 checks, validation in memory and from the
    file loader, into ft_v2/fixed_bench; not results."""
    root = "/data/results/ft_v2/fixed_bench"
    mem = {**fixed_cell("top", "l188-s1", 10_000, 1, FIXED_LR_PRE, root), "epochs": 10}
    disk = {**mem, "valmem": 0, "out": mem["out"].replace("/l188-s1/", "/l188-s1_disk/")}
    big = {**fixed_cell("jc2b", "l188-s1", 1_000_000, 1, FIXED_LR_PRE, root), "epochs": 2}    # memory of a 1e6 cell
    return [mem, disk, big]


def lrsweep_cells() -> list:
    out = []
    for task in ("top", "qg"):
        out += [cell(task, "l188-s1", SWEEP_N, 1, lr, SWEEP_ROOT, f"_lr{lr}") for lr in SWEEP_PRE]
        out += [cell(task, "", SWEEP_N, 1, lr, SWEEP_ROOT, f"_lr{lr}") for lr in SWEEP_SCRATCH]
    return out


def bench_cells(lr_pre: str, lr_scratch: str, tasks=("top", "qg"), runs=None, lr_scratch_task=None) -> list:
    """lr_scratch_task: {task: rate} where a task's own sweep chose another from-scratch rate."""
    runs = paper_runs() if runs is None else runs
    out = []
    for task in tasks:
        sizes = TASKS[task][5]
        lr_s = (lr_scratch_task or {}).get(task, lr_scratch)
        out += [cell(task, r, n, 1, lr_pre, BUDGET_ROOT) for n in sizes for r in runs]
        out += [cell(task, "", n, s, lr_s, BUDGET_ROOT) for n in sizes for s in SCRATCH_SEEDS]
    return out


def jc2b_cells(lr_pre: str, lr_scratch: str) -> list:
    """The hierarchy and the mass-output runs (the Methods' JetClass-II scope) and from scratch."""
    runs = [r for r in paper_runs() if r.split("-")[0] in ("l188", "l162", "r42q1", "r16q1", "l162mass", "r16q1mass")]
    return bench_cells(lr_pre, lr_scratch, ("jc2b",), runs)


def long_cells(task: str, lr_pre: str, lr_scratch: str) -> list:
    inits = LONG_JC2B if task == "jc2b" else paper_runs()
    out = [{**cell(task, "", LONG_N, s, lr_scratch, LONG_ROOT), "patience_from": LONG_EPOCHS - max(1, int(LONG_EPOCHS * 0.3))}
           for s in SCRATCH_SEEDS]      # weaver's flat+decay: the last 30% of the epochs decay
    out += [cell(task, r, LONG_N, 1, lr_pre, LONG_ROOT) for r in inits]
    return [{**c, "epochs": LONG_EPOCHS} for c in out]


def long_scratch_full_cells(task: str, lr_scratch: str) -> list:
    """From scratch at 1e6 with the long budget run to its last epoch, ParT's recipe in full: no early stop, the
    best validation epoch over all 160 (patience counted from the end)."""
    return [{**cell(task, "", LONG_N, s, lr_scratch, LONG_FULL_ROOT), "epochs": LONG_EPOCHS, "patience_from": LONG_EPOCHS}
            for s in SCRATCH_SEEDS]


def scratch_full_cells(lr_scratch: str, lr_scratch_qg: str) -> list:
    """From scratch below 1e6 (top and quark/gluon 1e3-1e5, JetClass and JetClass-II 1e4-1e5), each task's swept
    rate, the whole flat+decay schedule of its budget (400 epochs of 50 steps or 40 of 500), the best validation
    epoch over all."""
    out = []
    for task in ("top", "qg", "jc1", "jc2b"):
        lr = lr_scratch_qg if task == "qg" else lr_scratch
        sizes = [n for n in TASKS[task][5] if n < LONG_N]
        out += [{**(c := cell(task, "", n, s, lr, BUDGET_FULL_ROOT)), "patience_from": c["epochs"]}
                for n in sizes for s in SCRATCH_SEEDS]
    return out


def pre_full_cells(lr_pre: str) -> list:
    """The 188- and 17-class pretrained cells (three pretraining runs each) at every task and size below 1e5, their
    own recipe run to the last epoch with the best validation epoch over all, as from scratch: 36 cells, top at 1e3
    first (the size where the full schedule moved from scratch)."""
    return [{**(c := cell(task, f"{r}-s{k}", n, 1, lr_pre, PRE_FULL_ROOT)), "patience_from": c["epochs"]}
            for task, n in PRE_FULL_SIZES for r in PRE_FULL_RUNS for k in (1, 2, 3)]


# the pretrained cells of each (task, size) of PRE_FULL_SIZES as launched: the bench (top, quark/gluon), jc1, jc2b and
# kinematic-only kinds; topkin is top tagging with the kinematic-only run
PRE_FULL_TASK = {"top": ("top", "topkin"), "qg": ("qg",), "jc1": ("jc1",), "jc2b": ("jc2b",)}


def pre_full_rerun_cells(lr_pre: str, sizes) -> list:
    """The equal-stopping rerun (PI 2026-11-08, operationalised 2026-11-09): at each (task, size) where the 188- or the
    17-class cells moved, every other pretrained cell there (label sets, random partitions, flavor boundaries, mass
    models, kinematic-only), each the launched cell with only its tree and patience_from changed, as pre_full_cells."""
    sizes = [tuple(x) for x in sizes]
    if not sizes or not set(sizes) <= set(PRE_FULL_SIZES):
        raise SystemExit(f"FATAL: rerun sizes {sizes}: each one of {PRE_FULL_SIZES}")
    launched = (bench_cells(lr_pre, lr_pre, ("top", "qg", "jc1")) + jc2b_cells(lr_pre, lr_pre) + kin_cells(lr_pre))
    done = {(c["task"], c["init"], c["n"]) for c in pre_full_cells(lr_pre)}
    out = []
    for task, n in sizes:
        for o in launched:
            if o["init"] and o["task"] in PRE_FULL_TASK[task] and o["n"] == n and (o["task"], o["init"], n) not in done:
                c = cell(o["task"], o["init"], n, o["s"], o["lr"], PRE_FULL_ROOT)
                out.append({**c, "patience_from": c["epochs"]})
    return out


def sizes_readout_spec(name: str, tag: str, line: int, final: bool) -> str:
    """The half-decade sizes' CPU read-out (budget_metrics.py, trees leg2 and leg_jc2b). final: the rows' read-out,
    budget/sizes_metrics.json, refused unless every cell of sizes_row_cells(with_search=True) is DONE and none is
    missing; otherwise the search's preview, budget/sizes_search_metrics.json, rewritten at each run (drafts only,
    SIZEFIGS: nothing single-seed goes into the paper)."""
    root, out = (SIZES_ROOT, f"{SIZES_ROOT}/sizes_metrics.json") if final else \
        (SIZES_SEARCH_ROOT, f"{SIZES_SEARCH_ROOT}/sizes_search_metrics.json")
    cells = [c["out"] for c in sizes_row_cells()] if final else []
    gate = (f"for c in {' '.join(cells)}; do [ -f \"${{c}}/DONE\" ] || {{ echo \"FATAL: ${{c}} not DONE\"; exit 42; }}; done\n"
            f"          if [ -e {out} ]; then echo \"skip {out}: exists\"; exit 0; fi\n          ") if final else ""
    check = ("python3 -c \"import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if not d['missing'] else "
             "'FATAL: missing %s'%d['missing'])\" " + out + ".new\n          ") if final else ""
    return f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_ft_budget_jobs.py -- read-out of the half-decade sizes ({'rows, final' if final else 'search, preview'}). CPU only.
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 1
  activeDeadlineSeconds: 21600
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning:cu121
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -euo pipefail
          for T in 1 2 3 4 5; do git clone --depth 1 --branch "{tag}" https://github.com/raunavm/transferlearningsophon.git /workspace/repo && break; sleep 30; done
          cd /workspace/repo
          USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
          [ "${{USED}}" -le {line} ] || {{ echo "FATAL: /data is ${{USED}}% full"; exit 42; }}
          export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
          {gate}python3 experiments/FT/budget_metrics.py --root {root} --trees leg2 leg_jc2b --out {out}.new
          {check}mv {out}.new {out}
          echo "READOUT COMPLETE"
        resources:
          requests: {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
          limits:   {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
"""


def readout_spec(name: str, cells: list, tag: str, line: int, out: str) -> str:
    """A CPU read-out (experiments/FT/budget_metrics.py) of PRE_FULL_ROOT, as job-budget-readout-e: it refuses to start
    unless every cell has DONE, refuses a read-out short of a cell, and never overwrites one already written."""
    trees = sorted({TASKS[c["task"]][4] for c in cells})
    dirs = " ".join(c["out"] for c in cells)
    return f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_ft_budget_jobs.py -- read-out of the {len(cells)} equal-stopping cells (PI 2026-11-08/09). CPU only.
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 1
  activeDeadlineSeconds: 21600
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning:cu121
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -euo pipefail
          for T in 1 2 3 4 5; do git clone --depth 1 --branch "{tag}" https://github.com/raunavm/transferlearningsophon.git /workspace/repo && break; sleep 30; done
          cd /workspace/repo
          USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
          [ "${{USED}}" -le {line} ] || {{ echo "FATAL: /data is ${{USED}}% full"; exit 42; }}
          export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
          for c in {dirs}; do
            [ -f "${{c}}/DONE" ] || {{ echo "FATAL: ${{c}} not DONE"; exit 42; }}
          done
          OUT={out}
          if [ -e ${{OUT}} ]; then echo "skip ${{OUT}}: exists"; exit 0; fi
          python3 experiments/FT/budget_metrics.py --root {PRE_FULL_ROOT} --trees {" ".join(trees)} --out ${{OUT}}.new
          python3 -c "import json,sys;d=json.load(open(sys.argv[1]));n=len(d['cells']);sys.exit(0 if n=={len(cells)} and not d['missing'] else 'FATAL: %d cells, missing %s'%(n,d['missing']))" ${{OUT}}.new
          mv ${{OUT}}.new ${{OUT}}
          echo "READOUT COMPLETE"
        resources:
          requests: {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
          limits:   {{ memory: "24Gi", cpu: "4", ephemeral-storage: "5Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
"""


PRE_FULL_METRICS = f"{PRE_FULL_ROOT}/budget_prefull_metrics.json"


def long_rest_cells(lr_pre: str) -> list:
    """PI 2026-11-14 (compared networks trained identically): every pretrained run of the paper not yet fine-tuned on
    JetClass-II at 1e6 with the long budget (the label sets, both 162 + mass runs, 17 classes s2 and s3), so all 27 use
    160 epochs with the best validation epoch; their fixed-budget cells under budget/ are superseded, not deleted."""
    done = set(LONG_JC2B) | {r for r in paper_runs() if r.startswith(("rand", "flav"))}
    return [{**cell("jc2b", r, LONG_N, 1, lr_pre, LONG_ROOT), "epochs": LONG_EPOCHS} for r in paper_runs() if r not in done]


def long_ctrl_cells(lr_pre: str) -> list:
    """The five random partitions and the three controlled ones on JetClass-II at 1e6 with the long
    budget, so the JetClass-II fine-tuning figures carry the controls (PI, 2026-11-05)."""
    runs = [r for r in paper_runs() if r.startswith(("rand", "flav"))]
    return [{**cell("jc2b", r, LONG_N, 1, lr_pre, LONG_ROOT), "epochs": LONG_EPOCHS} for r in runs]


def kin_cells(lr_pre: str) -> list:
    """The kinematic-only runs on top tagging: below the full set at the swept rate, and the full set
    with ParT's fine-tuning recipe (1e-4, head x50)."""
    out = [cell("topkin", r, n, 1, lr_pre, BUDGET_ROOT) for n in TASKS["topkin"][5] for r in KIN_RUNS]
    out += [cell("topkin", r, FULL["topkin"], 1, "1e-4", BUDGET_ROOT) for r in KIN_RUNS]
    return out


def fillcheck_cells() -> list:
    """Top at the full set from 188-s1 with ParT's recipe (1e-4, head x50), zero and mean fill."""
    return [cell(task, "l188-s1", 1_200_000, 1, "1e-4", FILLCHECK_ROOT, sub)
            for task, sub in (("top", "_zero"), ("topmean", "_mean"))]


def _launch():
    spec = importlib.util.spec_from_file_location("build_mtx_launch", ROOT / "scripts" / "build_mtx_launch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CELL_SCRIPT = r"""
HALT=42
IDX=${JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}
case ${IDX} in
__CASES__  *) echo "FATAL: no cell for index ${IDX}"; exit ${HALT};;
esac
[ -f ${CELL}/DONE ] && { echo "skip ${CELL} (DONE)"; exit 0; }
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${USED}" -le __LINE__ ] || { echo "FATAL: /data at ${USED}%"; exit ${HALT}; }
case ${TASK} in
__TASKS__  *) echo "FATAL: task ${TASK}"; exit ${HALT};;
esac
python3 experiments/FT/gpu_probe.py || exit 43
RUN=/workspace/run; rm -rf ${RUN}; mkdir -p ${RUN}
if [ "${VALMEM}" = 1 ]; then
  # the same VAL jets at every check: in memory, one whole pass of VAL / batch steps; weaver's per-epoch files thinned
  VALF=${VALF:-${SUB}/val_fixed.parquet}
  TRAINARGS=(--in-memory --steps-per-epoch $((SPE / __BATCH__))); VALARGS=(--steps-per-epoch-val $((VAL / __BATCH__)))
  PRUNE=(--prune ${RUN}/net); VALRULE=fixed-set-in-memory
else
  VALF=${VALF:-${SUB}/val.parquet}
  TRAINARGS=(--samples-per-epoch ${SPE}); VALARGS=(--samples-per-epoch-val ${VAL}); PRUNE=(); VALRULE=fixed-file
fi
[ ! -f ${CELL}/DIVERGED ] || { echo "${CELL} diverged: not retried"; exit ${HALT}; }
[ ! -f ${CELL}/DONE ] || { echo "${CELL} is done"; exit 0; }
[ -d ${CELL} ] && mv ${CELL} ${CELL}.partial.$(date -u +%s)
mkdir -p ${CELL}
echo "$(date -u +%FT%TZ) pod=${POD_NAME} node=${NODE_NAME} ref=${REPO_REF}" >> ${CELL}/ATTEMPTS
if [ -n "${RUN_DIR}" ]; then
  python3 experiments/FT/ft_v2.py resolve --run-dir ${RUN_DIR} --rule best70 --link /workspace/ckpt/${INIT}.pt || exit ${HALT}
  cp /workspace/ckpt/${INIT}.pt.json ${CELL}/init_checkpoint.json
  if [ "${TASK}" = topmean ]; then
    python3 experiments/FT/fill_config.py --checkpoint /workspace/ckpt/${INIT}.pt \
      --src configs/finetune/TopReference.yaml --out ${CFG} || exit ${HALT}
    cp ${CFG} ${CELL}/
  fi
  LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt --exclude-model-weights "mod\.fc\..*")
  MULTARG=(--optimizer-option lr_mult "(r'mod\.fc\..*', ${MULT})")
  SCHED=(--lr-scheduler none); RECIPE="head_lr_mult=${MULT} lr_schedule=constant ckpt_rule=best70"
else
  LOAD=(); MULTARG=(); SCHED=(); RECIPE="head_lr_mult=1 lr_schedule=flat+decay recipe=part-from-scratch"
fi
python3 experiments/FT/smoke_checks.py manifest --out ${CELL}/ft_manifest.json task=${TASK} \
  init=${INIT:-scratch} run_dir=${RUN_DIR} checkpoint=${RUN_DIR:+/workspace/ckpt/${INIT}.pt} n_train=${N} ft_seed=${S} lr=${LR} ${RECIPE} weight_decay=0.01 \
  subset=${SUB}/train_N${N}_s1.parquet data_config=${CFG} network=${NET} num_classes=${K} batch_size=__BATCH__ \
  samples_per_epoch=${SPE} steps_per_epoch=$((SPE / __BATCH__)) max_epochs=${EP} \
  samples_per_epoch_val=${VAL} early_stop_patience=${PAT} val_rule=${VALRULE} val=${VALF} budget=v3.1
python3 experiments/FT/ft_weaver.py --seed ${S} --lean-val-metrics \
  --data-train ${SUB}/train_N${N}_s1.parquet --data-val ${VALF} --data-config ${CFG} \
  --network-config ${NET} -o num_classes ${K} -o fc_params '[(512,0.1)]' \
  --use-amp --batch-size __BATCH__ --num-workers 2 --fetch-by-files --fetch-step 1 --optimizer ranger \
  ${SCHED[@]+"${SCHED[@]}"} --optimizer-option weight_decay 0.01 ${MULTARG[@]+"${MULTARG[@]}"} \
  --start-lr ${LR} "${TRAINARGS[@]}" "${VALARGS[@]}" \
  --num-epochs ${EP} ${LOAD[@]+"${LOAD[@]}"} --model-prefix ${RUN}/net --log ${RUN}/train.log \
  > ${RUN}/stdout.log 2>&1 &
PID=$!
ES=0
python3 experiments/FT/early_stop.py watch --log ${RUN}/train.log --pid ${PID} --patience ${PAT} --patience-from ${PATFROM} \
  --max-epochs ${EP} ${PRUNE[@]+"${PRUNE[@]}"} --out ${CELL}/early_stop.json || ES=$?
wait ${PID} || true
cp ${RUN}/train.log ${RUN}/stdout.log ${CELL}/
# PI 2026-11-21, one divergence rule: a non-finite training loss is the rate's outcome, not a fault: recorded, never retried
if [ "${ES}" -eq 3 ] || grep -Eq "AvgLoss: (nan|inf|-inf)" ${RUN}/train.log; then
  cp ${CELL}/early_stop.json ${CELL}/DIVERGED 2>/dev/null || echo '{"diverged": true}' > ${CELL}/DIVERGED
  echo "FATAL: ${CELL} diverged (non-finite training loss)"; exit ${HALT}
fi
[ "${ES}" -eq 0 ] || { echo "FATAL: ${CELL}: training did not finish (early_stop rc=${ES})"; tail -30 ${RUN}/stdout.log; exit 1; }
grep -q "('steps_per_epoch', $((SPE / __BATCH__)))" ${RUN}/train.log || { echo "FATAL: weaver did not run $((SPE / __BATCH__)) steps per epoch"; exit 1; }
if [ -n "${RUN_DIR}" ]; then
  python3 experiments/FT/smoke_checks.py load-log --log ${RUN}/stdout.log
  grep -q "Parameters with lr multiplied by" ${RUN}/stdout.log || { echo "FATAL: weaver did not apply the head lr multiplier"; exit 1; }
fi
BEST=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['best_epoch'])" ${CELL}/early_stop.json)
LAST=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['last_epoch'])" ${CELL}/early_stop.json)
cmp -s ${RUN}/net_best_epoch_state.pt ${RUN}/net_epoch-${BEST}_state.pt || { echo "FATAL: weaver's best state is not epoch ${BEST}"; exit ${HALT}; }
if [ "${VALMEM}" = 1 ]; then    # every check scored all VAL jets, never fewer
  NV=$(grep -c "Processed ${VAL} entries" ${RUN}/train.log); [ "${NV}" -ge "${EP}" ] || { echo "FATAL: ${NV} of ${EP} checks scored ${VAL} jets"; exit ${HALT}; }
fi
cp ${RUN}/net_best_epoch_state.pt ${CELL}/net_best_epoch_state.pt
cp ${RUN}/net_epoch-${LAST}_state.pt ${CELL}/net_last_epoch_state.pt
case ${TASK} in
  jc1)
    weaver --predict --data-test ${TEST} --data-config ${CFG} --network-config ${NET} -o num_classes ${K} \
      -o fc_params '[(512,0.1)]' --predict-gpus 0 --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1 \
      --model-prefix ${CELL}/net_best_epoch_state.pt --predict-output ${CELL}/pred.root 2>&1 | tee ${CELL}/predict.log | tail -3
    [ -f ${CELL}/pred.root ] || { echo "FATAL: no pred.root in ${CELL}"; exit 1; }
    python3 experiments/FT/slim_outputs.py pred --file ${CELL}/pred.root;;
  *)
    python3 experiments/EVAL/extract_features.py --checkpoint ${CELL}/net_best_epoch_state.pt --num-classes ${K} \
      --arm FTB_${TASK}_${INIT:-scratch}_N${N}_s${S} --data-config ${TCFG} --data-test ${TEST} \
      --observers jet_pt jet_energy --out ${CELL}/features --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits
    if [ "${TASK}" = "qg" ]; then
      python3 experiments/EVAL/extract_features.py --checkpoint ${CELL}/net_best_epoch_state.pt --num-classes ${K} \
        --arm FTB_${TASK}_${INIT:-scratch}_N${N}_s${S}_herwig --data-config ${CFG} --data-test __HERWIG__ \
        --observers jet_pt jet_energy --out ${CELL}/features_herwig --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits
      mv ${CELL}/features_herwig/logits.npy ${CELL}/features/logits_herwig.npy
      mv ${CELL}/features_herwig/label188.npy ${CELL}/features/label_herwig.npy
    fi
    # the read-outs take logits, labels and observers only (the fine-tuned embeddings re-extract from the checkpoint):
    # features.npy (0.2-0.45 GB a cell) is checked and dropped, as in build_ft_jobs, so the rows fit under the line
    python3 -c "import numpy as np, sys; d = sys.argv[1]; F = np.load(d + '/features.npy', mmap_mode='r'); G = np.load(d + '/logits.npy', mmap_mode='r'); L = np.load(d + '/label188.npy', mmap_mode='r'); ok = F.shape[0] == G.shape[0] == L.shape[0] and np.isfinite(F).all() and np.isfinite(G).all(); sys.exit(0 if ok else 'FAIL features: ' + str((F.shape, G.shape, L.shape)))" ${CELL}/features || exit ${HALT}
    rm -f ${CELL}/features/features.npy ${CELL}/features_herwig/features.npy;;
esac
cat /sys/fs/cgroup/memory.peak > ${CELL}/memory_peak_bytes 2>/dev/null || true    # the pod's peak, to size requests
touch ${CELL}/DONE
echo "FT BUDGET CELL ${IDX} DONE: ${CELL}"
"""


def task_cases() -> str:
    out = []
    for t, (sub, cfg, k, net, _tree, _sizes, test, _mem) in TASKS.items():
        if test == "JC1_TEST":
            test_block = ("TEST=\"\"; for C in " + " ".join(JC1_CLASSES) + "; do for f in $(ls /data/JetClass/Pythia/"
                          "test_20M/${C}_*.root | sort | head -2); do TEST=\"${TEST} ${f}\"; done; done; "
                          "[ \"$(echo ${TEST} | wc -w)\" -eq 20 ] || { echo \"FATAL: JetClass test files\"; exit ${HALT}; }")
        else:
            test_block = f'TEST="{test}"'
        out.append(f"  {t}) SUB={sub}; CFG={cfg}; TCFG={TEST_CFG.get(t, cfg)}; K={k}; NET={net}; {test_block};;\n")
    return "".join(out)


# User 2026-12-13 (17:54 report, 1): a lean cell writes only what the paper reads: pred_lean.npz (per test jet the
# predicted class and the true label; experiments/FT/lean_preds.py), early_stop.json, the manifests, train.log and the
# gzipped stdout.log, and the best check's checkpoint; no pred.root, no features/, no last checkpoint
# (docs/ops/lean_outputs_audit_1213.txt). The test outputs are written on the pod's disk and reduced there.
# Substituted into a job's script only when it holds a lean cell, so no other spec's text moves.
LEAN_LINES = (
    ("cp ${RUN}/train.log ${RUN}/stdout.log ${CELL}/\n",
     'if [ "${LEAN:-0}" = 1 ]; then cp ${RUN}/train.log ${CELL}/; gzip -c ${RUN}/stdout.log > ${CELL}/stdout.log.gz; '
     "else cp ${RUN}/train.log ${RUN}/stdout.log ${CELL}/; fi\n"),
    ("cp ${RUN}/net_epoch-${LAST}_state.pt ${CELL}/net_last_epoch_state.pt\ncase ${TASK} in\n",
     '[ "${LEAN:-0}" = 1 ] || cp ${RUN}/net_epoch-${LAST}_state.pt ${CELL}/net_last_epoch_state.pt\n'
     'if [ "${LEAN:-0}" = 1 ]; then\n'
     "  case ${TASK} in\n"
     "    jc1)\n"
     "      weaver --predict --data-test ${TEST} --data-config ${CFG} --network-config ${NET} -o num_classes ${K} \\\n"
     "        -o fc_params '[(512,0.1)]' --predict-gpus 0 --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1 \\\n"
     "        --model-prefix ${CELL}/net_best_epoch_state.pt --predict-output ${RUN}/pred.root 2>&1 | tee ${CELL}/predict.log | tail -3\n"
     '      [ -f ${RUN}/pred.root ] || { echo "FATAL: no pred.root for ${CELL}"; exit 1; }\n'
     "      python3 experiments/FT/lean_preds.py jc1 --src ${RUN}/pred.root --out ${CELL}/pred_lean.npz || exit ${HALT};;\n"
     "    jc2b)\n"
     "      python3 experiments/EVAL/extract_features.py --checkpoint ${CELL}/net_best_epoch_state.pt --num-classes ${K} \\\n"
     "        --arm FTB_${TASK}_${INIT:-scratch}_N${N}_s${S} --data-config ${TCFG} --data-test ${TEST} \\\n"
     "        --observers jet_pt jet_energy --out ${RUN}/features --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits\n"
     "      python3 experiments/FT/lean_preds.py jc2b --src ${RUN}/features --out ${CELL}/pred_lean.npz || exit ${HALT}\n"
     "      cp ${RUN}/features/extract_manifest.json ${CELL}/;;\n"
     '    *) echo "FATAL: no lean output for ${TASK}"; exit ${HALT};;\n'
     "  esac\n"
     "else\n"
     "case ${TASK} in\n"),
    ("esac\ncat /sys/fs/cgroup/memory.peak", "esac\nfi\ncat /sys/fs/cgroup/memory.peak"))


# User 14 Dec (decisions on the 00:58 report, 2): a copy of a cell still pending in another job trains into
# ft_v2/copies/<same path> and is moved into place, DONE included, only if the original folder does not exist when it
# finishes; otherwise it discards its own output. The original job exits on DONE, so it never runs the cell twice.
COPY_LINES = (
    ('[ -f ${CELL}/DONE ] && { echo "skip ${CELL} (DONE)"; exit 0; }\n',
     'if [ "${COPY:-0}" = 1 ]; then REAL=${CELL}; [ -f ${REAL}/DONE ] && { echo "skip ${REAL} (DONE)"; exit 0; }; '
     'CELL=/data/results/ft_v2/copies${REAL#/data/results/ft_v2}; mkdir -p $(dirname ${CELL}); fi\n'
     '[ -f ${CELL}/DONE ] && { echo "skip ${CELL} (DONE)"; exit 0; }\n'),
    ('echo "FT BUDGET CELL ${IDX} DONE: ${CELL}"\n',
     'echo "FT BUDGET CELL ${IDX} DONE: ${CELL}"\n'
     'if [ "${COPY:-0}" = 1 ]; then\n'
     '  if [ -e ${REAL} ]; then echo "COPY DISCARDED: ${REAL} exists"; rm -rf ${CELL}\n'
     '  else mkdir -p $(dirname ${REAL}); mv ${CELL} ${REAL} && echo "COPY MOVED INTO PLACE: ${REAL}"; fi\n'
     'fi\n'))


def cell_cases(cells: list) -> str:
    return "".join(f"  {i}) TASK={c['task']}; INIT={c['init']}; RUN_DIR={c['run_dir']}; N={c['n']}; S={c['s']}; "
                   f"LR={c['lr']}; MULT={c['mult']}; EP={c['epochs']}; SPE={c['spe']}; PAT={c['patience']}; "
                   f"VAL={c['val']}; PATFROM={c.get('patience_from', 0)}; VALF={c.get('valf', '')}; VALMEM={c.get('valmem', 0)}; "
                   f"{'KEEPHEAD=1; ' if c.get('keephead') else ''}{'FRESHCLS=1; ' if c.get('freshcls') else ''}{'LEAN=1; ' if c.get('lean') else ''}{'COPY=1; ' if c.get('copy') else ''}"
                   f"CELL={c['out']};;\n" for i, c in enumerate(cells))


GPU_POOLS = ("gpu", "a100")     # nvidia.com/<pool>: NRP's A100s are their own resource (cms-ml quota 26, shared)


def cell_script(cells: list, line: int = storage_line.GENERAL, line_cap: int = storage_line.MAX) -> str:
    """The script of a job of these cells after the clone: CELL_SCRIPT with the job's substitutions (lean, self-
    supervised init, copy, kept head). Also run by scripts/build_ssl_rehearsal_job.py as one step of its job."""
    script = (CELL_SCRIPT.replace("__LINE__", str(storage_line.check(line, line_cap))).replace("__CASES__", cell_cases(cells)).replace("__TASKS__", task_cases())
              .replace("__BATCH__", str(BATCH)).replace("__HERWIG__", " ".join(HERWIG_TEST)))
    if any(c.get("lean") for c in cells):
        for old, new in LEAN_LINES:
            if script.count(old) != 1:
                raise SystemExit(f"FATAL: the cell script no longer holds the line a lean cell changes: {old!r}")
            script = script.replace(old, new)
    if any(c["init"].startswith(SSL_INIT_PREFIXES) for c in cells):
        for old, new in MPM_INIT_LINES:
            if script.count(old) != 1:
                raise SystemExit(f"FATAL: the cell script no longer holds the line a self-supervised init changes: {old!r}")
            script = script.replace(old, new)
    if any(c.get("freshcls") for c in cells):
        for old, new in FRESH_CLS_LINES:
            if script.count(old) != 1:
                raise SystemExit(f"FATAL: the cell script no longer holds the line a fresh class attention changes: {old!r}")
            script = script.replace(old, new)
    if any(c.get("copy") for c in cells):
        for old, new in COPY_LINES:
            if script.count(old) != 1:
                raise SystemExit(f"FATAL: the cell script no longer holds the line a copy changes: {old!r}")
            script = script.replace(old, new)
    if any(c.get("keephead") for c in cells):
        for old, new in KEEPHEAD_LINES:
            if script.count(old) != 1:
                raise SystemExit(f"FATAL: the cell script no longer holds the line a kept head changes: {old!r}")
            script = script.replace(old, new)
    return script


def spec(name: str, cells: list, tag: str, parallelism: int, memory: str, cpu: int = 4,
         line: int = storage_line.GENERAL, pool: str = "gpu", product: str = "", retries: int = 3,
         regions: tuple = ("us-west",), line_cap: int = storage_line.MAX) -> str:
    if pool not in GPU_POOLS:
        raise SystemExit(f"FATAL: GPU pool {pool}: one of {GPU_POOLS}")
    launch = _launch()
    script = cell_script(cells, line, line_cap)
    # a node's DNS can fail for minutes (cph-dgx-node4/5/8, 2026-11-03): six cells used up their three
    # attempts at the clone, in seconds, before reaching the training script
    script = ("set -euo pipefail\n"
              'retry () { for T in 1 2 3 4 5; do "$@" && return 0; echo "attempt ${T} failed: $1"; sleep 60; done; return 1; }\n'
              'retry git clone -q --depth 1 --branch "${REPO_REF}" https://github.com/raunavm/transferlearningsophon.git '
              "/workspace/transferlearningsophon || exit 1\ncd /workspace/transferlearningsophon\n"
              "retry pip install --no-cache-dir -q pyarrow==25.0.1 || exit 1\n" + script.lstrip("\n"))
    body = "\n".join(("          " + ln) if ln else "" for ln in script.splitlines())
    exclude = ", ".join(f'"{n}"' for n in launch.V2_BAD_NODES + launch.V2_LATER_BAD_NODES)
    if len(name) > 63:
        raise SystemExit(f"{name}: too long")
    # the A100 resource itself picks the product; the general pool lists the products we accept
    products = "" if pool == "a100" else (
        "              - key: nvidia.com/gpu.product\n                operator: In\n"
        f"                values: [{', '.join(repr(g).replace(chr(39), chr(34)) for g in ([product] if product else launch.V2_FT_GPU))}]\n")
    return f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_ft_budget_jobs.py -- fine-tuning with the fixed step budget (plan 3.1).
  name: {name}
  namespace: cms-ml
spec:
  completionMode: Indexed
  completions: {len(cells)}
  parallelism: {parallelism}
  backoffLimitPerIndex: {retries}
  podFailurePolicy:
    rules:
    - action: FailIndex
      onExitCodes: {{ containerName: main, operator: In, values: [42] }}
    - action: Ignore
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {launch.V2_IMAGE}
        command: ["/bin/bash", "-c"]
        env:
        - name: REPO_REF
          value: "{tag}"
        - name: NODE_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: spec.nodeName }} }}
        - name: POD_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }}
        args:
        - |
{body}
        resources:
          requests: {{ memory: "{memory}", cpu: "{cpu}", nvidia.com/{pool}: "1", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "{memory}", cpu: "{cpu}", nvidia.com/{pool}: "1", ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
        - {{ name: dshm, mountPath: /dev/shm }}
      tolerations:
      - {{ key: "nvidia.com/gpu", operator: "Exists", effect: "PreferNoSchedule" }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: [{", ".join(f'"{r}"' for r in regions)}]
{products}              - key: kubernetes.io/hostname
                operator: NotIn
                values: [{exclude}]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "8Gi" }}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lr-pre", default=None)
    ap.add_argument("--lr-scratch", default=None)
    ap.add_argument("--lr-scratch-qg", default=None, help="quark/gluon's own from-scratch rate (its sweep)")
    ap.add_argument("--parallelism", type=int, default=4)
    ap.add_argument("--cpu", type=int, default=4, help="CPUs per pod (3: fits CPU-starved nodes with a free GPU, PI 2026-11-06)")
    ap.add_argument("--name-suffix", default="", help="a second job of the same cells, e.g. cpu3")
    ap.add_argument("--mem", default="", help="memory per pod, overriding the rule below (64Gi: the long JetClass "
                    "cells peaked at 53 GiB over 22 pods, and 88Gi kept them off nodes with a free GPU, 2026-11-07)")
    ap.add_argument("--gpu-product", default="", help="one nvidia.com/gpu.product for every pod (the benchmark)")
    ap.add_argument("--gpu-pool", default="gpu", choices=GPU_POOLS,
                    help="a100: request nvidia.com/a100 (NRP's separate A100 pool) instead of nvidia.com/gpu")
    ap.add_argument("--part", default=None, help="with --indices: the name of one part of a kind split over GPU pools")
    ap.add_argument("--copy", action="store_true",
                    help="with --indices: lean copies of cells pending in another job (COPY_LINES; user 14 Dec, 2)")
    ap.add_argument("--indices", default=None,
                    help="comma-separated indices of the full kind's job: a -retry job of those cells only")
    ap.add_argument("--rerun", action="append", default=[], metavar="TASK:N",
                    help="pre-full-rerun / readout-pre-full: a (task, size) of PRE_FULL_SIZES that moved, e.g. top:1000")
    ap.add_argument("--regions", default="us-west",
                    help="comma-separated topology regions (user 2026-12-13, 5: others only once a test cell runs within "
                         "1.3x of its us-west wall time)")
    storage_line.add_argument(ap)
    ap.add_argument("kinds", nargs="+", choices=("lrsweep", "bench", "jc1", "jc2b", "kin", "fillcheck", "long-jc2b", "long-jc1", "long-jc2b-ctrl", "long-jc2b-rest",
                                                 "long-scratch-full", "scratch-full", "pre-full", "pre-full-rerun",
                                                 "readout-pre-full", "fixed-1e5", "fixed-1e6", "fixed-rest", "fixed-bench", "fixed-sweep",
                                                 "fixed-sweep-ext", "fixed-sweep-jc2b", "fixed-sweep-rows", "fixed-head-jc2b", "fixed-cs15", "fixed-cs15-smoke", "fixed-cs15-e", "fixed-fresh-cls", "fixed-fresh-cls-small", "fixed-fresh-cls-jc1", "fixed-sweep-all", "fixed-rate", "fixed-sweep-edge", "fixed-sweep-edge2",
                                                 "fixed-sweep-1e4", "fixed-sweep-edge3", "fixed-sweep-edge4", "fixed-sweep-edge5", "fixed-sweep-edge6", "fixed-sweep-edge7", "fixed-sweep-edge8", "fixed-sweep-edge9", "fixed-sweep-edge10", "fixed-sweep-edge11", "fixed-sweep-edge12", "fixed-sweep-edge13", "fixed-sweep-edge14", "fixed-sweep-edge15", "fixed-sweep-edge16", "fixed-sweep-edge17", "fixed-sweep-edge18", "fixed-sweep-edge19", "fixed-sweep-edge20", "fixed-smoke-diverge", "fixed-sweep-17", "fixed-smoke-1e3",
                                                 "fixed-1e4", "fixed-1e3", "fixed-sizes-smoke", "fixed-sizes-search", "fixed-sizes-ext", "fixed-sizes-rows",
                                                 "readout-sizes-search", "readout-sizes",
                                                 "ssl-search", "ssl-ext", "ssl-rows", "readout-ssl"))
    a = ap.parse_args(argv)
    ssl = [k for k in a.kinds if k.startswith("ssl-") or k == "readout-ssl"]
    if ssl and a.storage_line != storage_line.FINISHING:
        ap.error(f"{ssl}: the storage line is {storage_line.FINISHING} (user rule h): pass --storage-line {storage_line.FINISHING}")
    if a.part and not a.indices and not ssl:
        ap.error("--part needs --indices")
    if ssl and a.indices and not a.part:
        ap.error("--indices of an ssl kind needs --part (the indices are within one part)")
    if a.indices and len(a.kinds) != 1:
        ap.error("--indices needs exactly one kind")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reruns = [(t, int(float(n))) for t, n in (r.split(":") for r in a.rerun)]
    for kind in a.kinds:
        if kind == "readout-ssl":
            name = "budget-readout-ssl-raunav"
            p = OUT_DIR / f"job-{name}.yaml"
            text = ssl_readout_spec(name, a.tag, storage_line.check(a.storage_line))
            ssl_guards.check(a.tag, text)
            p.write_text(text)
            print(p)
            continue
        if kind.startswith("ssl-"):
            # one job per task and memory class (ssl_parts); --part writes one of them, --indices indexes into that part
            cells = {"ssl-search": ssl_search_cells, "ssl-ext": ssl_ext_cells, "ssl-rows": ssl_row_cells}[kind]()
            if not cells:
                raise SystemExit(f"FATAL: {kind}: no cells (SSL_SEARCH_EXT / SSL_ROW_RATE not filled)")
            for part, (mem, pc) in ssl_parts(cells).items():
                if a.part and part != a.part:
                    continue
                name = f"ft-budget-{kind}-{part}-raunav"
                if a.indices:
                    pc, name = [pc[int(i)] for i in a.indices.split(",")], name.replace("-raunav", "-retry-raunav")
                if a.name_suffix:
                    name = name.replace("-raunav", f"-{a.name_suffix}-raunav")
                p = OUT_DIR / f"job-{name}.yaml"
                text = spec(name, pc, a.tag, a.parallelism, a.mem or mem, a.cpu, a.storage_line, a.gpu_pool,
                            a.gpu_product, regions=tuple(a.regions.split(",")))
                ssl_guards.check(a.tag, text)
                p.write_text(text)
                print(p, len(pc), "cells")
            continue
        if kind in ("readout-sizes-search", "readout-sizes"):
            name = f"budget-{kind}-raunav"
            p = OUT_DIR / f"job-{name}.yaml"
            p.write_text(sizes_readout_spec(name, a.tag, storage_line.check(a.storage_line), kind == "readout-sizes"))
            print(p)
            continue
        if kind == "readout-pre-full":
            if not a.lr_pre:
                ap.error("readout-pre-full needs --lr-pre")
            cells = pre_full_cells(a.lr_pre) + (pre_full_rerun_cells(a.lr_pre, reruns) if reruns else [])
            name = "budget-readout-prefull-raunav"
            p = OUT_DIR / f"job-{name}.yaml"
            p.write_text(readout_spec(name, cells, a.tag, storage_line.check(a.storage_line), PRE_FULL_METRICS))
            print(p, len(cells), "cells")
            continue
        if kind == "lrsweep":
            cells, mem = lrsweep_cells(), "48Gi"
        elif kind == "fillcheck":
            cells, mem = fillcheck_cells(), "48Gi"
        elif kind.startswith("fixed-"):     # the one rule's rates are fixed (FIXED_LR_*), not taken from the sweep flags
            cells = {"fixed-1e5": lambda: fixed_cells({100_000}), "fixed-1e6": lambda: fixed_cells({1_000_000}),
                     "fixed-rest": lambda: fixed_cells({1_000, 10_000}), "fixed-1e4": lambda: fixed_cells({10_000}),
                     "fixed-1e3": lambda: fixed_cells({1_000}), "fixed-bench": fixed_bench_cells,
                     "fixed-sweep": fixed_sweep_cells,
                     "fixed-sweep-ext": lambda: fixed_sweep_cells(FIXED_SWEEP_PRE_EXT, ()),
                     "fixed-sweep-17": lambda: fixed_sweep_cells(FIXED_SWEEP_17, (), "r16q1-s1"),
                     "fixed-sweep-jc2b": fixed_sweep_jc2b_cells,
                     "fixed-sweep-rows": fixed_sweep_rows_cells,
                     "fixed-head-jc2b": fixed_head_jc2b_cells,
                     "fixed-cs15": cs15_cells, "fixed-cs15-smoke": lambda: cs15_cells(smoke=True),
                     "fixed-cs15-e": part_e_cells, "fixed-fresh-cls": fresh_cls_cells,
                     "fixed-fresh-cls-small": fresh_cls_small_cells, "fixed-fresh-cls-jc1": fresh_cls_jc1_cells,
                     "fixed-sweep-all": fixed_sweep_all_cells,
                     "fixed-rate": fixed_rate_cells,
                     "fixed-sweep-edge": fixed_sweep_edge_cells,
                     "fixed-sweep-edge2": fixed_sweep_edge2_cells,
                     "fixed-sweep-1e4": fixed_sweep_1e4_cells,
                     "fixed-sweep-edge3": fixed_sweep_edge3_cells,
                     "fixed-sweep-edge4": fixed_sweep_edge4_cells,
                     "fixed-sweep-edge5": fixed_sweep_edge5_cells,
                     "fixed-sweep-edge6": fixed_sweep_edge6_cells,
                     "fixed-sweep-edge7": fixed_sweep_edge7_cells,
                     "fixed-sweep-edge8": fixed_sweep_edge8_cells,
                     "fixed-sweep-edge9": fixed_sweep_edge9_cells,
                     "fixed-sweep-edge10": fixed_sweep_edge10_cells,
                     "fixed-sweep-edge11": fixed_sweep_edge11_cells,
                     "fixed-sweep-edge12": fixed_sweep_edge12_cells,
                     "fixed-sweep-edge13": fixed_sweep_edge13_cells,
                     "fixed-sweep-edge14": fixed_sweep_edge14_cells,
                     "fixed-sweep-edge15": fixed_sweep_edge15_cells,
                     "fixed-sweep-edge16": fixed_sweep_edge16_cells,
                     "fixed-sweep-edge17": fixed_sweep_edge17_cells,
                     "fixed-sweep-edge18": fixed_sweep_edge18_cells,
                     "fixed-sweep-edge19": fixed_sweep_edge19_cells,
                     "fixed-sweep-edge20": fixed_sweep_edge20_cells,
                     "fixed-smoke-diverge": fixed_smoke_diverge_cells,
                     "fixed-smoke-1e3": fixed_smoke_1e3_cells,
                     "fixed-sizes-smoke": sizes_smoke_cells,
                     "fixed-sizes-search": lambda: sizes_search_cells(skip=sizes_smoke_cells()),
                     "fixed-sizes-ext": sizes_ext_cells, "fixed-sizes-rows": sizes_row_cells}[kind]()
            if kind in ("fixed-sizes-ext", "fixed-sizes-rows"):
                cells = longest_first(cells)
            # sized to measured use (NRP blocks accounts whose pods use little of what they request, 2026-11-10/15):
            # small cells ~16 GiB before the in-memory checks; 1e6 set from the smoke cell (fixed-bench index 2)
            mem = "24Gi"
        else:
            if not (a.lr_pre and a.lr_scratch):
                ap.error(f"{kind} needs --lr-pre and --lr-scratch (from the sweep)")
            per_task = {"qg": a.lr_scratch_qg} if a.lr_scratch_qg else None
            cells = {"bench": lambda: bench_cells(a.lr_pre, a.lr_scratch, ("top", "qg"), lr_scratch_task=per_task),
                     "jc1": lambda: bench_cells(a.lr_pre, a.lr_scratch, ("jc1",)),
                     "jc2b": lambda: jc2b_cells(a.lr_pre, a.lr_scratch),
                     "kin": lambda: kin_cells(a.lr_pre),
                     "long-jc2b": lambda: long_cells("jc2b", a.lr_pre, a.lr_scratch),
                     "long-jc1": lambda: long_cells("jc1", a.lr_pre, a.lr_scratch),
                     "long-jc2b-ctrl": lambda: long_ctrl_cells(a.lr_pre),
                     "long-jc2b-rest": lambda: long_rest_cells(a.lr_pre),
                     "pre-full": lambda: pre_full_cells(a.lr_pre),
                     "pre-full-rerun": lambda: pre_full_rerun_cells(a.lr_pre, reruns),
                     "scratch-full": lambda: scratch_full_cells(a.lr_scratch, a.lr_scratch_qg or a.lr_scratch),
                     "long-scratch-full": lambda: (long_scratch_full_cells("jc2b", a.lr_scratch)
                                                   + long_scratch_full_cells("jc1", a.lr_scratch))}[kind]()
            mem = "48Gi" if kind in ("bench", "kin", "pre-full-rerun") else "64Gi"
        if any(c["n"] >= 1_000_000 for c in cells):
            # weaver holds a whole training file in memory: 48Gi OOM-killed the top fill check at
            # 1.2M jets four times (2026-11-02); the old full-size top fine-tunings ran at 88Gi
            mem = FULL_MEM
        mem = a.mem or mem
        name = f"ft-budget-{kind}-raunav"
        if a.indices:
            cells = [cells[int(i)] for i in a.indices.split(",")]
            if a.copy:
                cells = [{**c, "copy": 1, "lean": 1} for c in cells]
            # --part: one part of a kind split over GPU pools (disjoint indices, never also run by another job)
            name = f"ft-budget-{kind}-{a.part}-raunav" if a.part else f"ft-budget-{kind}-retry-raunav"
        if a.name_suffix:
            name = name.replace("-raunav", f"-{a.name_suffix}-raunav")
        p = OUT_DIR / f"job-{name}.yaml"
        p.write_text(spec(name, cells, a.tag, a.parallelism, mem, a.cpu, a.storage_line, a.gpu_pool, a.gpu_product,
                          retries=PART_E_RETRIES if kind in ("fixed-cs15-e", "fixed-fresh-cls") else 0 if kind in ("fixed-fresh-cls-small", "fixed-fresh-cls-jc1") else 3, regions=tuple(a.regions.split(",")),
                          line_cap=storage_line.ROWS_MAX if kind == "fixed-sizes-rows" else storage_line.MAX))
        print(p, len(cells), "cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())

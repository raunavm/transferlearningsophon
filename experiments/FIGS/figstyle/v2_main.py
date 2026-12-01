#!/usr/bin/env python3
"""The paper's main and appendix figures (PI 2026-11-30, ledger 36, part C: the figures of commit 8f73f2d1 restored,
then only the listed fixes), drawn from the gallery's parts with the rewrite's names (RW-5):

    python3 experiments/FIGS/figstyle/v2_main.py [--outdir paper/journal/v2/figures] [--check]

  fig1_design         Fig. 1: the PI's figure (fig1_design.build(nested=False)), rows named 188 and 17 classes
  fig2_accuracy       Fig. 2: accuracy against the label set, linear probe and fine-tuned, trained from scratch dashed
  fig3_classes        Fig. 3: per-class recall of the 43- and 17-class models against the 188-class one; Rej50 of the
                      pairs of classes, one row a pair
  fig5_resonance      Fig. 4: X->bb and X->bs, signal efficiency against background efficiency, the ratio to 188 classes
  fig4_training_size  Fig. 5: fine-tuned JetClass-II and JetClass accuracy against the number of training jets, with
                      the difference to 188 classes
  fig_separation      Fig. A.1: frozen 188-class linear-probe accuracy against the separation S of each label set
  figA_pairs          the pair curves of the six pairs of classes, one figure (ledger 36, B7)
  figA5               validation accuracy of the pretraining runs against epoch

Rules of the five main figures (ledger 36): 15 cm wide, text at least 8 pt; colour the label set only; open or dashed
the linear probe, filled or solid fine-tuned, dark grey dashed trained from scratch; at most one legend, inside a
panel, or direct labels; a lower panel 40% of its panel's height (the upper and lower parts together).
Every number is the build's, through the gallery's loaders (gallery_common: the probe fits, the complete fine-tuning
read-out budget/fixed_metrics.json, the curve files, pairs_rej50.csv); a bar or band is the standard deviation over runs.
--check: figcheck's measured findings per figure (<stem>_check.json) and its print-size rasters.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import pathlib
import re

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import gallery_common as C  # noqa: E402
import gallery_labelset as G  # noqa: E402
import gallery_perclass as PC  # noqa: E402
import gallery_physics as PH  # noqa: E402
import gallery_roc as R  # noqa: E402
import lines_v6 as L  # noqa: E402
import style_v5 as S  # noqa: E402

M = C.M
OUT = C.P.REPO / "paper/journal/v2/figures"
# RW-5: one name each; the random groupings of a class pair by whether they merge it (LEDGER PS-5)
NAMES = {"RAND": "17 classes, random grouping", "RAND_MERGED": "17 classes, random grouping, pair merged",
         "RAND_APART": "17 classes, random grouping, pair apart", "L162_MASS": "162 classes + mass regression",
         "R16_Q1_MASS": "17 classes + mass regression", "SCRATCH": "trained from scratch", "SOPHON": "Sophon (released)",
         "INIT_BN": "untrained network"}
OUTPUT_SCORES = "(output scores)"        # Sophon's X->bb discriminant, summed from the network's output scores
REJ30 = r"$\mathrm{Rej}_{30\%}$"         # ParT's notation
PERCENT = 100.0                          # PI 2026-11-25 (ledger 32.3): accuracy in percent on every accuracy axis
SUMMARY_ROWS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "L162_MASS", "R16_Q1_MASS")     # Table 2's pretrained rows
PAIR_NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND_MERGED", "RAND_APART")
SIZE_NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "SCRATCH")
SIZE_PANELS = tuple((key, ds, met, {"qg": "Quark/gluon"}.get(key, title)) for key, ds, met, title in G.SIZE5
                    if key != "qg_herwig")
SIZE_Y = {"accuracy": "Accuracy (%)", "r30": f"Rejection ({REJ30})"}
XBX_NETS = ("L188", "L162", "R42_Q1", "R16_Q1")
X_EPS_B = r"Background efficiency ($\varepsilon_B$)"
VAL_LEGEND_W = 5.6                        # cm: "162 classes + mass regression" and its key beside Fig. A5's panel
LOWER = 0.4            # ledger 36: a lower panel 40% of its panel's height, upper and lower parts together
LOWER_OF_UPPER = LOWER / (1 - LOWER)      # the same as a share of the upper part's height
RATIO_LABEL = "<ratio>"                   # figcheck: a lower panel, part of the panel above it
DIRECT = "direct label"                   # figcheck: a label of a line or marker, inside its panel
GREY_NOTE = "#6B6B6B"                     # the grey notes under the pair names of Fig. 3(c)
DOT, BAR = 4.0, 1.0                       # pt: a mean's point and its standard-deviation bar in the point plots
MEAN_DOT = 5.0                            # pt: the separation figure's points


@contextlib.contextmanager
def names():
    """The rewrite's names in every legend the gallery's parts draw, for the length of a drawing."""
    legend, tag = dict(S.LEGEND), PH.DIRECT_TAG
    S.LEGEND.update(NAMES)
    PH.DIRECT_TAG = OUTPUT_SCORES
    try:
        yield
    finally:
        S.LEGEND.clear()
        S.LEGEND.update(legend)
        PH.DIRECT_TAG = tag


def v2_style() -> None:
    S.use_style5(simplify=True)


@contextlib.contextmanager
def before_save(hook):
    """hook(fig) runs on a figure the gallery's parts draw, before it is saved."""
    save = S.save

    def with_hook(fig, out):
        hook(fig)
        return save(fig, out)
    S.save = with_hook
    try:
        yield
    finally:
        S.save = save


def _pct(value):
    """A value function of gallery_labelset (_hv_values' value(m)) in percent."""
    return lambda m: None if (x := value(m)) is None else PERCENT * x


def _pct_series(maker):
    """A training-size series maker (gallery_labelset._tuned, _probe) with its accuracy panels in percent."""
    def make(key, ds, met):
        series, line, mark, label = maker(key, ds, met)
        if met == "accuracy":
            series = {n: [PERCENT * v for v in vals] for n, vals in series.items()}
        return series, line, mark, label
    return make


def _msd(v) -> tuple:
    v = [float(x) for x in v]
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def _point(ax, x, y, v, colour, filled=True, marker="o", horizontal=False, size=DOT, msd=None) -> None:
    """A mean over runs v (or msd: the mean and SD) with a bar of their standard deviation; filled False an open
    marker."""
    m, sd = msd or _msd(v)
    if sd:
        kw = {"xerr" if horizontal else "yerr": sd}
        ax.errorbar(x if not horizontal else m, y if horizontal else m, **kw, fmt="none", ecolor=colour,
                    elinewidth=BAR, capsize=0, zorder=2.5)
    size = size * (S.STAR_SCALE if marker == "*" else 1.0)
    ax.plot([m if horizontal else x], [y if horizontal else m], linestyle="none", marker=marker, markersize=size,
            markeredgecolor=colour, markeredgewidth=0.9, zorder=2.7, markerfacecolor=colour if filled else "white")


def _spread(ys: list, hs: list, lo: float, hi: float) -> list:
    """Centres ys of items hs high moved apart until none overlap, in their order, kept within lo and hi where the room
    allows."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out, h = [ys[i] for i in order], [hs[i] for i in order]
    gap = [(h[k - 1] + h[k]) / 2 for k in range(len(h))]
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gap[k])
    if out and out[-1] > hi - h[-1] / 2:
        out[-1] = hi - h[-1] / 2
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1] - gap[k + 1])
    if out and out[0] < lo + h[0] / 2:
        out[0] = lo + h[0] / 2
        for k in range(1, len(out)):
            out[k] = max(out[k], out[k - 1] + gap[k])
    res = [0.0] * len(ys)
    for k, i in enumerate(order):
        res[i] = out[k]
    return res


# ------------------------------------------------------------------ Fig. 1
FIG1_ROWS = {"Fine": 188, "Coarse": 17}      # ledger 36: the rows "Fine" and "Coarse" named by their label sets


def draw_fig1(path: pathlib.Path) -> None:
    """The PI's Fig. 1 (fig1_design.build(nested=False), 13 cm at 8 pt) on the 15 cm text width at 1:1, the drawing
    centred; its rows "Fine" and "Coarse" become "188 classes" and "17 classes" in their colours, beside the row."""
    import fig1_design as F
    fig = F.build(nested=False)
    ax = fig.axes[0]
    pad = (S.PRINT_W - F.W) / 2
    fig.set_size_inches(S.PRINT_W / 2.54, fig.get_figheight())
    ax.set_xlim(-pad, F.W + pad)
    yfine = next(t.get_position()[1] for t in ax.texts if t.get_text() == "Fine")
    first = min(p.get_x() for p in ax.patches if isinstance(p, matplotlib.patches.Rectangle)
                and abs(p.get_y() + p.get_height() / 2 - yfine) < 0.02)       # the row's first square
    for t in ax.texts:
        if t.get_text() in FIG1_ROWS:
            n = FIG1_ROWS[t.get_text()]
            t.set_text(f"{n} classes")
            t.set_color(F.C[n])
            t.set_x(first - 0.25)
            t.set_horizontalalignment("right")
    fig.exact_size = True
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 2: accuracy against the label set
ACC_ROWS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")
ACC_X = (0.0, 1.0, 2.0, 3.0, 5.0)        # ledger 36: the random grouping apart from the nested sets by a gap
ACC_TICKS = ("188", "162", "43", "17", "17,\nrandom")
ACC_PANELS = (("jc2", 1_000_000, "jc2_188", "JetClass-II"), ("jc1", 1_000_000, "jc1", "JetClass"))
ACC_STACKED = ("jc1",)      # the linear probe and the fine-tuned models far apart: two stacked parts, the axis broken
ACC_MODES = {"ft": ("fine-tuned", "#000000", True), "probe": ("linear probe", "#888888", False)}
ACC_W, ACC_LEFT, ACC_WGAP, ACC_GAP = 6.1, 1.35, 1.45, 0.25     # cm; ACC_GAP between the parts of a broken axis
ACC_DOT = 7.0                                                  # pt (ledger 36)
ACC_DODGE = 0.14             # review of 61fd086: one axis, the fine-tuned left of the linear probe, both visible
ACC_LEGEND_ROOM = 0.34                                         # the share of (a)'s height under its lowest point


def accuracy_values(key: str, n: int, ds: str) -> dict:
    """{"probe": {row: runs}, "ft": {row: runs}, "scratch": runs}, in percent: Table 2's linear probes and Table 3's
    fine-tuned cells (at n jets) and the network trained from scratch, through the tables' value functions."""
    cell = (key, n, ds, "accuracy")
    out = {mode: {r: G._hv_values(r, _pct(fn(*cell)), cell) for r in ACC_ROWS}
           for mode, fn in (("probe", G._probe_value), ("ft", G._ft_value))}
    out["scratch"] = [PERCENT * v for v in G._scratch_value(*cell)]
    if not all(out["scratch"]) or not all(v for d in (out["probe"], out["ft"]) for v in d.values()):
        raise C.Absent(f"accuracy against the label set, {key}: a cell without runs")
    return out


def _acc_mode(ax, vals: dict, mode: str, dx: float = 0.0) -> list:
    """One mode's points (filled fine-tuned, open linear probe) in each label set's colour, not joined (the x axis is
    categorical); returns the values that set the axis range."""
    filled = ACC_MODES[mode][2]
    ends = []
    for x, r in zip(ACC_X, ACC_ROWS):
        _point(ax, x + dx, None, vals[r], S.SERIES[r], filled=filled, size=ACC_DOT)
        m, sd = _msd(vals[r])
        ends += [m - sd, m + sd]
    return ends


def _scratch_line(ax, v: list) -> list:
    m, sd = _msd(v)
    ax.axhspan(m - sd, m + sd, color=S.SERIES["SCRATCH"], alpha=L.BAND, linewidth=0, zorder=0.9)
    ax.axhline(m, color=S.SERIES["SCRATCH"], linestyle="--", linewidth=S.LW_CURVE, zorder=1.0)
    return [m - sd, m + sd]


def _ylim(ax, vals: list, pad: float = 0.12) -> None:
    lo, hi = min(vals), max(vals)
    d = (hi - lo or 1.0) * pad
    ax.set_ylim(lo - d, hi + d)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))


def _acc_x(ax, labels: bool) -> None:
    ax.set_xlim(-0.5, ACC_X[-1] + 0.5)
    ax.xaxis.set_major_locator(ticker.FixedLocator(ACC_X))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(ACC_TICKS) if labels else ticker.NullFormatter())
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def _break_y(upper, lower) -> None:
    """The two slashes of a broken y axis on each side, at the upper part's bottom and the lower part's top."""
    upper.spines["bottom"].set_visible(False)
    lower.spines["top"].set_visible(False)
    upper.tick_params(axis="x", which="both", bottom=False)
    lower.tick_params(axis="x", which="both", top=False)
    for ax, y in ((upper, 0.0), (lower, 1.0)):
        ax.plot([0, 1], [y, y], transform=ax.transAxes, marker=[(-1, -0.6), (1, 0.6)], markersize=4.0,
                linestyle="none", color="#000000", markeredgewidth=S.LW_THIN, clip_on=False, zorder=5)


def draw_fig2(path: pathlib.Path) -> None:
    """Accuracy (%) against the label set, 188, 162, 43, 17 classes and the random grouping, for the linear probe on the
    frozen features and the fine-tuned models (10^6 jets), the network trained from scratch a dashed line with its
    band; JetClass-II one axis, JetClass two stacked parts, the axis broken between the two modes. The legend inside
    the panel of JetClass-II."""
    h = 0.72 * ACC_W
    top = 0.6
    fig = S.figure_cm(S.PRINT_W, top + h + 1.55)
    mains = []
    for k, (key, n, ds, title) in enumerate(ACC_PANELS):
        vals = accuracy_values(key, n, ds)
        x = ACC_LEFT + k * (ACC_W + ACC_WGAP)
        if key in ACC_STACKED:
            hp = (h - ACC_GAP) / 2
            upper = S.axes_cm(fig, x, top, ACC_W, hp)
            lower = S.axes_cm(fig, x, top + hp + ACC_GAP, ACC_W, hp, sharex=upper)
            lower.set_label("<break>")                  # figcheck: a part of its panel, beyond the break
            _ylim(upper, _acc_mode(upper, vals["ft"], "ft") + _scratch_line(upper, vals["scratch"]))
            _ylim(lower, _acc_mode(lower, vals["probe"], "probe"))
            _break_y(upper, lower)
            upper.tick_params(axis="x", which="both", labelbottom=False)     # shared x: the labels on the lower part only
            parts, main = (upper, lower), upper
            upper.yaxis.set_label_coords(-0.14, -ACC_GAP / 2 / hp)
        else:
            main = S.axes_cm(fig, x, top, ACC_W, h)
            ends = (_acc_mode(main, vals["ft"], "ft", -ACC_DODGE) + _acc_mode(main, vals["probe"], "probe", ACC_DODGE)
                    + _scratch_line(main, vals["scratch"]))
            _ylim(main, ends)
            lo, hi = main.get_ylim()           # the legend's room: the lowest third of the panel free of points
            main.set_ylim(min(lo, (min(ends) - ACC_LEGEND_ROOM * hi) / (1 - ACC_LEGEND_ROOM)), hi)
            parts = (main,)
        for ax in parts:
            S.fine_grid(ax)
            _acc_x(ax, ax is parts[-1])
        for ax in parts[:-1]:
            ax.tick_params(axis="x", which="both", labelbottom=False)
        S.title(main, f"({'ab'[k]}) {title}")
        S.labels(main, ylabel="Accuracy (%)")
        S.labels(parts[-1], xlabel="Pretraining label set (classes)")
        mains.append(main)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=ACC_DOT,
                      markerfacecolor="#000000" if ACC_MODES[m][2] else "white", markeredgecolor="#000000",
                      markeredgewidth=0.9) for m in ("ft", "probe")]
    handles.append((Patch(facecolor=S.SERIES["SCRATCH"], alpha=L.BAND, linewidth=0),
                    Line2D([], [], color=S.SERIES["SCRATCH"], linestyle="--", linewidth=S.LW_CURVE)))
    S.legend(mains[0], handles=handles, labels=[ACC_MODES["ft"][0], ACC_MODES["probe"][0], S.LEGEND["SCRATCH"]],
             loc="lower left")
    S.save(fig, path)


# ------------------------------------------------------------------ the separation figure (appendix A.1)
SEP_CSV = C.P.DATA / "stats" / "a1_separation.csv"
SEP_KEY = {"RAND2_p1": "RAND", "RAND2_p2": "RAND", "RAND2_p3": "RAND", "RAND2_p4": "RAND", "RAND2_p5": "RAND"}
SEP_ORDER = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "FLAV_F0", "FLAV_F1", "FLAV_F1R")


def separation_rows() -> list:
    """[(label set, its colour key, S, accuracy %, SD %)] of the build's file stats/a1_separation.csv (twelve label
    sets: nested, five random groupings, three flavor-boundary groupings)."""
    rows = list(csv.DictReader(SEP_CSV.open()))
    if len(rows) != 12:
        raise SystemExit(f"FATAL: {SEP_CSV.name} has {len(rows)} label sets, not 12")
    return [(r["label_set"], SEP_KEY.get(r["label_set"], r["label_set"]), float(r["S"]), PERCENT * float(r["accuracy"]),
             PERCENT * float(r["accuracy_sd"]) if r["accuracy_sd"] else 0.0) for r in rows]


def draw_fig_separation(path: pathlib.Path) -> None:
    """Frozen 188-class linear-probe accuracy on JetClass-II against the confusion-weighted separation S of each label
    set, every pretrained label set a point in its colour and marker with its SD bar; the legend beside the panel."""
    w, h, left, top = 7.4, 0.72 * 7.4, 1.5, 0.35
    fig = S.figure_cm(S.PRINT_W, top + h + 1.15)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fine_grid(ax)
    xs, ys = [], []
    for _, key, s, acc, sd in separation_rows():
        if sd:
            ax.errorbar([s], [acc], yerr=sd, fmt="none", ecolor=S.SERIES[key], elinewidth=BAR, capsize=0, zorder=2.5)
        ax.plot([s], [acc], linestyle="none", marker=S.MARKERS[key],
                markersize=MEAN_DOT * (S.STAR_SCALE if S.MARKERS[key] == "*" else 1),
                markerfacecolor=S.SERIES[key], markeredgecolor=S.SERIES[key], zorder=2.7)
        xs += [s]
        ys += [acc - sd, acc + sd]
    ax.set_xlim(min(xs) - 0.04, max(xs) + 0.04)
    d = 0.08 * (max(ys) - min(ys))
    ax.set_ylim(min(ys) - d, max(ys) + d)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    S.labels(ax, xlabel=r"Confusion-weighted separation $S$", ylabel="Linear probe, JetClass-II (%)")
    handles = [Line2D([], [], linestyle="none", marker=S.MARKERS[k], markersize=MEAN_DOT, color=S.SERIES[k],
                      label=("17 classes, random\ngrouping, one run each" if k == "RAND" else S.LEGEND[k]))
               for k in SEP_ORDER]
    x = left + w + 0.5
    S.slot_legend(fig, handles, x, top, S.PRINT_W - x - 0.1, h)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 3: classes and pairs of classes
def _recall(fig, slots: list, rows: tuple) -> list:
    """gallery_perclass._draw_grid's panel for linear probes only (GO-9), one per (compared, reference) of rows at
    slots [(x, top, w)] cm: each class's recall (%) against its recall under the reference, means over runs with bars of
    the run spread and the bootstrap over test jets, coloured by what the panel's labels merge the class with, every
    point solid (ledger 36). One range for every panel. Returns the axes and the legend's handles (the merge kinds)."""
    get = PC.SOURCES["jc2"][0]
    if not PC._mean(get, "L188"):
        raise C.Absent(PC.ABSENT)

    def side(row):
        m, sd, bt = PC._mean(get, row), PC._sd(get, row), PC._boot_mean("jc2", 0, row)
        return {c: (PERCENT * m[c], PERCENT * float(np.hypot(sd[c], bt.get(c, 0.0)))) for c in m}
    ref = {b: side(b) for b in {b for _, b in rows}}
    pts = [[(ref[b][c][0], v[0], c, ref[b][c][1], v[1]) for c, v in side(a).items() if c in ref[b]] for a, b in rows]
    vals = [v for panel in pts for x, y, _, ex, ey in panel for v in (x - ex, y - ey, x + ex, y + ey)]
    pad = 0.04 * (max(vals) - min(vals))
    lim = (min(vals) - pad, max(vals) + pad)
    looks = [PC._look("jc2", a) for a, _ in rows]
    axes = []
    for k, ((a, b), panel, (look, _), (x0, y0, w)) in enumerate(zip(rows, pts, looks, slots)):
        ax = S.axes_cm(fig, x0, y0, w, w)
        S.fine_grid(ax)
        ax.plot(lim, lim, **S.REFERENCE)
        for x, y, c, ex, ey in panel:
            colour, marker, _, z = look(c)
            ax.errorbar(x, y, xerr=ex or None, yerr=ey or None, fmt="none", ecolor=colour, elinewidth=0.4, capsize=0,
                        alpha=0.6, zorder=z - 0.1)
            ax.plot(x, y, color=colour, marker=marker, markersize=PC.DOT[2], linestyle="none", zorder=z,
                    markerfacecolor=colour, markeredgewidth=0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        S.title(ax, f"({'abcdefg'[k]}) {S.LEGEND[a]}")
        S.labels(ax, xlabel=f"Recall (%), {S.LEGEND[b]}", ylabel=f"Recall (%), {S.LEGEND[a]}")
        axes.append(ax)
    return axes, PC._handles("jc2", set().union(*(kinds for _, kinds in looks)))


# PI 2026-11-25 (ledger 33.2(b)): X->gg against X->qq, a binary linear probe on the class-balanced test jets
GG_QQ = C.P.DATA / "stats" / "ledger33_exports.json"
GG_QQ_TITLE = r"$X\to gg$ vs $q\bar{q}$"
# Fig. 3(c): the pairs, one row each, in the family's order with X->gg vs X->qq after the resonance pairs
PAIRS_C = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "gg_vs_qq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
PAIRS_CSV = C.P.DATA / "pairs_rej50.csv"
NESTED = (("L162", "162"), ("R42_Q1", "43"), ("R16_Q1", "17"))
RANDOM_LABEL = {"RAND_MERGED": "merged", "RAND_APART": "apart"}     # ledger 36: their direct labels on the top row
PAIR_TOP_LABEL = {k: f"random, {v}" for k, v in RANDOM_LABEL.items()}   # review of 61fd086: name the random grouping
PAIR_HEADER = 0.95           # rows above the top row for its labels' column
PAIR_DODGE = 0.12            # a row's six lanes, one a label set, in row units
PAIR_ROW = 0.95              # cm: a row of Fig. 3(c)
ARROW = 1.55                 # a lower bound's arrow runs from its floor to ARROW times it


def pair_rej50() -> dict:
    """{pair: {network: (Rej50, its SD, bound)}} from the build's pairs_rej50.csv: the mean and SD over runs, or, where
    a run lets fewer than 20 background jets through (rej50_n_below_min > 0), the floor (background jets / 20) as a
    lower bound with no SD; a network with no run (no random grouping keeps a QCD pair apart) left out."""
    out = {}
    with PAIRS_CSV.open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if int(r["n_runs"]) == 0:
                continue
            bound = int(r["rej50_n_below_min"]) > 0
            v = (float(r["rej50_floor"]), 0.0, True) if bound else (float(r["rej50_mean"]),
                                                                   float(r["rej50_sd"] or 0.0), False)
            out.setdefault(r["pair"], {})[r["label_set"]] = v
    if set(out) != set(PAIRS_C):
        raise SystemExit(f"FATAL: {PAIRS_CSV.name}: pairs {sorted(out)} are not Fig. 3(c)'s")
    return out


def pair_status(k: str, net: str) -> str:
    """"merged", "partly" or "apart": whether a nested label set puts every class of the pair's two sides in one class,
    some of them, or none (the label maps, mlst_results.merge_status; the export's status for X->gg vs X->qq)."""
    if k == "gg_vs_qq":
        return json.loads(GG_QQ.read_text())["gg_vs_qq"]["status_of_label_sets"][net]
    return R.PAIR_STATUS[net][k]


def merge_note(k: str) -> str:
    """Where the nested sets merge a pair (ledger 36: "one class at 17", "from 43 on")."""
    st = {n: pair_status(k, net) for net, n in NESTED}
    first = next(n for n, s in st.items() if s == "merged")
    note = "one class at 17" if first == "17" else f"from {first} on"
    partly = [n for n, s in st.items() if s == "partly"]
    return f"partly at {partly[0]}, {note}" if partly else note


def _pair_title(k: str) -> str:
    return GG_QQ_TITLE if k == "gg_vs_qq" else R.PAIR_TITLE[k]


def _pair_colour(net: str) -> str:
    """The label set's colour; both kinds of random grouping the random grouping's (ledger 36: colour the label set)."""
    return S.SERIES["RAND" if net in RANDOM_LABEL else R._style(net)]


def _lane(i: int, j: int) -> float:
    return i + (j - (len(PAIR_NETS) - 1) / 2) * PAIR_DODGE


def _pairs_panel(ax) -> None:
    """Fig. 3(c): one row a pair, Rej50 on a log axis; one filled marker a label set in its colour and shape, in its
    lane of the row, the mean over runs with its standard deviation, or at its floor with an arrow where the test jets
    bound it from below; under each pair's name in grey where the nested sets merge it; the top row's markers
    labelled directly."""
    vals = pair_rej50()
    xs, ends = [], {}
    for i, k in enumerate(PAIRS_C):
        for j, net in enumerate(PAIR_NETS):
            if net not in vals[k]:
                continue
            v, sd, bound = vals[k][net]
            key, y = R._style(net), _lane(i, j)
            colour, marker = _pair_colour(net), S.MARKERS.get(net, S.MARKERS[key])
            _point(ax, None, y, None, colour, marker=marker, horizontal=True, msd=(v, sd))
            if bound:
                ax.annotate("", xy=(v * ARROW, y), xytext=(v, y), zorder=2.6,
                            arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 0.9, "shrinkA": 2.5,
                                        "shrinkB": 0, "mutation_scale": 6})
            xs += [v - sd, v * ARROW if bound else v + sd]
            if i == 0:
                ends[net] = (v * ARROW if bound else v + sd, y)
    ax.set_xscale("log")
    lo = min(xs) / 1.3
    ax.set_ylim(len(PAIRS_C) - 0.5, -0.5 - PAIR_HEADER)
    ax.yaxis.set_major_locator(ticker.FixedLocator([i - 0.16 for i in range(len(PAIRS_C))]))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter([_pair_title(k) for k in PAIRS_C]))
    ax.tick_params(axis="y", which="both", length=0, labelsize=S.TICK_PT5)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    for i, k in enumerate(PAIRS_C):
        ax.text(-0.015, i + 0.24, merge_note(k), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=S.TICK_PT5, color=GREY_NOTE, gid=DIRECT)
    for y in np.arange(0.5, len(PAIRS_C) - 0.5):
        ax.axhline(y, color=S.GREY_LIGHT, linewidth=S.LW_THIN, zorder=0.5)
    ax.xaxis.grid(True, which="major", linestyle="-", linewidth=0.35, color="#b0b0b0", alpha=0.3)
    ax.set_axisbelow(True)
    S.labels(ax, xlabel="Rejection at 50% signal efficiency")
    # the top row's labels (review of 61fd086: a staggered key read as pairs): those of the markers at the right end
    # of the row in one column right of them, spread to a line's height upward into the header above the row, each
    # joined to its marker by a thin line; any other beside its own marker. The axis's upper end widened until the
    # column fits.
    far = max(x for x, _ in ends.values())
    column = [net for net in PAIR_NETS if net in ends and ends[net][0] > far / 1.6]
    hi = max(xs) * 1.3
    for _ in range(6):
        ax.set_xlim(lo, hi)
        S.log_axis(ax, "x", force=True, fine=True)
        for a in [t for t in ax.texts if t.get_gid() == DIRECT + " top"] + [ln for ln in ax.lines if ln.get_gid() == "leader"]:
            a.remove()
        r = ax.figure.canvas.get_renderer()
        x0 = far * 1.3
        texts = {}
        for net in PAIR_NETS:
            if net not in ends:
                continue
            x, y = ends[net]
            text = PAIR_TOP_LABEL.get(net) or S.LEGEND[net].split()[0]
            texts[net] = ax.text(x0 if net in column else x * 1.12, y, text, ha="left", va="center",
                                 fontsize=S.TICK_PT5, color=_pair_colour(net), gid=DIRECT + " top")
        per_row = 1.0 / (ax.get_window_extent(r).height / (len(PAIRS_C) - 0.5 + PAIR_HEADER))
        hs = [texts[n].get_window_extent(r).height * per_row * 1.05 for n in column]
        new = _spread([ends[n][1] for n in column], hs, -0.5 - PAIR_HEADER + 0.05, 0.45)
        for n, y in zip(column, new):
            texts[n].set_y(y)
            ax.plot([ends[n][0] * 1.06, x0 / 1.05], [ends[n][1], y], color=_pair_colour(n), linewidth=0.5,
                    zorder=2.4, gid="leader")
        right = max(t.get_window_extent(r).x1 for t in texts.values())
        edge = ax.get_window_extent(r).x1 - 2
        if right <= edge:
            break
        hi *= 10 ** ((right - edge) / ax.get_window_extent(r).width * math.log10(hi / lo) * 1.3)
    for t in ax.texts:
        if t.get_gid() == DIRECT + " top":
            t.set_gid(DIRECT)


FIG3_ROWS = (("R42_Q1", "L188"), ("R16_Q1", "L188"))
FIG3_NAMES_W = 4.55          # cm: the pair names and their grey notes left of (c)


def draw_fig3(path: pathlib.Path) -> None:
    """(a, b) the recall panels of the 43- and 17-class models, the merge kinds' legend inside (a); (c) the pairs of
    classes (_pairs_panel), the row names left of it."""
    w, left, wgap = 6.1, 1.35, 1.45
    y_ab = 0.6
    y_c = y_ab + w + 1.05 + 0.6
    xc, wc = FIG3_NAMES_W, S.PRINT_W - FIG3_NAMES_W - 0.15
    hc = PAIR_ROW * (len(PAIRS_C) + PAIR_HEADER)
    fig = S.figure_cm(S.PRINT_W, y_c + hc + 1.05)
    axes, handles = _recall(fig, [(left, y_ab, w), (left + w + wgap, y_ab, w)], FIG3_ROWS)
    for h_ in handles:                       # the longest name on two lines, clear of the points near the diagonal
        h_.set_label(h_.get_label().replace("quark and lepton flavor", "quark and lepton\nflavor"))
    S.legend(axes[1], handles=handles, loc="upper left", handletextpad=0.3, handlelength=1.0)
    ax = S.axes_cm(fig, xc, y_c, wc, hc)
    _pairs_panel(ax)
    S.title(ax, "(c) Pairs of classes")
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. A.2: the pair curves
A_PAIRS = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
A_PAIRS_ASPECT = 0.55        # three rows, their ratio panels and a caption of 60 words on one page
A_PAIRS_RATIO = 0.3 / 0.7    # ledger 36: a ratio panel about 30% of its panel, upper and lower parts together


def _start_at_188(fig) -> None:
    """Each pair panel's x range starts where its 188-class curve does (ledger 34.3), every curve cut there."""
    ref = S.SERIES["L188"].lower()
    for ax in fig.axes:
        if not re.match(r"\([a-z]\) ", ax.get_title()):
            continue
        xs = [float(np.nanmin(ln.get_xdata())) for ln in ax.lines
              if ln.get_color().lower() == ref and ln.get_transform() == ax.transData and len(ln.get_xdata())]
        if not xs:
            continue
        start = min(xs)                          # where fewer than 20 background jets pass the 188-class model
        lo = math.floor(start * 20 + 1e-9) / 20      # the first tick at or below it
        pad = 0.02 * (1 - lo)
        group = [o for o in fig.axes if o is ax or ax.get_shared_x_axes().joined(ax, o)]
        for o in group:
            for ln in o.lines:
                if ln.get_transform() == o.transData and len(ln.get_xdata()) > 1:
                    x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
                    keep = x >= start - 1e-9             # every curve from the same efficiency
                    ln.set_data(x[keep], y[keep])
        ax.set_xlim(lo - pad, 1 + pad)
        step = 0.1 if 1 - lo > 0.35 else 0.05
        ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(step / 2))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda t, _, d=1 if step == 0.1 else 2: f"{t:.{d}f}" if t <= 1 + 1e-9 else ""))


def draw_figA_pairs(path: pathlib.Path) -> None:
    """The class-pair form (gallery_roc._roc_grid: rejection against signal efficiency, the ratio to 188 classes under
    each panel with every curve's band) for the six pairs, two a row, the legend above."""
    docs = R._family("pairs")
    grid = [[(docs, k, PAIR_NETS, R.PAIR_TITLE[k]) for k in A_PAIRS[i:i + 2]] for i in range(0, len(A_PAIRS), 2)]
    with before_save(_start_at_188):
        R._roc_grid(path, grid, w=R.PAIR_W[2], aspect=A_PAIRS_ASPECT, ratio_scale="log", own_y=True,
                    wgap=R.PAIR_WGAP, left=R.PAIR_LEFT - 0.35, bands=PAIR_NETS, ratio=A_PAIRS_RATIO)


# ------------------------------------------------------------------ Fig. 4: the resonance benchmark
def draw_fig5(path: pathlib.Path) -> None:
    """Signal efficiency against background efficiency (both logarithmic) of X->bb and X->bs, from the curves of
    gallery_physics._xbx_series: the classifier on the frozen features of the four nested label sets, every curve its
    band (ledger 36: no from-scratch or output-score curve). Under each panel the ratio to the 188-class model on a
    linear scale; a dotted line at 1% background efficiency; the legend inside (a)."""
    XR = C.P._xr()
    panels = [PH._xbx_series(XR, sig, XBX_NETS, PH.CLASSIFIER, False, False) for sig, _ in XR.SIGNALS]
    fig, grid, rgrid = S.grid_cm(1, 2, w=6.1, aspect=0.85, ratio=LOWER_OF_UPPER, top=0.6, left=1.25, wgap=1.45,
                                 bottom=1.15)
    axes, raxes, low, xs, rlo = list(grid[0]), list(rgrid[0]), [], [], []
    for ax, rx, series in zip(axes, raxes, panels):
        rx.set_label(RATIO_LABEL)
        curves = {}
        for key, label, style, rs in series:
            x, y, _ = C.P.xbx_curves(M, rs)
            eff = y * np.sqrt(x)
            curves[key] = (x, eff.mean(axis=0), eff.std(axis=0, ddof=1) if len(eff) > 1 else np.zeros(eff.shape[1]))
        rx_, rm, _ = curves["L188"]
        for key, label, style, _ in reversed(series):
            x, mean, sd = curves[key]
            ax.fill_between(x, mean - sd, mean + sd, color=style["color"], alpha=L.BAND, linewidth=0, zorder=1.0)
            ax.plot(x, mean, **{**style, "linewidth": S.LW_CURVE}, label=label)
            low.append(float(np.min(mean - sd)))
            xs += [float(np.min(x)), float(np.max(x))]
            common, i, j = np.intersect1d(np.round(x, 12), np.round(rx_, 12), return_indices=True)
            r, rs_ = mean[i] / rm[j], sd[i] / rm[j]
            rx.fill_between(common, r - rs_, r + rs_, color=style["color"], alpha=L.BAND, linewidth=0, zorder=1.0)
            rx.plot(common, r, **{**style, "linewidth": S.LW_CURVE})
            rlo += list(r - rs_) + list(r + rs_)
        for a in (ax, rx):
            a.axvline(1e-2, **S.REFERENCE, zorder=1.5)
        rx.axhline(1.0, color="#000000", linewidth=S.LW_THIN, zorder=1.4)
    for ax, rx, what in zip(axes, raxes, (r"$X\rightarrow b\bar{b}$", r"$X\rightarrow bs$")):
        S.fine_grid(ax)
        S.fine_grid(rx)
        ax.set_xlim(min(xs) / 1.3, max(xs) * 1.3)
        ax.set_yscale("log")
        ax.set_ylim(min(v for v in low if v > 0) / 1.2, 1.25)
        S.log_axis(ax, "x")
        S.log_axis(ax, "y", fine=True)
        S.clear_edge_labels(ax, low=True)            # its lowest label clear of the ratio panel under it
        S.title(ax, what)
        S.labels(ax, ylabel=S.X_EPS)
        S.labels(rx, xlabel=X_EPS_B, ylabel="Ratio")
        rx.tick_params(labelbottom=True)
    v = np.array([x for x in rlo if np.isfinite(x)] + [1.0])
    d = 0.08 * (v.max() - v.min())
    for rx in raxes:
        rx.set_ylim(v.min() - d, v.max() + d)
        rx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        S.clear_edge_labels(rx, high=True)
    S.letter_panels(axes)
    hs, ls = axes[0].get_legend_handles_labels()
    order = [ls.index(S.LEGEND[n]) for n in XBX_NETS]
    S.legend(axes[0], handles=[hs[i] for i in order], labels=[ls[i] for i in order], loc="lower right",
             handlelength=1.4, borderaxespad=0.9)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: against training size
SIZE_LOWER_Y = "Difference to\n188 classes (points)"      # ledger 36
SIZE_END = {"L188": "188", "L162": "162", "R42_Q1": "43", "R16_Q1": "17", "SCRATCH": "from\nscratch"}
SIZE_END_ROOM = 3.0          # the x axis runs to this many times its padded largest training set: the lines' labels


def _relative(series: dict, ref: dict, met: str) -> tuple:
    """(n, value, its uncertainty) of a series relative to 188 classes at the sizes both hold: the difference in
    percentage points for accuracy, the ratio for rejection; the two run spreads combined."""
    ns = sorted(set(series) & set(ref))
    a = np.array([_msd(series[n]) for n in ns])
    b = np.array([_msd(ref[n]) for n in ns])
    if met == "accuracy":
        return ns, a[:, 0] - b[:, 0], np.hypot(a[:, 1], b[:, 1])
    r = a[:, 0] / b[:, 0]
    return ns, r, r * np.hypot(a[:, 1] / a[:, 0], b[:, 1] / b[:, 0])


def _dashed_scratch(maker):
    """ledger 36: trained from scratch dark grey and dashed."""
    def make(key, ds, met):
        series, line, mark, label = maker(key, ds, met)
        return series, {**line, "color": S.GREY_DARK, "linestyle": "--"}, {**mark, "markeredgecolor": S.GREY_DARK,
                                                                           "markerfacecolor": S.GREY_DARK}, label
    return make


def _end_labels(ax, ends: list) -> None:
    """[(net, last n, its mean, colour)]: each line's name right of its last point, moved apart to a line's height."""
    r = ax.figure.canvas.get_renderer()
    y0, y1 = ax.get_ylim()
    per_px = (y1 - y0) / ax.get_window_extent(r).height
    texts = []
    for net, n, m, colour in ends:
        t = ax.text(n * 1.2, m, SIZE_END[net], ha="left", va="center", fontsize=S.TICK_PT5, color=colour, gid=DIRECT,
                    linespacing=1.0)
        texts.append(t)
    heights = [t.get_window_extent(r).height * per_px * 1.05 for t in texts]
    new = _spread([t.get_position()[1] for t in texts], heights, y0, y1 - 0.02 * (y1 - y0))
    for t, y, (net, n, m, colour) in zip(texts, new, ends):
        t.set_y(y)
        if abs(y - m) > 0.3 * heights[0]:       # review of 61fd086: the moved labels joined to their lines' ends
            ax.plot([n * 1.05, n * 1.17], [m, y], color=colour, linewidth=0.5, zorder=2.0, gid="leader")


def _size_figure(path: pathlib.Path, makers: list, nets: tuple, panels: tuple) -> None:
    """gallery_labelset._draw_size's panels (the mean over runs against the number of training jets, a band its
    standard deviation) for the series of makers in panels, two a row, each line named at its right end; under each
    panel the label sets relative to 188 classes (_relative), trained from scratch left out of it."""
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, nr = LOWER_OF_UPPER * h, -(-len(panels) // 2)
    top, hgap = 0.6, G.SIZE_HGAP + G.SIZE_XLABEL
    fig = S.figure_cm(S.PRINT_W, top + nr * (h + 0.1 + lh) + (nr - 1) * hgap + 1.0)
    axes = []
    for k, (key, ds, met, title) in enumerate(panels):
        i, j = divmod(k, 2)
        x, y = G.SIZE_LEFT + j * (w + G.SIZE_WGAP), top + i * (h + 0.1 + lh + hgap)
        ax = S.axes_cm(fig, x, y, w, h)
        rx = S.axes_cm(fig, x, y + h + 0.1, w, lh, sharex=ax)
        rx.set_label(RATIO_LABEL)
        ax.tick_params(labelbottom=False)
        axes.append(ax)
        panel = [m(key, ds, met) for m in makers]
        ns = [n for series, *_ in panel for n in series]
        ax.set_xscale("log")
        ax.set_xlim(min(ns) / G.SIZE_PAD, max(ns) * G.SIZE_PAD * SIZE_END_ROOM)
        rx.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
        rx.xaxis.set_minor_formatter(ticker.NullFormatter())
        S.title(ax, title)
        S.labels(ax, ylabel=SIZE_Y[met])
        S.labels(rx, G.X_JETS, SIZE_LOWER_Y if met == "accuracy" else "Ratio")
        for a in (ax, rx):
            S.fine_grid(a)
        ref = panel[nets.index("L188")][0]
        ends = []
        for n_, ((series, line, mark, label), net) in reversed(list(enumerate(zip(panel, nets)))):
            G._curve(ax, series, line, mark, label, True, L.SIZE, n_, len(panel))
            last = max(series)
            ends.append((net, last, _msd(series[last])[0], line["color"]))
            if net not in ("SCRATCH", "L188"):
                rel_n, rel, rel_sd = _relative(series, ref, met)
                L.scan(rx, rel_n, rel, rel_sd, rel_sd, color=line["color"], linestyle=line.get("linestyle", "-"),
                       probe=mark.get("markerfacecolor") == "white", label="_nolegend_", style="C")
        base = 0.0 if met == "accuracy" else 1.0
        rx.axhline(base, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        if met == "r30":
            G._log_y(ax)
        else:
            S.data_ylim(ax)
            y0, y1 = ax.get_ylim()
            ax.set_ylim(y0, y1 + 0.1 * (y1 - y0))         # the labels of the lines' ends inside the frame
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        S.data_ylim(rx, pad=0.12)
        lo_, hi_ = rx.get_ylim()
        span = hi_ - lo_
        rx.set_ylim(min(lo_, base - 0.1 * span), max(hi_, base + 0.1 * span))      # the 188-class line inside
        rx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        S.clear_edge_labels(rx, high=True)
        _end_labels(ax, list(reversed(ends)))
    S.letter_panels(axes)
    S.save(fig, path)


def draw_fig4(path: pathlib.Path) -> None:
    """Fine-tuned JetClass-II and JetClass (every point the fixed-schedule cell at its row's recorded rate,
    gallery_labelset._settled), beside training from scratch, dark grey and dashed."""
    makers = [_pct_series(_dashed_scratch(G._tuned(r)) if r == "SCRATCH" else G._tuned(r)) for r in SIZE_NETS]
    _size_figure(path, makers, SIZE_NETS, SIZE_PANELS[:2])


# ------------------------------------------------------------------ Fig. A5
LAST = 10                  # the checkpoint is the best of the last ten epochs (Methods)
CKPT = C.P.DATA / "ckpt_identity" / "identity.json"


def chosen_epochs() -> dict:
    """{run: the 0-based epoch of its checkpoint}, from the build's record of the checkpoint each run is evaluated at,
    each the epoch of the highest validation accuracy among the last LAST (the build stops otherwise)."""
    runs = json.loads(CKPT.read_text())["runs"]
    docs = M._load(C.P.DATA / "compute")
    out = {}
    for m, r in runs.items():
        e = int(re.search(r"epoch-(\d+)", r["best70"]).group(1))
        if m in docs:
            va = [x["val_acc"] for x in docs[m]["epochs"]]
            if e != max(range(len(va) - LAST, len(va)), key=lambda k: va[k]):
                raise SystemExit(f"FATAL: {m}: checkpoint epoch {e} is not the best of the last {LAST}")
        out[m] = e
    return out


def draw_figA5(path: pathlib.Path) -> None:
    """The old VAL (gallery_labelset._draw_val's form and data, compute/) for Table 2's pretrained rows: each model's
    validation accuracy (%) on its own label set against the pretraining epoch, the mean over runs and a band of their
    standard deviation; the panel at a one-panel figure's size, the legend beside it."""
    docs, runs = M._load(C.P.DATA / "compute"), M._pooled(C.RUNS)
    top, w = 0.5, S.SINGLE_W - 1.5 - 0.25
    x0 = (S.PRINT_W - (1.5 + w + 0.4 + VAL_LEGEND_W)) / 2 + 1.5
    fig = S.figure_cm(S.PRINT_W, top + 0.85 * w + 1.0)
    ax = S.axes_cm(fig, x0, top, w, 0.85 * w)
    S.fine_grid(ax)
    for row in SUMMARY_ROWS:
        have = PERCENT * np.array([[e["val_acc"] for e in docs[m]["epochs"]] for m in runs[row]
                                   if m in docs and "val_acc" in docs[m]["epochs"][0]])
        if not len(have):
            raise C.Absent(f"no validation accuracy per epoch for {row} (compute/)")
        x, mean = np.arange(1, have.shape[1] + 1), have.mean(axis=0)
        if len(have) > 1:
            sd = have.std(axis=0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=S.SERIES[row], alpha=L.BAND, linewidth=0, zorder=1.0)
        ax.plot(x, mean, **S.look(row), linewidth=S.LW_CURVE, label=S.LEGEND[row])
    # the checkpoint each run is evaluated at: the build's choice (ckpt_identity, "best70": the best validation
    # accuracy of the last ten epochs), checked against these curves; epochs counted from one
    chosen = chosen_epochs()
    n_ep = len(next(iter(docs.values()))["epochs"])
    ax.axvspan(n_ep - LAST + 0.5, n_ep + 0.5, color=S.GREY_LIGHT, alpha=0.5, linewidth=0, zorder=0.6)
    for row in SUMMARY_ROWS:
        for m in runs[row]:
            e = chosen[m]
            ax.plot([e + 1], [PERCENT * docs[m]["epochs"][e]["val_acc"]], linestyle="none", marker="|", markersize=6,
                    markeredgewidth=1.0, color=S.SERIES[row], zorder=2.8)
    ax.set_xlim(0, n_ep + 1)
    S.labels(ax, "Pretraining epoch", "Validation accuracy (%)")
    handles = ax.get_legend_handles_labels()[0][:len(SUMMARY_ROWS)] + [
        Patch(facecolor=S.GREY_LIGHT, alpha=0.5, linewidth=0, label=f"last {LAST} epochs"),
        Line2D([], [], linestyle="none", marker="|", markersize=6, markeredgewidth=1.0, color="#000000",
               label="epoch used, each run")]
    S.slot_legend(fig, handles, x0 + w + 0.4, top, VAL_LEGEND_W, 0.85 * w)
    S.save(fig, path)


# the tallest figure the paper's page holds at the text width with a caption of up to 80 words: A4 less 2.5 cm top and
# bottom margins (24.7 cm), less five 12 pt caption lines and the caption skips (about 3.1 cm); figcheck sets a taller
# figure at this height (as it does at the results book's 18.5 cm), so its text would print smaller
PAPER_MAX_H_CM = 21.6
MAIN = ("fig1_design", "fig2_accuracy", "fig3_classes", "fig5_resonance", "fig4_training_size")
# (file stem, its drawing, printed width in cm, figcheck's least panel width in cm), in the paper's order
FIGURES = (("fig1_design", draw_fig1, 15.0, 6.1), ("fig2_accuracy", draw_fig2, 15.0, 6.1),
           ("fig3_classes", draw_fig3, 15.0, 6.1), ("fig5_resonance", draw_fig5, 15.0, 6.1),
           ("fig4_training_size", draw_fig4, 15.0, 6.1), ("fig_separation", draw_fig_separation, 15.0, 6.1),
           ("figA_pairs", draw_figA_pairs, 15.0, 6.1), ("figA5", draw_figA5, 15.0, 6.1))
# the figure names for the text: \vfig{<stem>} with these labels (the writer's \label), in the paper's order
FIGURE_NAMES = {"fig1_design": "fig:design", "fig2_accuracy": "fig:accuracy", "fig3_classes": "fig:classes",
                "fig5_resonance": "fig:resonance", "fig4_training_size": "fig:size", "fig_separation": "fig:separation",
                "figA_pairs": "fig:pairs", "figA5": "fig:validation"}
# figcheck's panel shapes where they differ from its default: Fig. 3(c) a wide row panel, Fig. A.2's short panels
ASPECT_OF = {"fig3_classes": (0.3, 1.3), "figA_pairs": (0.5, 1.3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=pathlib.Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="figcheck's findings and print-size rasters beside each figure")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    if a.check:
        import figcheck
        import style_v3
        import style_v4
        figcheck.BOOK_MAX_H_CM = PAPER_MAX_H_CM      # the paper's page, not the results book's
        figcheck.ASPECT_OF.update(ASPECT_OF)
        spec = {stem: (cm, least) for stem, _, cm, least in FIGURES}
        original = style_v3.save

        def save(fig, path):
            stem = pathlib.Path(path).stem
            rep = figcheck.check(fig, stem, *spec[stem])
            out = original(fig, path)
            figcheck.rasters(pathlib.Path(path).with_suffix(".pdf"), rep["print_cm"])
            (a.outdir / f"{stem}_check.json").write_text(json.dumps(rep, indent=1))
            print(f"{stem}: {rep['n_findings']} measured findings {({k: v for k, v in rep['findings'].items() if v})}")
            return out

        for mod in (style_v3, style_v4, S):
            mod.save = save
    with names():
        for stem, draw, _, _ in FIGURES:
            v2_style()
            draw(a.outdir / stem)
            print(f"{stem}: drawn")
    print("V2 FIGURES COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

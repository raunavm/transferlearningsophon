#!/usr/bin/env python3
"""The paper's main and appendix figures (PI 2026-11-30, ledger 36, part C: the figures of commit 8f73f2d1 restored with
the listed fixes; PI 2026-12-01, ledger 37: one rule for every error bar), drawn with the rewrite's names (RW-5):

    python3 experiments/FIGS/figstyle/v2_main.py [--outdir paper/journal/v2/figures] [--check]

  fig1_design         Fig. 1: the PI's figure (fig1_design.build(nested=False)), rows named 188 and 17 classes
  fig2_accuracy       Fig. 2: accuracy against the label set, linear probe and fine-tuned, trained from scratch dashed
  fig3_classes        Fig. 3: per-class recall of the 43- and 17-class models against the 188-class one; Rej90 of the
                      pairs of classes, one row a pair
  fig5_resonance      Fig. 4: X->bb and X->bs, signal efficiency against background efficiency, the ratio to 188 classes
  fig4_training_size  Fig. 5: fine-tuned JetClass-II and JetClass accuracy against the number of training jets, with
                      the difference to 188 classes
  fig_separation      Fig. A1: frozen 188-class linear-probe accuracy against the separation S of each label set
  figA_pairs          Fig. C1: the pair curves of the six pairs of classes
  figA5               Fig. C2: validation accuracy of the pretraining runs against epoch

Ledger 37, part 1: every bar and band is the mean +- one standard deviation over runs (ddof 1), from mean_sd and from
nothing else; it is drawn only by _bar, _band and _hband, which take the runs. No min-max, single runs, per-run ticks,
arrows, bounds, bootstrap or combined spreads; the random grouping is one entry whose runs are its five groupings; a
quantity with one run is not drawn (mean_sd refuses it). tests/test_v2_main_figures.py checks this in the source.
Rules of the five main figures (ledger 36): 15 cm wide, text at least 8 pt; colour the label set only; open or dashed
the linear probe, filled or solid fine-tuned, dark grey dashed trained from scratch; a lower panel 40% of its panel's
height (the upper and lower parts together).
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
# RW-5: one name each
NAMES = {"RAND": "17 classes, random grouping", "L162_MASS": "162 classes + mass regression",
         "R16_Q1_MASS": "17 classes + mass regression", "SCRATCH": "trained from scratch", "SOPHON": "Sophon (released)",
         "INIT_BN": "untrained network"}
OUTPUT_SCORES = "(output scores)"        # Sophon's X->bb discriminant, summed from the network's output scores
REJ30 = r"$\mathrm{Rej}_{30\%}$"         # ParT's notation
PERCENT = 100.0                          # PI 2026-11-25 (ledger 32.3): accuracy in percent on every accuracy axis
SUMMARY_ROWS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "L162_MASS", "R16_Q1_MASS")     # Table 2's pretrained rows
NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")       # the nested sets and the random grouping (its five groupings)
SIZE_NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "SCRATCH")
SIZE_PANELS = tuple((key, ds, met, {"qg": "Quark/gluon"}.get(key, title)) for key, ds, met, title in G.SIZE5
                    if key != "qg_herwig")
XBX_NETS = ("L188", "L162", "R42_Q1", "R16_Q1")
X_EPS_B = r"Background efficiency ($\varepsilon_B$)"
LOWER = 0.4            # ledger 36: a lower panel 40% of its panel's height, upper and lower parts together
LOWER_OF_UPPER = LOWER / (1 - LOWER)      # the same as a share of the upper part's height
RATIO_LABEL = "<ratio>"                   # figcheck: a lower panel, part of the panel above it
DIRECT = "direct label"                   # figcheck: a label of a line or marker, inside its panel
GREY_NOTE = "#6B6B6B"                     # the grey notes under the pair names of Fig. 3(c)
DOT, BAR = 4.0, 1.0                       # pt: a mean's point and its standard-deviation bar in the point plots
MEAN_DOT = 5.0                            # pt: Fig. A1's points
RAND_MARKER = "P"     # coordinator, ledger 37: a filled plus, no direction (a triangle with a bar reads as a bound)
APPENDIX_PT = 9.0                         # ledger 37, part 3: Figs. A1 and C2, every text above 8 pt at print size


@contextlib.contextmanager
def names():
    """The rewrite's names in every legend the gallery's parts draw, and the random grouping's marker, for the length
    of a drawing."""
    legend, tag, rand = dict(S.LEGEND), PH.DIRECT_TAG, S.MARKERS["RAND"]
    S.LEGEND.update(NAMES)
    PH.DIRECT_TAG = OUTPUT_SCORES
    S.MARKERS["RAND"] = RAND_MARKER
    try:
        yield
    finally:
        S.LEGEND.clear()
        S.LEGEND.update(legend)
        PH.DIRECT_TAG = tag
        S.MARKERS["RAND"] = rand


def v2_style() -> None:
    S.use_style5(simplify=True)


def _pct(value):
    """A value function of gallery_labelset (_hv_values' value(m)) in percent."""
    return lambda m: None if (x := value(m)) is None else PERCENT * x


def _pct_series(maker):
    """A training-size series maker (gallery_labelset._tuned) with its accuracy panels in percent."""
    def make(key, ds, met):
        series, line, mark, label = maker(key, ds, met)
        if met == "accuracy":
            series = {n: [PERCENT * v for v in vals] for n, vals in series.items()}
        return series, line, mark, label
    return make


# ------------------------------------------------------------------ ledger 37, 1.1: the one source of every bar
def mean_sd(runs) -> tuple:
    """The mean and the standard deviation (ddof 1) of a quantity over its runs, the only uncertainty a figure draws.
    One run is refused: ledger 37 draws no single-run point or curve."""
    v = np.asarray(runs, float).ravel()
    if v.size < 2:
        raise ValueError(f"mean_sd: {v.size} run(s); a quantity with one run is not drawn (ledger 37)")
    return float(v.mean()), float(v.std(ddof=1))


def _bar(ax, x, y, colour, *, filled=True, marker="o", size=DOT, caps=0.0, elw=BAR, bar_alpha=1.0, z=2.7,
         bar_z=None) -> tuple:
    """A point at the mean of its runs with a bar of their standard deviation: x and y each a number (exact, no bar) or
    the runs. bar_z: the bars' zorder (under the marker unless given). Returns (x, y) as drawn."""
    xm, xs = (x, None) if np.ndim(x) == 0 else mean_sd(x)
    ym, ys = (y, None) if np.ndim(y) == 0 else mean_sd(y)
    if xs is not None or ys is not None:
        ax.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="none", ecolor=colour, elinewidth=elw, capsize=caps,
                    capthick=elw, alpha=bar_alpha, zorder=z - 0.2 if bar_z is None else bar_z)
    size = size * (S.STAR_SCALE if marker == "*" else 1.0)
    ax.plot([xm], [ym], linestyle="none", marker=marker, markersize=size, markeredgecolor=colour,
            markeredgewidth=0.9, zorder=z, markerfacecolor=colour if filled else "white")
    return xm, ym


def _band(ax, x, runs_at, colour, *, ref_at=None, shift_at=None, line=None, z=1.0) -> tuple:
    """A curve at x: at each point the mean of its runs (runs_at[k], the runs at x[k]) and a band of their standard
    deviation; shift_at: less the mean of those runs (Fig. 5's differences); ref_at: mean and band over the mean of
    those runs (the ratio panels). line: the mean's look (none: the band only). Returns the mean and the SD drawn."""
    st = np.array([mean_sd(r) for r in runs_at])
    m, s = st[:, 0], st[:, 1]
    if shift_at is not None:
        m = m - np.array([mean_sd(r)[0] for r in shift_at])
    if ref_at is not None:
        ref = np.array([mean_sd(r)[0] for r in ref_at])
        m, s = m / ref, s / ref
    ax.fill_between(x, m - s, m + s, color=colour, alpha=L.BAND, linewidth=0, zorder=z)
    if line is not None:
        ax.plot(x, m, **line)
    return m, s


def _hband(ax, runs, colour) -> tuple:
    """A horizontal line at the mean of the runs with a band of their standard deviation (trained from scratch)."""
    m, s = mean_sd(runs)
    ax.axhspan(m - s, m + s, color=colour, alpha=L.BAND, linewidth=0, zorder=0.9)
    ax.axhline(m, color=colour, linestyle="--", linewidth=S.LW_CURVE, zorder=1.0)
    return m, s


def _curve_mean(runs_at) -> np.ndarray:
    """The mean curve of runs_at (as _band) where no band is drawn."""
    return np.array([mean_sd(r)[0] for r in runs_at])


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
ACC_X = (0.0, 1.0, 2.0, 3.0, 5.0)        # ledger 36: the random grouping apart from the nested sets by a gap
ACC_TICKS = ("188", "162", "43", "17", "17 random")     # ledger 37, part 3: on one line
ACC_XLIM = (-0.5, 5.85)                  # "17 random" inside the panel
ACC_PANELS = (("jc2", 1_000_000, "jc2_188", "JetClass-II"), ("jc1", 1_000_000, "jc1", "JetClass"))
ACC_STACKED = ("jc1",)      # the linear probe and the fine-tuned models far apart: two stacked parts, the axis broken
ACC_MODES = {"ft": ("fine-tuned", "#000000", True), "probe": ("linear probe", "#888888", False)}
ACC_W, ACC_LEFT, ACC_WGAP, ACC_GAP = 6.1, 1.35, 1.45, 0.25     # cm; ACC_GAP between the parts of a broken axis
ACC_DOT, ACC_CAPS = 5.0, 2.0           # pt (ledger 37, 1.2): markers, the bars' caps (drawn above the markers)
ACC_DODGE = 0.14             # review of 61fd086: one axis, the fine-tuned left of the linear probe, both visible
ACC_LEGEND_ROOM = 0.34       # the share of (a)'s height under its lowest point


def accuracy_values(key: str, n: int, ds: str) -> dict:
    """{"probe": {row: runs}, "ft": {row: runs}, "scratch": runs}, in percent: Table 2's linear probes and Table 3's
    fine-tuned cells (at n jets) and the network trained from scratch, through the tables' value functions."""
    cell = (key, n, ds, "accuracy")
    out = {mode: {r: G._hv_values(r, _pct(fn(*cell)), cell) for r in NETS}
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
    for x, r in zip(ACC_X, NETS):
        _bar(ax, x + dx, vals[r], S.SERIES[r], filled=filled, size=ACC_DOT, caps=ACC_CAPS, bar_z=2.9)
        m, sd = mean_sd(vals[r])
        ends += [m - sd, m + sd]
    return ends


def _ylim(ax, vals: list, pad: float = 0.12) -> None:
    lo, hi = min(vals), max(vals)
    d = (hi - lo or 1.0) * pad
    ax.set_ylim(lo - d, hi + d)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))


def _acc_x(ax, labels: bool) -> None:
    ax.set_xlim(*ACC_XLIM)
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
    the panel of JetClass-II; the x label centred under each panel (ledger 37, part 3)."""
    h = 0.72 * ACC_W
    top = 0.6
    fig = S.figure_cm(S.PRINT_W, top + h + 1.3)
    mains = []
    for k, (key, n, ds, title) in enumerate(ACC_PANELS):
        vals = accuracy_values(key, n, ds)
        x = ACC_LEFT + k * (ACC_W + ACC_WGAP)
        if key in ACC_STACKED:
            hp = (h - ACC_GAP) / 2
            upper = S.axes_cm(fig, x, top, ACC_W, hp)
            lower = S.axes_cm(fig, x, top + hp + ACC_GAP, ACC_W, hp, sharex=upper)
            lower.set_label("<break>")                  # figcheck: a part of its panel, beyond the break
            m, s = _hband(upper, vals["scratch"], S.SERIES["SCRATCH"])
            _ylim(upper, _acc_mode(upper, vals["ft"], "ft") + [m - s, m + s])
            _ylim(lower, _acc_mode(lower, vals["probe"], "probe"))
            _break_y(upper, lower)
            upper.tick_params(axis="x", which="both", labelbottom=False)     # shared x: the labels on the lower part only
            parts, main = (upper, lower), upper
            upper.yaxis.set_label_coords(-0.14, -ACC_GAP / 2 / hp)
        else:
            main = S.axes_cm(fig, x, top, ACC_W, h)
            m, s = _hband(main, vals["scratch"], S.SERIES["SCRATCH"])
            ends = (_acc_mode(main, vals["ft"], "ft", -ACC_DODGE) + _acc_mode(main, vals["probe"], "probe", ACC_DODGE)
                    + [m - s, m + s])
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
        parts[-1].set_xlabel("Pretraining label set (classes)", loc="center", fontsize=S.LABEL_PT5)
        mains.append(main)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=ACC_DOT,
                      markerfacecolor="#000000" if ACC_MODES[m][2] else "white", markeredgecolor="#000000",
                      markeredgewidth=0.9) for m in ("ft", "probe")]
    handles.append((Patch(facecolor=S.SERIES["SCRATCH"], alpha=L.BAND, linewidth=0),
                    Line2D([], [], color=S.SERIES["SCRATCH"], linestyle="--", linewidth=S.LW_CURVE)))
    S.legend(mains[0], handles=handles, labels=[ACC_MODES["ft"][0], ACC_MODES["probe"][0], S.LEGEND["SCRATCH"]],
             loc="lower left")
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. A1: accuracy against the separation S
SEP_CSV = C.P.DATA / "stats" / "a1_separation.csv"
SEP_ORDER = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "FLAV_F0", "FLAV_F1", "FLAV_F1R")
SEP_CELL = ("jc2", 1_000_000, "jc2_188", "accuracy")     # the frozen 188-class linear probe on JetClass-II
SEP_RAND = ("RAND2_p1", "RAND2_p2", "RAND2_p3", "RAND2_p4", "RAND2_p5")


def separation_points() -> dict:
    """{label set: (S, the runs' accuracies in percent)}: S of the build's stats/a1_separation.csv (a number for a label
    set; for the random grouping the five groupings' S, its runs), the accuracies through Table 2's value function, each
    label set's mean checked against the file's."""
    rows = {r["label_set"]: r for r in csv.DictReader(SEP_CSV.open())}
    if len(rows) != 12:
        raise SystemExit(f"FATAL: {SEP_CSV.name} has {len(rows)} label sets, not 12")
    out = {}
    for key in SEP_ORDER:
        acc = G._hv_values(key, _pct(G._probe_value(*SEP_CELL)), SEP_CELL)
        if key == "RAND":
            s, ref = [float(rows[k]["S"]) for k in SEP_RAND], np.mean([float(rows[k]["accuracy"]) for k in SEP_RAND])
        else:
            s, ref = float(rows[key]["S"]), float(rows[key]["accuracy"])
        if abs(np.mean(acc) - PERCENT * ref) > 1e-4:             # the file's six decimals, in percent
            raise SystemExit(f"FATAL: {key}: accuracy {np.mean(acc):.6f} is not {SEP_CSV.name}'s {PERCENT * ref:.6f}")
        out[key] = (s, acc)
    return out


def draw_fig_separation(path: pathlib.Path) -> None:
    """Frozen 188-class linear-probe accuracy on JetClass-II against the confusion-weighted separation S of each label
    set, a point in its colour and marker, mean +- SD over runs (the random grouping one point over its five groupings,
    in S and accuracy); the legend inside the panel's empty lower right (ledger 37, 1.6)."""
    w, left, top = 10.5, 2.4, 0.35
    h = 0.7 * w
    fig = S.figure_cm(S.PRINT_W, top + h + 1.25)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fine_grid(ax)
    xs, ys = [], []
    for key, (s, acc) in separation_points().items():
        x, y = _bar(ax, s, acc, S.SERIES[key], marker=S.MARKERS[key], size=MEAN_DOT)
        xs.append(x)
        ys.append(y)
    ax.set_xlim(min(xs) - 0.06, max(xs) + 0.04)
    d = 0.1 * (max(ys) - min(ys))
    ax.set_ylim(min(ys) - d, max(ys) + d)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(r"Confusion-weighted separation $S$", fontsize=APPENDIX_PT)
    ax.set_ylabel("Linear probe, JetClass-II (%)", fontsize=APPENDIX_PT)
    ax.tick_params(labelsize=APPENDIX_PT)
    handles = [Line2D([], [], linestyle="none", marker=S.MARKERS[k], markersize=MEAN_DOT, color=S.SERIES[k],
                      label=S.LEGEND[k]) for k in SEP_ORDER]
    S.legend(ax, handles=handles, loc="lower right", fontsize=APPENDIX_PT, handletextpad=0.4)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 3: classes and pairs of classes
def _recall(fig, slots: list, rows: tuple) -> tuple:
    """gallery_perclass._draw_grid's panel for linear probes only (GO-9), one per (compared, reference) of rows at
    slots [(x, top, w)] cm: each class's recall (%) against its recall under the reference, mean +- SD over each side's
    runs (ledger 37), coloured by what the panel's labels merge the class with, every point solid. One range for every
    panel. Returns the axes and the legend's handles (the merge kinds)."""
    get = PC.SOURCES["jc2"][0]
    if not PC._mean(get, "L188"):
        raise C.Absent(PC.ABSENT)

    def runs(row):
        per = [p for m in PC.POOLED[row] if (p := get(m))]
        return {c: [PERCENT * p[c] for p in per if c in p] for c in set().union(*per)}
    ref = {b: runs(b) for b in {b for _, b in rows}}
    pts = [[(ref[b][c], v, c) for c, v in runs(a).items() if c in ref[b]] for a, b in rows]
    vals = [m + k * s for panel in pts for side in panel for m, s in (mean_sd(side[0]), mean_sd(side[1]))
            for k in (-1, 1)]
    pad = 0.04 * (max(vals) - min(vals))
    lim = (min(vals) - pad, max(vals) + pad)
    looks = [PC._look("jc2", a) for a, _ in rows]
    axes = []
    for k, ((a, b), panel, (look, _), (x0, y0, w)) in enumerate(zip(rows, pts, looks, slots)):
        ax = S.axes_cm(fig, x0, y0, w, w)
        S.fine_grid(ax)
        ax.plot(lim, lim, **S.REFERENCE)
        for xr, yr, c in panel:
            colour, marker, _, z = look(c)
            _bar(ax, xr, yr, colour, marker=marker, size=PC.DOT[2], elw=0.4, bar_alpha=0.6, z=z)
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
PAIRS_REJ90 = C.P.DATA / "pairs_rej90"      # ledger 37, 1.3: <pair>.json, Rej90 of every run from its probe scores
MIN_BKG = 20                 # background jets that must pass at 90% signal efficiency (ledger 37, 1.3)
NESTED = (("L162", "162"), ("R42_Q1", "43"), ("R16_Q1", "17"))
PAIR_DODGE = 0.15            # a row's five lanes, one a label set, in row units
PAIR_ROW = 0.95             # cm: a row of Fig. 3(c)
PAIR_LEGEND_ROWS = (3, 4)    # the rows whose right end is empty: X->gg vs X->qq, QCD bb vs cc


def pair_rej90() -> dict:
    """{pair: {label set: Rej90 of each run}} from the build's pairs_rej90/<pair>.json (each run of a label set by the
    build's run lists; the random grouping: its five groupings); the build stops where a run lets fewer than MIN_BKG
    background jets through at 90% signal efficiency (ledger 37, 1.3), or a run is not one of NETS'."""
    runs = M._pooled(C.RUNS)
    owner = {m: net for net in NETS for m in runs[net]}
    out, few = {}, []
    for k in PAIRS_C:
        doc = json.loads((PAIRS_REJ90 / f"{k}.json").read_text())
        if abs(doc["eps_s"] - 0.9) > 1e-12 or set(doc["models"]) != set(owner):
            raise SystemExit(f"FATAL: pairs_rej90/{k}.json: not Rej90 of the runs of {NETS}")
        for m, r in doc["models"].items():
            if r["n_bkg_pass"] < MIN_BKG:
                few.append(f"{k} {m}: {r['n_bkg_pass']}")
            out.setdefault(k, {}).setdefault(owner[m], []).append(float(r["rej90"]))
    if few:
        raise SystemExit(f"FATAL: fewer than {MIN_BKG} background jets pass at 90% signal efficiency: {few}")
    return out


def pair_bkg_pass() -> dict:
    """{pair: {run: background jets passing at 90% signal efficiency}} (ledger 37, part 4.3's table)."""
    return {k: {m: r["n_bkg_pass"] for m, r in json.loads((PAIRS_REJ90 / f"{k}.json").read_text())["models"].items()}
            for k in PAIRS_C}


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


def _pairs_panel(ax) -> None:
    """Fig. 3(c): one row a pair, Rej90 on a log axis with ticks at the decades; one filled marker a label set in its
    colour and shape, in its lane of the row, mean +- SD over runs; under each pair's name in grey where the nested sets
    merge it; one legend inside the panel (ledger 37, 1.3 and part 3)."""
    vals = pair_rej90()
    xs = []
    for i, k in enumerate(PAIRS_C):
        for j, net in enumerate(NETS):
            m, s = mean_sd(vals[k][net])
            _bar(ax, vals[k][net], i + (j - (len(NETS) - 1) / 2) * PAIR_DODGE, S.SERIES[net], marker=S.MARKERS[net])
            xs += [m - s, m + s]
    ax.set_xscale("log")
    lo, hi = min(xs) / 1.5, max(xs) * 1.5
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0,), numticks=12))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylim(len(PAIRS_C) - 0.5, -0.5)
    ax.yaxis.set_major_locator(ticker.FixedLocator([i - 0.16 for i in range(len(PAIRS_C))]))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter([_pair_title(k) for k in PAIRS_C]))
    ax.tick_params(axis="y", which="both", length=0, labelsize=S.TICK_PT5)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    for i, k in enumerate(PAIRS_C):
        ax.text(-0.015, i + 0.24, merge_note(k), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=S.TICK_PT5, color=GREY_NOTE, gid=DIRECT)
    seps = [ax.axhline(y, color=S.GREY_LIGHT, linewidth=S.LW_THIN, zorder=0.5)
            for y in np.arange(0.5, len(PAIRS_C) - 0.5)]
    ax.xaxis.grid(True, which="major", linestyle="-", linewidth=0.35, color="#b0b0b0", alpha=0.3)
    ax.set_axisbelow(True)
    S.labels(ax, xlabel="Rejection at 90% signal efficiency")
    handles = [Line2D([], [], linestyle="none", marker=S.MARKERS[n], markersize=DOT, color=S.SERIES[n],
                      label=S.LEGEND[n]) for n in NETS]
    # the legend at the right end of the rows of PAIR_LEGEND_ROWS, empty there; the row lines stop short of it
    y0, y1 = ax.get_ylim()
    mid = (sum(PAIR_LEGEND_ROWS) / len(PAIR_LEGEND_ROWS) - y1) / (y0 - y1)
    leg = ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 1.0 - mid), fontsize=S.LEGEND_PT5,
                    frameon=False, handletextpad=0.3, handlelength=1.0, borderaxespad=0.2, borderpad=0.1,
                    labelspacing=0.12)              # tight: the two rows hold its five entries, clear of their lines
    r = ax.figure.canvas.get_renderer()
    box = leg.get_window_extent(r).transformed(ax.transAxes.inverted())
    for ln in seps:
        y = 1.0 - (ln.get_ydata()[0] - y1) / (y0 - y1)
        if box.y0 < y < box.y1:                     # a line through the legend, not one at its edge
            ln.set_xdata([0.0, box.x0 - 0.01])


FIG3_ROWS = (("R42_Q1", "L188"), ("R16_Q1", "L188"))
FIG3_NAMES_W = 4.55          # cm: the pair names and their grey notes left of (c)


def draw_fig3(path: pathlib.Path) -> None:
    """(a, b) the recall panels of the 43- and 17-class models, the merge kinds' legend inside (b); (c) the pairs of
    classes (_pairs_panel), the row names left of it."""
    w, left, wgap = 6.1, 1.35, 1.45
    y_ab = 0.6
    y_c = y_ab + w + 1.05 + 0.6
    xc, wc = FIG3_NAMES_W, S.PRINT_W - FIG3_NAMES_W - 0.15
    hc = PAIR_ROW * len(PAIRS_C)
    fig = S.figure_cm(S.PRINT_W, y_c + hc + 1.05)
    axes, handles = _recall(fig, [(left, y_ab, w), (left + w + wgap, y_ab, w)], FIG3_ROWS)
    for h_ in handles:                       # the longest name on two lines, clear of the points near the diagonal
        h_.set_label(h_.get_label().replace("quark and lepton flavor", "quark and lepton\nflavor"))
    S.legend(axes[1], handles=handles, loc="upper left", handletextpad=0.3, handlelength=1.0)
    ax = S.axes_cm(fig, xc, y_c, wc, hc)
    _pairs_panel(ax)
    S.title(ax, "(c) Pairs of classes")
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C1: the pair curves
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


def pair_curves(docs: dict, net: str, key: str):
    """(eps_S, the runs' rejection, runs x points) of a label set's pair curve where every run lets at least 20
    background jets through (the curve files' cut, mlst_v4.roc_series); None with fewer than two runs."""
    series = [s for m in R._models(docs, net, key) if m in docs and (s := M.V4.roc_series(docs[m], key)) is not None]
    if len(series) < 2:
        return None
    eps = np.asarray(series[0][0], float)
    rej = np.array([np.asarray(s[1], float) for s in series])
    ok = np.isfinite(rej).all(axis=0)
    return (eps[ok], rej[:, ok]) if ok.sum() >= 2 else None


def draw_figA_pairs(path: pathlib.Path) -> None:
    """Rejection against signal efficiency of the six pairs, two a row: each label set's mean curve over its runs (the
    random grouping over its five groupings); under each panel the ratio to the 188-class mean with a band of each
    curve's SD over the 188-class mean (ledger 37, 1.4's rule); the legend above."""
    docs = R._family("pairs")
    w, wgap, left = R.PAIR_W[2], R.PAIR_WGAP, R.PAIR_LEFT - 0.35
    h = A_PAIRS_ASPECT * w
    rh, hgap = A_PAIRS_RATIO * h, 1.35 + R.X_LABEL
    top = S.LEGEND_TOP + 0.45 * 2 + 0.65
    rows = -(-len(A_PAIRS) // 2)
    fig = S.figure_cm(S.PRINT_W, top + rows * (h + 0.1 + rh) + (rows - 1) * hgap + 1.0)
    mains, ratios, values, handles = [], [], [], {}
    for k, key in enumerate(A_PAIRS):
        i, j = divmod(k, 2)
        x, y = left + j * (w + wgap), top + i * (h + 0.1 + rh + hgap)
        ax = S.axes_cm(fig, x, y, w, h)
        rx = S.axes_cm(fig, x, y + h + 0.1, w, rh, sharex=ax)
        ax.tick_params(labelbottom=False)
        R._roc_axes(ax)
        S.fine_grid(rx)
        curves = {net: c for net in NETS if (c := pair_curves(docs, net, key)) is not None}
        ref_eps, ref_rej = curves["L188"]
        start = float(np.min(ref_eps))           # every curve from where the 188-class one starts (ledger 34.3)
        for net in reversed(NETS):
            if net not in curves:
                continue
            eps, rej = curves[net]
            keep = eps >= start - 1e-9
            eps, rej = eps[keep], rej[:, keep]
            look = S.look(net, linewidth=S.LW_CURVE, zorder=2.0)
            ax.plot(eps, _curve_mean(rej.T), **look)
            common, a, b = np.intersect1d(np.round(eps, 9), np.round(ref_eps, 9), return_indices=True)
            m, s = _band(rx, common, rej[:, a].T, look["color"], ref_at=ref_rej[:, b].T, line=look)
            values += list(m - s) + list(m + s)
            handles.setdefault(net, Line2D([], [], **S.look(net), linewidth=S.LW_CURVE, label=S.LEGEND[net]))
        S.title(ax, R.PAIR_TITLE[key])
        S.labels(ax, ylabel=S.Y_REJ if h >= R.Y_REJ_WORDS else r"Rejection ($1/\varepsilon_B$)")
        S.labels(rx, xlabel=S.X_EPS, ylabel="Ratio")
        rx.tick_params(labelbottom=True)
        mains.append(ax)
        ratios.append(rx)
    R._y_range(mains)
    R._ratio_axis(ratios, values, "log")
    for ax in mains:
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: "" if abs(t - 1) < 1e-9 else S.pow10(t)))
    S.letter_panels(mains)
    _start_at_188(fig)
    S.fig_legend(fig, [handles[n] for n in NETS if n in handles], top_cm=S.LEGEND_TOP, ncol=3)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 4: the resonance benchmark
def draw_fig5(path: pathlib.Path) -> None:
    """Signal efficiency against background efficiency (both logarithmic) of X->bb and X->bs, from the curves of
    gallery_physics._xbx_series: the classifier on the frozen features of the four nested label sets, each curve the
    mean over runs with a band of their SD (ledger 37, 1.4). Under each panel the ratio to the 188-class mean on a
    linear scale, its band each curve's SD over the 188-class mean; a dotted line at 1% background efficiency; the
    legend inside (a)."""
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
            curves[key] = (x, y * np.sqrt(x))                 # each run's signal efficiency at x
        ref_x, ref_eff = curves["L188"]
        for key, label, style, _ in reversed(series):
            x, eff = curves[key]
            look = {**style, "linewidth": S.LW_CURVE}
            m, s = _band(ax, x, eff.T, style["color"], line={**look, "label": label})
            low.append(float(np.min(m - s)))
            xs += [float(np.min(x)), float(np.max(x))]
            common, i, j = np.intersect1d(np.round(x, 12), np.round(ref_x, 12), return_indices=True)
            r, rs_ = _band(rx, common, eff[:, i].T, style["color"], ref_at=ref_eff[:, j].T, line=look)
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
SIZE_X_END = 1.3             # ledger 37, part 3: the x axis ends just past the largest training set
SIZE_LEGEND_ROOM = 0.22      # (a)'s y range widened downward by this share of it: the legend under the dashed line


def _dashed_scratch(maker):
    """ledger 36: trained from scratch dark grey and dashed."""
    def make(key, ds, met):
        series, line, mark, label = maker(key, ds, met)
        return series, {**line, "color": S.GREY_DARK, "linestyle": "--"}, {**mark, "markeredgecolor": S.GREY_DARK,
                                                                           "markerfacecolor": S.GREY_DARK}, label
    return make


def draw_fig4(path: pathlib.Path) -> None:
    """Fine-tuned JetClass-II and JetClass accuracy against the number of training jets (every point the fixed-schedule
    cell at its row's recorded rate, gallery_labelset._settled), each label set and training from scratch (dark grey,
    dashed) the mean over runs with a band of their SD; under each panel each label set's mean less the 188-class
    mean with the SD over that label set's runs (ledger 37, 1.5); one legend inside (a)'s empty lower right."""
    makers = [_pct_series(_dashed_scratch(G._tuned(r)) if r == "SCRATCH" else G._tuned(r)) for r in SIZE_NETS]
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, top = LOWER_OF_UPPER * h, 0.6
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + lh + 1.0)
    axes, handles = [], {}
    for k, (key, ds, met, title) in enumerate(SIZE_PANELS[:2]):
        x = G.SIZE_LEFT + k * (w + G.SIZE_WGAP)
        ax = S.axes_cm(fig, x, top, w, h)
        rx = S.axes_cm(fig, x, top + h + 0.1, w, lh, sharex=ax)
        rx.set_label(RATIO_LABEL)
        ax.tick_params(labelbottom=False)
        axes.append(ax)
        panel = dict(zip(SIZE_NETS, (m(key, ds, met) for m in makers)))
        ns = sorted({n for series, *_ in panel.values() for n in series})
        ax.set_xscale("log")
        ax.set_xlim(min(ns) / G.SIZE_PAD, max(ns) * SIZE_X_END)
        rx.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
        rx.xaxis.set_minor_formatter(ticker.NullFormatter())
        S.title(ax, title)
        S.labels(ax, ylabel="Accuracy (%)")
        S.labels(rx, G.X_JETS, SIZE_LOWER_Y)
        for a in (ax, rx):
            S.fine_grid(a)
        ref = panel["L188"][0]
        for net in reversed(SIZE_NETS):
            series, line, mark, label = panel[net]
            xs = sorted(series)
            look = {**line, **mark, "linewidth": S.LW_CURVE, "markersize": G.MARKER}
            _band(ax, xs, [series[n] for n in xs], line["color"], line=look)
            handles.setdefault(net, Line2D([], [], **look, label=label))
            if net not in ("SCRATCH", "L188"):
                common = [n for n in xs if n in ref]
                _band(rx, common, [series[n] for n in common], line["color"], shift_at=[ref[n] for n in common],
                      line=look)
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        S.data_ylim(ax)
        if k == 0:                           # the legend's room in (a)'s lower right, under trained from scratch
            lo_, hi_ = ax.get_ylim()
            ax.set_ylim(lo_ - SIZE_LEGEND_ROOM * (hi_ - lo_), hi_)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        S.data_ylim(rx, pad=0.12)
        lo_, hi_ = rx.get_ylim()
        span = hi_ - lo_
        rx.set_ylim(min(lo_, -0.1 * span), max(hi_, 0.1 * span))      # the 188-class line inside
        rx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        S.clear_edge_labels(rx, high=True)
    S.legend(axes[0], handles=[handles[n] for n in SIZE_NETS], loc="lower right", handlelength=2.0)
    S.letter_panels(axes)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C2
LAST = 10                  # the checkpoint is the best of the last ten epochs (Methods)
CKPT = C.P.DATA / "ckpt_identity" / "identity.json"
VAL_LEGEND_ROOM = 0.36     # the share of the panel under the lowest curve: the legend's room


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
    SD; the last ten epochs shaded (the checkpoint is the best of them, chosen_epochs checks it); the legend inside the
    panel, under the curves (ledger 37, 1.7 and part 3: no per-run ticks)."""
    chosen_epochs()                     # the build's checkpoints are the best of the last ten epochs
    docs, runs = M._load(C.P.DATA / "compute"), M._pooled(C.RUNS)
    w, left, top = 11.0, 2.4, 0.35
    h = 0.7 * w
    fig = S.figure_cm(S.PRINT_W, top + h + 1.25)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fine_grid(ax)
    low, high = [], []
    for row in SUMMARY_ROWS:
        have = PERCENT * np.array([[e["val_acc"] for e in docs[m]["epochs"]] for m in runs[row]
                                   if m in docs and "val_acc" in docs[m]["epochs"][0]])
        if not len(have):
            raise C.Absent(f"no validation accuracy per epoch for {row} (compute/)")
        x = np.arange(1, have.shape[1] + 1)
        m, s = _band(ax, x, have.T, S.SERIES[row],
                     line={**S.look(row), "linewidth": S.LW_CURVE, "label": S.LEGEND[row]})
        low.append(float(np.min(m - s)))
        high.append(float(np.max(m + s)))
    n_ep = len(next(iter(docs.values()))["epochs"])
    ax.axvspan(n_ep - LAST + 0.5, n_ep + 0.5, color=S.GREY_LIGHT, alpha=0.5, linewidth=0, zorder=0.6)
    ax.set_xlim(0, n_ep + 1)
    lo, hi = min(low), max(high) + 1.0
    ax.set_ylim((lo - VAL_LEGEND_ROOM * hi) / (1 - VAL_LEGEND_ROOM), hi)
    ax.set_xlabel("Pretraining epoch", fontsize=APPENDIX_PT)
    ax.set_ylabel("Validation accuracy (%)", fontsize=APPENDIX_PT)
    ax.tick_params(labelsize=APPENDIX_PT)
    handles = ax.get_legend_handles_labels()[0][:len(SUMMARY_ROWS)] + [
        Patch(facecolor=S.GREY_LIGHT, alpha=0.5, linewidth=0, label=f"last {LAST} epochs")]
    S.legend(ax, handles=handles, loc="lower right", ncol=2, fontsize=APPENDIX_PT, columnspacing=1.0,
             handlelength=1.8)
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
# figcheck's panel shapes where they differ from its default: Fig. 3(c) a wide row panel, Fig. C1's short panels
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

#!/usr/bin/env python3
"""The paper's main and appendix figures (PI 2026-11-30, ledger 36, part C: the figures of commit 8f73f2d1 restored with
the listed fixes; PI 2026-12-01, ledger 37: one rule for every error bar; ledger 38, section C of
docs/REVIEW_38_final_fb0166f.md: Figs. 1 and 2 redrawn, Fig. 3(c) as a ratio, probes in Fig. 5, Fig. A1 no longer drawn),
drawn with the rewrite's names (RW-5):

    python3 experiments/FIGS/figstyle/v2_main.py [--outdir paper/journal/v2/figures] [--check]

  fig1_design         Fig. 1: the label sets as a tree over eight real jets, thin grey links (RW-G)
  fig2_rankings       Fig. 2: 188-class accuracy, rejection at 90% for X->bb vs cc and QCD with b vs light; linear
                      probe (a-c), attentive probe (d-f) and fine-tuned (g-i)
  fig3_boundary       Fig. 3 (user 29 Dec): X->bb against X->cc, linear probe and fine-tuned; (a, b) nested and random, (c, d) flavor-boundary
  fig4_finetune       Fig. 4 (RW-G): fine-tuned accuracy against size, the differences to 188 classes as bands below
  fig5_transfer       Fig. 5 (user 29 Dec): X->bb and X->bs at 1% background efficiency, class token (a, b) and mean particle
                      token (c, d); JetClass recall per class, 17 minus 188 classes, linear probe (e) and fine-tuned (f)
  figB1_validation    Fig. B1: validation accuracy of the pretraining runs against epoch
  figC_boundary_attentive  appendix: Fig. 3 for the attentive probe
  fig7_resonance      appendix: the curves behind Fig. 5(a, b)
  fig4_umap           appendix: UMAP of the frozen features of X->bb, X->cc, X->qq and QCD jets, the four nested sets
  figE3_mass_size     appendix: JetClass-II and JetClass against training size, with and without the mass regression
  figE5_umap_mass     appendix: the UMAP for 162 and 17 classes without and with the mass regression
  RELEASE (drawn, not in the paper): figC3_confusion, figE2_massdiff, figC8_benchmarks_size, fig2_accuracy_pair,
                      fig2_accuracy, figE1_mass, fig9_size, fig8_jetclass, figC2_flavor, and (RW-G) fig3_merges,
                      fig5_bbcc (figC1_pairs, figE4_probe_scaling back in the paper, user 18 Dec)

Ledger 37, part 1: every bar and band is the mean +- one standard deviation over runs (ddof 1), from mean_sd and from
nothing else; it is drawn only by _bar, _band and _hband, which take the runs (user RW-E (a): no figure shows a
single run). No min-max, single runs, per-run ticks,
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
import os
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
import gen_third as GEN  # noqa: E402
import v2_sizes as VS  # noqa: E402
import v2_ssl as SS  # noqa: E402
import xbx_data as XD  # noqa: E402

M = C.M
OUT = C.P.REPO / "paper/journal/v2/figures"
# RW-5: one name each
NAMES = {"RAND": "17 classes (random)",       # HANDOFF RWFIGS (2): one name in every legend and axis
         "L162_MASS": "162 classes + mass target",
         "R16_Q1_MASS": "17 classes + mass target", "SCRATCH": "trained from scratch", "SOPHON": "Sophon (released)",
         "INIT_BN": "untrained network"}
OUTPUT_SCORES = "(output scores)"        # Sophon's X->bb discriminant, summed from the network's output scores
REJ30 = r"$\mathrm{Rej}_{30\%}$"         # ParT's notation
PERCENT = 100.0                          # PI 2026-11-25 (ledger 32.3): accuracy in percent on every accuracy axis
SUMMARY_ROWS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "L162_MASS", "R16_Q1_MASS")     # Table 2's pretrained rows
NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")       # the nested sets and the random grouping (its five groupings)
XBX_NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")      # ledger 38, E9: the random groupings in Fig. 4
XBX_ASPECT = 0.62            # Fig. 4's upper panels, height over width; its ratio panels as tall (ledger 38: at least half)
X_EPS_B = r"Background efficiency ($\varepsilon_B$)"
LOWER = 0.4            # ledger 36: a lower panel 40% of its panel's height, upper and lower parts together
LOWER_OF_UPPER = LOWER / (1 - LOWER)      # the same as a share of the upper part's height
RATIO_LABEL = "<ratio>"                   # figcheck: a lower panel, part of the panel above it
DIRECT = "direct label"                   # figcheck: a label of a line or marker, inside its panel
DOT, BAR = 3.5, 0.8                       # pt: a mean's point and its standard-deviation bar (user 15 Dec: lighter)
PT_DOT = 4.5                              # pt: the markers of the other point plots (user 15 Dec: was 5.0)
PAPER_LW_CURVE, PAPER_MARKER = 1.1, 3.0   # user 15 Dec: curves and size-plot markers lighter in the paper (book: 1.3, 4)
RAND_MARKER = "D"     # user 2026-12-11: a diamond (a plus reads as an error bar's caps)
# user 2026-12-11 (Option A): the nested label sets dark to light in their order, the random groupings orange; nested
# sets circles, the random groupings diamonds. Paper figures only (names()); the results book keeps style_v5's colours.
# HANDOFF RWD2FIGS (user RW-D2): 43 and 17 classes darker, so that 17 holds in greyscale (contrast to white 3.2, was 2.1)
V2_SERIES = {"L188": "#440154", "L162": "#31678E", "R42_Q1": "#1E9070", "R16_Q1": "#6A9E12", "RAND": "#D55E00"}
# HANDOFF RWDFIGS (user RW-D, MLST): symbols as well as colour, each label set its own shape (CURVE_MARKERS')
V2_MARKERS = {"L188": "o", "L162": "s", "R42_Q1": "^", "R16_Q1": "v", "RAND": RAND_MARKER}
# the self-supervised model (v2_ssl.SHOW): dark red and a star, apart from every set of Figs. 2 and 4 in normal and
# colour-deficient vision (CIEDE2000 at least 20) and in greyscale (L* 31 between 188's 15 and 162's 42)
V2_SERIES_SSL, SSL_MARKER = "#99000D", "*"
MAIN_PT = 9.0          # RW-D (MLST): every letter of every paper figure at least 9 pt at print size


def ssl_runs() -> list:
    """The self-supervised runs when the paper shows them (v2_ssl.shown), else []."""
    return SS.shown(C.P.REPO, C.P.DATA)


@contextlib.contextmanager
def names():
    """The rewrite's names in every legend the gallery's parts draw, and the random grouping's marker, for the length
    of a drawing."""
    legend, tag, series, markers = dict(S.LEGEND), PH.DIRECT_TAG, dict(S.SERIES), dict(S.MARKERS)
    lw, mk, pts = S.LW_CURVE, G.MARKER, (S.TICK_PT5, S.LEGEND_PT5)
    S.LW_CURVE, G.MARKER = PAPER_LW_CURVE, PAPER_MARKER
    S.TICK_PT5 = S.LEGEND_PT5 = MAIN_PT
    S.LEGEND.update(NAMES)
    S.LEGEND.update({n: name for n, name, _, _ in BOUND_SETS})    # RWD2FIGS: Fig. 3's names and colours everywhere
    PH.DIRECT_TAG = OUTPUT_SCORES
    S.SERIES.update(V2_SERIES)
    S.SERIES.update({"L162_MASS": S.tint(V2_SERIES["L162"]), "R16_Q1_MASS": S.tint(V2_SERIES["R16_Q1"])})
    S.SERIES.update({n: colour for n, _, colour, _ in BOUND_SETS})
    S.MARKERS.update(V2_MARKERS)
    S.LEGEND[SS.SSL], S.SERIES[SS.SSL], S.MARKERS[SS.SSL] = SS.SSL_LABEL, V2_SERIES_SSL, SSL_MARKER
    try:
        yield
    finally:
        S.LEGEND.clear()
        S.LEGEND.update(legend)
        PH.DIRECT_TAG = tag
        S.SERIES.clear()
        S.SERIES.update(series)
        S.MARKERS.clear()
        S.MARKERS.update(markers)
        S.LW_CURVE, G.MARKER = lw, mk
        S.TICK_PT5, S.LEGEND_PT5 = pts


def v2_style() -> None:
    S.use_style5(simplify=True)


def _heading(fig, top: float, text: str, x: float = 0.5) -> None:
    """A bold heading over the rows of panels that belong together, its top edge top cm from the figure's top, centred
    at the share x of the width."""
    fig.text(x, 1 - top / (fig.get_figheight() / S.CM), text, ha="center", va="top", fontsize=S.LABEL_PT5,
             fontweight="bold")


# ------------------------------------------------------------------ ledger 37, 1.1: the one source of every bar
def mean_sd(runs) -> tuple:
    """The mean and the standard deviation (ddof 1) of a quantity over its runs, the only uncertainty a figure draws.
    One run is refused: ledger 37 draws no single-run point or curve."""
    v = np.asarray(runs, float).ravel()
    if v.size < 2:
        raise ValueError(f"mean_sd: {v.size} run(s); a quantity with one run is not drawn (ledger 37)")
    return float(v.mean()), float(v.std(ddof=1))


def _bar(ax, x, y, colour, *, filled=True, marker="o", size=DOT, caps=0.0, elw=BAR, bar_alpha=1.0, z=2.7,
         bar_z=None, mew=0.9) -> tuple:
    """A point at the mean of its runs with a bar of their standard deviation: x and y each a number (exact, no bar) or
    the runs. bar_z: the bars' zorder (under the marker unless given). A bar shorter than the marker is hidden by it;
    no runs are drawn (PI 2026-12-10). Returns (x, y) as drawn."""
    xm, xs = (x, None) if np.ndim(x) == 0 else mean_sd(x)
    ym, ys = (y, None) if np.ndim(y) == 0 else mean_sd(y)
    if xs is not None or ys is not None:
        ax.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="none", ecolor=colour, elinewidth=elw, capsize=caps,
                    capthick=elw, alpha=bar_alpha, zorder=z - 0.2 if bar_z is None else bar_z)
    size = size * (S.STAR_SCALE if marker == "*" else 1.0)
    ax.plot([xm], [ym], linestyle="none", marker=marker, markersize=size, markeredgecolor=colour,
            markeredgewidth=mew, zorder=z, markerfacecolor=colour if filled else "white")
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


def _hband(ax, runs, colour, vertical: bool = False) -> tuple:
    """A horizontal (vertical: a vertical) dashed line at the mean of the runs with a band of their standard deviation
    (trained from scratch)."""
    m, s = mean_sd(runs)
    span, line = (ax.axvspan, ax.axvline) if vertical else (ax.axhspan, ax.axhline)
    span(m - s, m + s, color=colour, alpha=L.BAND, linewidth=0, zorder=0.9)
    line(m, color=colour, linestyle="--", linewidth=S.LW_CURVE, zorder=1.0)
    return m, s


def _curve_mean(runs_at) -> np.ndarray:
    """The mean curve of runs_at (as _band) where no band is drawn."""
    return np.array([mean_sd(r)[0] for r in runs_at])


# ------------------------------------------------------------------ the runs against training size (E7) and pairing
E7_CSV = C.P.DATA / "stats" / "e7_size_runs.csv"


def size_runs() -> dict:
    """{(task, mode, n_train, label set): {run: accuracy in percent}} of the build's stats/e7_size_runs.csv (ledger 38,
    E7): linear probes and fine-tuned models per run at 10^4, 10^5 and 10^6 training jets, JetClass-II and JetClass."""
    out = {}
    with E7_CSV.open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            out.setdefault((r["task"], r["mode"], int(r["n_train"]), r["label_set"]), {})[r["run"]] = (
                PERCENT * float(r["accuracy"]))
    return out


def _seed(run: str) -> str:
    return re.search(r"-s(\d+)$", run).group(1)


# ------------------------------------------------------------------ Fig. 1: the label sets as a tree over real jets
LABEL_MAP = C.P.REPO / "configs/labelmaps/rung_label_maps.v1.csv"
FIG1_JETS_JSON = C.P.DATA / "fig1_tree_jets.json"       # the eight jets (its "_about" says where they come from)
# user 2026-12-11: one panel like Hong et al.'s Fig. 1, real jets and brackets; the jets the other session's choice
# (lepton flavour merged at 43, heavy flavour at 17). (key in FIG1_JETS_JSON, class of the label map, its 188-class name)
FIG1_JETS = (("X_bb", "label_X_bb", r"$X\to b\bar b$"), ("X_cc", "label_X_cc", r"$X\to c\bar c$"),
             ("X_qq", "label_X_qq", r"$X\to q\bar q$"), ("X_ee", "label_X_ee", r"$X\to ee$"),
             ("X_mm", "label_X_mm", r"$X\to\mu\mu$"), ("QCD_bb", "label_QCD_bb", r"QCD ($b\bar b$)"),
             ("QCD_c", "label_QCD_c", r"QCD ($c$)"), ("QCD_light", "label_QCD_light", "QCD (light)"))
# the rows below 188: (column of the label map, {first jet of a group: its name}); a group not named keeps its name
FIG1_LEVELS = (("L162", {"QCD_bb": "QCD"}),
               ("R42_Q1", {"X_bb": "$X\\to b\\bar b$\n$+\\,b\\bar c, b\\bar q$",
                           "X_cc": "$X\\to c\\bar c$\n$+\\,c\\bar s, c\\bar q$",
                           "X_qq": "$X\\to q\\bar q$\n$+\\,s\\bar s, s\\bar q, gg$", "X_ee": r"$X\to\ell\ell$"}),
               ("R16_Q1", {"X_bb": r"$X\to$two quarks or gluons"}))
FIG1_FS = 9.0       # HANDOFF RWDFIGS: every letter of a main figure at least 9 pt
FIG1_LW, FIG1_LINK = 0.8, "#777777"      # pt: every link (user RW-G: plain thin grey lines, no notes; the caption explains)
FIG1_INK = "#333333"
FIG1_PARTICLE = "#2B2B2B"     # every particle one colour: the prongs are the point, not the particle types
FIG1_DR = 0.8                 # the jet radius, drawn as the disc
FIG1_R, FIG1_STEP = 0.72, 1.6      # cm: a disc's radius, the distance between jets (RWGFIGS: room for "188 classes")
FIG1_LAST = 0.22                   # cm: the last jet farther, its name clear of its neighbour's


def fig1_tree() -> list:
    """[(label-map column, [(first jet, last jet, name)])] for 188 and every row below: the jets' groups in each label
    set, read from the label map (each group checked to be a run of neighbouring jets)."""
    rows = {r["class_name"]: r for r in csv.DictReader(LABEL_MAP.open())}
    keys = [k for k, _, _ in FIG1_JETS]
    names = [n for _, _, n in FIG1_JETS]
    out = [("L188", [(i, i, names[i]) for i in range(len(keys))])]
    for col, named in FIG1_LEVELS:
        ids = [rows[c][col] for _, c, _ in FIG1_JETS]
        groups, i = [], 0
        while i < len(ids):
            b = i
            while b + 1 < len(ids) and ids[b + 1] == ids[i]:
                b += 1
            if ids[i] in ids[b + 1:]:
                raise SystemExit(f"FATAL: Fig. 1, {col}: the group of {keys[i]} is not a run of neighbouring jets")
            prev = [g for g in out[-1][1] if g[0] == i and g[1] == b]
            if keys[i] not in named and not prev:
                raise SystemExit(f"FATAL: Fig. 1, {col}: the new group of {keys[i]} has no name")
            groups.append((i, b, named.get(keys[i]) or prev[0][2]))
            i = b + 1
        out.append((col, groups))
    return out


def draw_fig1(path: pathlib.Path) -> None:
    """User 2026-12-11: the label sets as a tree. A row of real JetClass-II jets (eta-phi, marker area by the square root
    of pt, clipped to the jet radius; user 2026-12-11: no letters for the decay products), their 188-class names, and
    below them one row per label set, thin grey lines joining each class to its class in the next row (fig1_tree);
    each row named "N classes" in black (RWGFIGS 1, user RW-G: no notes, no colours)."""
    jets = json.loads(FIG1_JETS_JSON.read_text())
    tree = fig1_tree()
    W, H = S.PRINT_W, 5.95              # user 18 Dec: panel (b) dropped (the text and Fig. 3(b) carry the groupings)
    fig = S.figure_cm(W, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.exact_size = True
    txt = dict(fontsize=FIG1_FS, ha="center", va="center", color=FIG1_INK)
    r, sc = FIG1_R, FIG1_R / FIG1_DR
    xs = [2.68 + i * FIG1_STEP + FIG1_LAST * (i == len(FIG1_JETS) - 1) for i in range(len(FIG1_JETS))]
    yj = H - 0.12 - r

    for x, (key, _, _) in zip(xs, FIG1_JETS):
        j = jets[key]
        disc = matplotlib.patches.Circle((x, yj), r, facecolor="#F4F4F4", edgecolor="#BBBBBB", linewidth=0.6, zorder=0)
        ax.add_patch(disc)
        px, py, pt = (np.asarray(j[c], float) for c in ("x", "y", "pt"))
        o = np.argsort(pt)                                           # the hardest particles on top
        dots = ax.scatter(x + sc * px[o], yj + sc * py[o], s=24 * np.sqrt(pt[o] / j["jet_pt"]) + 0.8,
                          color=FIG1_PARTICLE, linewidths=0, zorder=2)
        dots.set_clip_path(disc)

    y = yj - r - 0.3
    ax.text(0.15, y + 0.45, "Label set", **{**txt, "ha": "left", "color": "black", "fontweight": "bold"})
    prev = None
    for col, groups in tree:
        two = any("\n" in n for _, _, n in groups)
        if prev is not None:
            y_new = y - 0.95 - (0.2 if two or prev[1] else 0)
            top, bot = y - (0.42 if prev[1] else 0.2), y_new + (0.42 if two else 0.2)
            mid = (top + bot) / 2
            for a, b, _ in groups:
                kx = [(xs[i0] + xs[i1]) / 2 for i0, i1, _ in prev[0] if i0 >= a and i1 <= b]
                xm = (xs[a] + xs[b]) / 2
                c, lw = FIG1_LINK, FIG1_LW
                if len(kx) == 1:
                    ax.plot([xm, xm], [top, bot], color=c, linewidth=lw, solid_capstyle="butt")
                else:
                    for xx in kx:
                        ax.plot([xx, xx], [top, mid], color=c, linewidth=lw, solid_capstyle="butt")
                    ax.plot([min(kx), max(kx)], [mid, mid], color=c, linewidth=lw, solid_capstyle="projecting")
                    ax.plot([xm, xm], [mid, bot], color=c, linewidth=lw, solid_capstyle="butt")
            y = y_new
        for a, b, name in groups:
            ax.text((xs[a] + xs[b]) / 2, y, name, **txt)
        ax.text(0.15, y, S.LEGEND[col], **{**txt, "ha": "left", "color": "black"})
        prev = (groups, two)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 2: accuracy of each label set
# User 2026-12-11 (reverses ledger 38's C-F2 "differences"): plain accuracy, not the change from 188 classes; rows the
# linear probe and fine-tuned, columns JetClass-II and JetClass; the two panels of a dataset share their y axis and every
# panel spans the same number of points; one marker a label set at its tick, no offsets, no connectors.
ACC_SETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")
ACC_X = (0.0, 1.0, 2.0, 3.0, 4.6)        # the random groupings apart, behind a dotted divider at ACC_DIVIDER
ACC_DIVIDER = 3.8
ACC_TICKS = ("188\nclasses", "162\nclasses", "43\nclasses", "17\nclasses", "17 classes\n(random)")    # RWFIGS (2)
ACC_XLIM = (-0.5, 5.1)
ACC_ROWS = (("probe", "linear probe", False), ("ft", "fine-tuned", True))     # (mode, its name, filled)
ACC_TASKS = ("JetClass-II", "JetClass")
ACC_N = 1_000_000            # Table 3's fine-tuning and Table 2's probes: 10^6 training jets
ACC_W, ACC_H, ACC_LEFT, ACC_WGAP, ACC_TOP, ACC_HGAP, ACC_BOTTOM = 5.9, 3.55, 1.45, 1.4, 1.2, 1.75, 1.15
ACC_FIG_H = ACC_TOP + 2 * ACC_H + ACC_HGAP + ACC_BOTTOM
ACC_STEP = 2.0               # points between gridlines; a panel spans a whole number of steps
ACC_PAD = 0.3                # points kept free between the outermost bar or line and the frame
ACC_DOT, ACC_BAR, ACC_CAP, ACC_MEW = 5.0, 1.0, 2.0, 1.1      # pt: marker, bar width, cap length, marker edge (user 15 Dec)
ACC_YLABEL = "Accuracy (%)"
ACC_XLABEL = "Pretraining label set"


def accuracy_runs(task: str) -> dict:
    """{"probe" | "ft": {label set: its runs' accuracy in percent}, "scratch": the runs trained from scratch}, at ACC_N
    training jets (size_runs). Trained from scratch is one network, drawn in both rows."""
    runs = size_runs()
    out = {mode: {net: list(runs[(task, name, ACC_N, net)].values()) for net in ACC_SETS} for mode, name, _ in ACC_ROWS}
    out["scratch"] = list(runs[(task, "fine-tuned", ACC_N, "SCRATCH")].values())
    return out


def accuracy_ylims() -> dict:
    """{task: (low, high)}: one span for every panel, a whole number of ACC_STEP, wide enough for the widest dataset;
    each dataset's two panels share their range, which starts on a gridline."""
    ext = {}
    for task in ACC_TASKS:
        d = accuracy_runs(task)
        ends = [v for mode, _, _ in ACC_ROWS for net in ACC_SETS
                for v in (lambda m, s: (m - s, m + s))(*mean_sd(d[mode][net]))]
        m, s = mean_sd(d["scratch"])
        ext[task] = (min(ends + [m - s]), max(ends + [m + s]))
    span = ACC_STEP * math.ceil(max(hi - lo + 2 * ACC_PAD for lo, hi in ext.values()) / ACC_STEP)
    out = {}
    for task, (lo, hi) in ext.items():
        low = ACC_STEP * math.floor(((lo + hi) / 2 - span / 2) / ACC_STEP)
        if low > lo - ACC_PAD:
            low -= ACC_STEP
        if low + span < hi + ACC_PAD:
            low += ACC_STEP
        if not (low <= lo - ACC_PAD and hi + ACC_PAD <= low + span):
            raise ValueError(f"Fig. 2: {task} does not fit a {span}-point span")
        out[task] = (low, low + span)
    return out


def draw_fig2(path: pathlib.Path) -> None:
    """User 2026-12-11: accuracy of each label set at 10^6 training jets, in percent; rows the linear probe (hollow
    markers) and the fine-tuned models (filled), columns JetClass-II and JetClass. A marker the mean over runs, its bar
    the SD (mean_sd; a bar shorter than the marker is hidden by it); trained from scratch the dashed line with its SD
    band in both rows; the legend in a row above (coordinator 2026-12-11)."""
    fig = S.figure_cm(S.PRINT_W, ACC_FIG_H)
    ylims = accuracy_ylims()
    axes = []
    for r, (mode, mode_name, filled) in enumerate(ACC_ROWS):
        for k, task in enumerate(ACC_TASKS):
            d = accuracy_runs(task)
            ax = S.axes_cm(fig, ACC_LEFT + k * (ACC_W + ACC_WGAP), ACC_TOP + r * (ACC_H + ACC_HGAP), ACC_W, ACC_H)
            ax.set_ylim(*ylims[task])
            ax.set_xlim(*ACC_XLIM)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(ACC_STEP))
            ax.yaxis.grid(True, color=S.GREY_LIGHT, linewidth=0.5, zorder=0)
            ax.xaxis.grid(False)
            ax.axvline(ACC_DIVIDER, color="0.7", linewidth=0.6, linestyle=":", zorder=0.5)
            _hband(ax, d["scratch"], S.GREY_DARK)
            for x, net in zip(ACC_X, ACC_SETS):
                _bar(ax, x, d[mode][net], S.SERIES[net], filled=filled, marker=S.MARKERS[net],
                     size=ACC_DOT * (0.92 if S.MARKERS[net] == "D" else 1.0), caps=ACC_CAP, elw=ACC_BAR, z=2.7,
                     mew=ACC_MEW)
            ax.xaxis.set_major_locator(ticker.FixedLocator(ACC_X))
            ax.xaxis.set_major_formatter(ticker.FixedFormatter(ACC_TICKS))
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.tick_params(axis="x", which="both", length=0, labelsize=S.TICK_PT5)
            S.title(ax, f"({'abcd'[2 * r + k]}) {task}, {mode_name}")
            ax.set_xlabel(ACC_XLABEL, fontsize=S.LABEL_PT5)
            if k == 0:
                ax.set_ylabel(ACC_YLABEL, fontsize=S.LABEL_PT5)
            axes.append(ax)
    dot = dict(linestyle="none", marker="o", markersize=ACC_DOT, markeredgecolor=S.GREY_DARK, markeredgewidth=ACC_MEW)
    handles = [Line2D([], [], **dot, markerfacecolor="white", label="linear probe"),
               Line2D([], [], **dot, markerfacecolor=S.GREY_DARK, label="fine-tuned"),
               Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"]),
               Line2D([], [], linestyle="none", marker=S.MARKERS["RAND"], markersize=ACC_DOT * 0.92,
                      markeredgecolor=S.SERIES["RAND"], markeredgewidth=ACC_MEW, markerfacecolor=S.SERIES["RAND"],
                      fillstyle="left", markerfacecoloralt="white",
                      label=S.LEGEND["RAND"])]           # blind read 1, A33: the diamond behind the dotted divider;
    # blind read 2, A26: half filled, as it is open in the probe row and filled in the fine-tuned row
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=4, handlelength=2.2, columnspacing=1.6)
    S.save(fig, path)


# HANDOFF RWFIGS (1), user RW-T 4: a two-panel draft beside the 2x2, both to the user. (a) JetClass-II, (b) JetClass;
# the linear probe (open) and fine-tuned (filled) at each label set's tick, dodged by PAIR_DODGE in x (at 188 and 162 on
# JetClass-II the two lie within 0.2 points); the 2x2's y-ranges, scratch line and divider.
PAIR_DODGE = 0.17            # x units each side of the tick: probe left, fine-tuned right
PAIR_W, PAIR_H, PAIR_LEFT, PAIR_WGAP, PAIR_TOP, PAIR_BOTTOM = ACC_W, 5.2, ACC_LEFT, ACC_WGAP, 1.2, 1.35


def draw_fig2_pair(path: pathlib.Path) -> None:
    """HANDOFF RWFIGS (1): Fig. 2 as two panels, (a) JetClass-II and (b) JetClass, accuracy at 10^6 training jets in
    percent; per label set the linear probe (open, left of the tick) and the fine-tuned model (filled, right), each the
    mean over runs with its SD bar (_bar); trained from scratch (fine-tuned) the dashed line with its SD band; the random
    groupings right of the dotted divider; y-ranges as the 2x2 (accuracy_ylims)."""
    fig = S.figure_cm(S.PRINT_W, PAIR_TOP + PAIR_H + PAIR_BOTTOM)
    ylims = accuracy_ylims()
    for k, task in enumerate(ACC_TASKS):
        d = accuracy_runs(task)
        ax = S.axes_cm(fig, PAIR_LEFT + k * (PAIR_W + PAIR_WGAP), PAIR_TOP, PAIR_W, PAIR_H)
        ax.set_ylim(*ylims[task])
        ax.set_xlim(*ACC_XLIM)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(ACC_STEP))
        ax.yaxis.grid(True, color=S.GREY_LIGHT, linewidth=0.5, zorder=0)
        ax.xaxis.grid(False)
        ax.axvline(ACC_DIVIDER, color="0.7", linewidth=0.6, linestyle=":", zorder=0.5)
        _hband(ax, d["scratch"], S.GREY_DARK)
        for x, net in zip(ACC_X, ACC_SETS):
            for (mode, _, filled), dx in zip(ACC_ROWS, (-PAIR_DODGE, PAIR_DODGE)):
                _bar(ax, x + dx, d[mode][net], S.SERIES[net], filled=filled, marker=S.MARKERS[net],
                     size=ACC_DOT * (0.92 if S.MARKERS[net] == "D" else 1.0), caps=ACC_CAP, elw=ACC_BAR, z=2.7,
                     mew=ACC_MEW)
        ax.xaxis.set_major_locator(ticker.FixedLocator(ACC_X))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter(ACC_TICKS))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.tick_params(axis="x", which="both", length=0, labelsize=S.TICK_PT5)
        S.title(ax, f"({'ab'[k]}) {task}")
        ax.set_xlabel(ACC_XLABEL, fontsize=S.LABEL_PT5)
        if k == 0:
            ax.set_ylabel(ACC_YLABEL, fontsize=S.LABEL_PT5)
    dot = dict(linestyle="none", marker="o", markersize=ACC_DOT, markeredgecolor=S.GREY_DARK, markeredgewidth=ACC_MEW)
    handles = [Line2D([], [], **dot, markerfacecolor="white", label="linear probe"),
               Line2D([], [], **dot, markerfacecolor=S.GREY_DARK, label="fine-tuned"),
               Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"])]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3, handlelength=2.2, columnspacing=1.6)
    S.save(fig, path)


def _ylim(ax, vals: list, pad: float = 0.12) -> None:
    lo, hi = min(vals), max(vals)
    d = (hi - lo or 1.0) * pad
    ax.set_ylim(lo - d, hi + d)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


# ------------------------------------------------------------------ Fig. 3: classes and pairs of classes
RECALL_JSON = C.P.DATA / "perclass_recall" / "probe_jc2.json"
def recall_runs() -> tuple:
    """({run: recall of each class in percent}, the merge type of a class under a label set): the build's per-class
    recall of every linear probe (perclass_recall/probe_jc2.json) and the evidence build's merge types
    (v2_rev38._kind, as E1 counts them)."""
    import v2_rev38 as RV
    doc = json.loads(RECALL_JSON.read_text())
    rec = {m: PERCENT * np.asarray(d["recall"], float) for m, d in doc["models"].items()}
    return rec, RV._kind(M, C.P.REPO)


# the three flavour merges, then (after a divider) the classes with no flavour partner and the QCD jets
MERGE_KINDS = (("Quark", "quark\nflavor"), ("Lepton", "lepton\nflavor"), ("Both", "quark +\nlepton"),
               ("Neither", "no\nflavor\npartner"), ("Qcd", "QCD"))
MERGE_DIVIDER = 2.5
MERGE_ARMS = ("R42_Q1", "R16_Q1")


def merge_change_runs(arm: str, rec: dict, kind) -> dict:
    """{merge type: the per-seed mean recall change in points over the type's classes, arm less the 188-class run of
    the same seed} (merge_summary's runs: E1, table eone)."""
    runs = M._pooled(C.RUNS)
    ref = {_seed(m): m for m in runs["L188"]}
    out = {}
    for k, _ in MERGE_KINDS:
        cs = [c for c in range(188) if kind(arm, c) == k]
        if cs:
            out[k] = [float(np.mean(rec[m][cs] - rec[ref[_seed(m)]][cs])) for m in runs[arm]]
    return out


def draw_fig3_merges(path: pathlib.Path) -> None:
    """Fig. 3 (coordinator 2026-12-11): where the accuracy is lost. Two panels, 43 and 17 classes, one y axis: per kind
    of merge (table eone's kinds; X->gg with light quarks is "neither"), the mean recall change from the 188-class model
    over the kind's classes, mean +- SD over the seeds; a line at zero; no text in the panels."""
    rec, kind = recall_runs()
    w, h, gap, left, top, bottom = 6.3, 5.0, 0.5, 1.5, 0.55, 2.3
    fig = S.figure_cm(S.PRINT_W, top + h + bottom)
    axes, vals = [], []
    for i, arm in enumerate(MERGE_ARMS):
        ax = S.axes_cm(fig, left + i * (w + gap), top, w, h, **({"sharey": axes[0]} if axes else {}))
        S.fine_grid(ax)
        ax.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_THIN, zorder=1.5)
        ax.axvline(MERGE_DIVIDER, color="#c4c4c4", linewidth=0.6, zorder=1.4)
        runs = merge_change_runs(arm, rec, kind)
        for x, (k, _) in enumerate(MERGE_KINDS):
            if k in runs:
                _bar(ax, x, runs[k], S.SERIES[arm], marker=S.MARKERS[arm], size=PT_DOT, filled=False)   # rule i: probe
                m, s = mean_sd(runs[k])
                vals += [m - s, m + s]
        ax.set_xlim(-0.5, len(MERGE_KINDS) - 0.5)
        ax.xaxis.set_major_locator(ticker.FixedLocator(range(len(MERGE_KINDS))))
        n = {k: sum(kind(arm, c) == k for c in range(188)) for k, _ in MERGE_KINDS}
        ax.xaxis.set_major_formatter(ticker.FixedFormatter([f"{name}\n({n[k]})" for k, name in MERGE_KINDS]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.tick_params(axis="x", which="both", length=0, labelsize=S.TICK_PT5)
        S.title(ax, f"pretrained on {S.LEGEND[arm]}")
        if i:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    pad = 0.06 * (hi - lo)
    axes[0].set_ylim(lo - pad, hi + pad)
    axes[0].set_ylabel("Recall change from 188 classes (points)", loc="center", fontsize=S.LABEL_PT5)
    fig.text((left + w + gap / 2) / S.PRINT_W, 0.2 / (top + h + bottom),
             "Merged in pretraining with classes that differ in (number of classes)",
             ha="center", va="bottom", fontsize=S.LABEL_PT5)
    S.letter_panels(axes)
    S.save(fig, path)


# Fig. 3(c): the pairs, one row each; the three QCD pairs together at the end (ledger 38, C Fig. 3(c) 4)
PAIRS_C = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "gg_vs_qq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
PAIRS_REJ90 = C.P.DATA / "pairs_rej90"      # ledger 37, 1.3: <pair>.json, Rej90 of every run from its probe scores
MIN_BKG = 20                 # background jets that must pass at 90% signal efficiency (ledger 37, 1.3)
def pair_rej90() -> dict:
    """{pair: {label set: {run: Rej90}}} from the build's pairs_rej90/<pair>.json (each run of a label set by the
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
            out.setdefault(k, {}).setdefault(owner[m], {})[m] = float(r["rej90"])
    if few:
        raise SystemExit(f"FATAL: fewer than {MIN_BKG} background jets pass at 90% signal efficiency: {few}")
    return out


def pair_bkg_pass() -> dict:
    """{pair: {run: background jets passing at 90% signal efficiency}} (ledger 37, part 4.3's table)."""
    return {k: {m: r["n_bkg_pass"] for m, r in json.loads((PAIRS_REJ90 / f"{k}.json").read_text())["models"].items()}
            for k in PAIRS_C}


# ------------------------------------------------------------------ Fig. C1: the pair curves
def _start_at_188(fig, step: float | None = None) -> None:
    """Each pair panel's x range starts where its 188-class curve does (ledger 34.3), every curve cut there; x ticks
    every step (by default 0.1, or 0.05 over a range under 0.35), every second step over a range above 0.6, where the
    labels of a narrow panel would touch."""
    ref = S.SERIES["L188"].lower()
    for ax in fig.axes:
        if not re.match(r"\([a-z]\)", ax.get_title()):
            continue
        xs = [float(np.nanmin(ln.get_xdata())) for ln in ax.lines
              if ln.get_color().lower() == ref and ln.get_transform() == ax.transData and len(ln.get_xdata()) > 1]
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
        st = (step or (0.1 if 1 - lo > 0.35 else 0.05)) * (2 if step and 1 - lo > 0.6 else 1)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(st))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(st / 2))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda t, _, d=1 if st >= 0.1 else 2: f"{t:.{d}f}" if t <= 1 + 1e-9 else ""))


def flavor_third(net: str) -> list:
    """The third run of a flavor-boundary grouping once all three are in the paper's data (flav_third), else none."""
    import flav_third
    return flav_third.third(C.P.REPO, C.P.DATA).get(net, [])


def pair_curves(docs: dict, net: str, key: str):
    """(eps_S, the runs' rejection, runs x points) of a label set's pair curve where every run lets at least 20
    background jets through (the curve files' cut, mlst_v4.roc_series); None with fewer than two runs."""
    third = flavor_third(net)
    if any(m not in docs or key not in docs[m]["curves"] for m in third):
        raise SystemExit(f"FATAL: {net} {key}: no curve of {third}")
    series = [s for m in [*R._models(docs, net, key), *third] if m in docs and (s := M.V4.roc_series(docs[m], key)) is not None]
    return _runs_curve(series) if len(series) > 1 else None


def _runs_curve(series: list):
    """(eps_S, the runs' rejection, runs x points) of roc_series' curves where every run has a value, or None."""
    eps = np.asarray(series[0][0], float)
    rej = np.array([np.asarray(s[1], float) for s in series])
    ok = np.isfinite(rej).all(axis=0)
    return (eps[ok], rej[:, ok]) if ok.sum() >= 2 else None


PAIR_YLABEL, PAIR_XLABEL, PAIR_RLABEL = "Background rejection", "Signal efficiency", "Ratio to 188"
# blind read 1, A34: in Fig. 3(c) each label set has its own marker shape, so that close colours are told apart where they
# overlap and in greyscale (S.MARKERS gives every nested set a circle: Figs. 2, 5 and C8)
CURVE_MARKERS = {"L188": "o", "L162": "s", "R42_Q1": "^", "R16_Q1": "v", "RAND": "D", "FLAV_F0": "P", "FLAV_F1": "X",
                 "FLAV_F1R": "*"}
# user 2026-12-12 (coordinator): no markers on the efficiency curves, which suggest measured points; each label set its
# line style and colour, the convention for such curves
CURVE_LS = {"L188": "-", "L162": "--", "R42_Q1": "-.", "R16_Q1": ":", "RAND": (0, (8, 3)), "FLAV_F0": (0, (10, 2, 2, 2)),
            "FLAV_F1": (0, (4, 1.5, 1, 1.5, 1, 1.5)), "FLAV_F1R": (0, (5, 2))}
CURVE_REFERENCE = {"color": "#666666", "linestyle": "-", "linewidth": 0.8}     # the 1% line, unlike the dotted 17 (RWD2FIGS: darker)


def _marker_key(net: str) -> dict:
    """A legend key's marker for net's Fig. 3(c) shape."""
    size = G.MARKER * (S.STAR_SCALE if CURVE_MARKERS[net] == "*" else 1.0)
    return {"marker": CURVE_MARKERS[net], "markersize": size, "markerfacecolor": S.SERIES[net],
            "markeredgecolor": S.SERIES[net]}


def _pair_curves(fig, x: float, top: float, w: float, h: float, rh: float, docs: dict, key: str,
                 nets: tuple = NETS, refs: tuple = ()) -> tuple:
    """One pair at (x, top) cm: each label set's mean rejection curve over its runs (NETS; the random grouping over its
    five groupings), every curve from where the 188-class one starts and only where every run lets at least 20
    background jets through (pair_curves); below it the ratio to the 188-class mean; each curve with its SD band in
    both panels (ledger 37, 1.4; RWEFIGS follow-up); a set in refs only as a thin line of its mean and of its mean's ratio, no band (Fig. 3(b)).
    Returns (the curve axes, the ratio axes, the ratio values drawn)."""
    ax = S.axes_cm(fig, x, top, w, h)
    rx = S.axes_cm(fig, x, top + h + 0.1, w, rh, sharex=ax)
    ax.tick_params(labelbottom=False)
    R._roc_axes(ax)
    S.fine_grid(rx)
    curves = {net: c for net in nets if (c := pair_curves(docs, net, key)) is not None}
    ref_eps, ref_rej = curves["L188"]
    start = float(np.min(ref_eps))
    vals = []
    for net in reversed(nets):
        eps, rej = curves[net]
        keep = eps >= start - 1e-9
        eps, rej = eps[keep], rej[:, keep]
        look = S.look(net, linewidth=REF_LW if net in refs else S.LW_CURVE, zorder=2.0, linestyle=CURVE_LS[net])
        common, a, b = np.intersect1d(np.round(eps, 9), np.round(ref_eps, 9), return_indices=True)
        if net in refs:
            ax.plot(eps, _curve_mean(rej.T), **look)
            r = _curve_mean(rej[:, a].T) / _curve_mean(ref_rej[:, b].T)
            rx.plot(common, r, **look)
            vals += list(r)
            continue
        _band(ax, eps, rej.T, look["color"], line=look)      # -ca (page read): the band in the curve panel too, as Fig. 5
        m, s = _band(rx, common, rej[:, a].T, look["color"], ref_at=ref_rej[:, b].T,
                     line=look)
        vals += list(m - s) + list(m + s)
    rx.tick_params(labelbottom=True)
    return ax, rx, vals


def _pair_legend(fig, nets: tuple = NETS, markers: bool = False) -> None:
    """The label sets in a row above the figure (coordinator 2026-12-11: legends in a row above); with markers each
    key also carries the set's Fig. 3(c) shape."""
    handles = [Line2D([], [], **S.look(n, linestyle=CURVE_LS[n]), linewidth=S.LW_CURVE, label=S.LEGEND[n],
                      **(_marker_key(n) if markers else {})) for n in nets]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3)


# ------------------------------------------------------------------ Fig. 4: X->bb and X->cc in the frozen features
UMAP_SET = "two_prong"
# pretraining run 1, as the gallery's (L12); HANDOFF RWCUMAP (user RW-C, 16 Dec): the four nested sets in one row
UMAP_MODELS = (("mtx-l188-s1", "L188"), ("mtx-l162-s1", "L162"), ("mtx-r42q1-s1", "R42_Q1"), ("mtx-r16q1-s1", "R16_Q1"))
# HANDOFF RWCUMAP: Fig. E5, without and with the mass regression, a row per label set
UMAP_MASS_MODELS = (("mtx-l162-s1", "L162"), ("mtx-l162mass-s1", "L162_MASS"),
                    ("mtx-r16q1-s1", "R16_Q1"), ("mtx-r16q1mass-s1", "R16_Q1_MASS"))
UMAP_SHOWN = ("bb", "cc", "qq")  # HANDOFF FIGFIX: the three decays in colour, QCD (27 classes) grey under them
UMAP_GREY = "#C8C8C8"
UMAP_DOT = 0.6                   # pt^2: 8,000 jets on a 3.5 cm panel (1.0 on the 6.6 cm panels before)


def umap_points(stem: str) -> dict:
    """The stored UMAP of a run's frozen class token for the two-prong test jets (umap_v3), with the gallery's settings
    (G.UMAP_SETTINGS; the build stops otherwise)."""
    d = json.loads((C.P.DATA / "umap_v3" / f"{UMAP_SET}_{stem}_frozen.json").read_text())
    if d.get("umap") != G.UMAP_SETTINGS:
        raise SystemExit(f"FATAL: {stem}: UMAP settings other than {G.UMAP_SETTINGS}")
    return d


def _umap_panels(fig, models: tuple, place, dot: float) -> list:
    """One square panel per (run, label set) at place(i) = (x, top, w) cm: QCD grey under X->bb, X->cc and X->qq in the
    gallery's colours (G.GROUP_COLOUR), the decays in one shuffled order so that no decay hides another; no axes. Every
    run's file holds the same jets (rows_sha256; the build stops otherwise). Returns the axes."""
    order = np.random.default_rng(0)
    axes, rows = [], set()
    for i, (stem, net) in enumerate(models):
        d = umap_points(stem)
        rows.add(d["rows_sha256"])
        x, y, g = np.array(d["x"]), np.array(d["y"]), np.array(d["group"])
        colour = np.array([G.GROUP_COLOUR[d["groups"][k]] if d["groups"][k] in UMAP_SHOWN else UMAP_GREY for k in g])
        o = order.permutation(len(x))
        grey = colour[o] == UMAP_GREY
        ax = S.axes_cm(fig, *place(i)[:2], place(i)[2], place(i)[2])
        ax.scatter(x[o][grey], y[o][grey], s=dot, c=UMAP_GREY, linewidths=0, rasterized=True)
        ax.scatter(x[o][~grey], y[o][~grey], s=dot, c=colour[o][~grey], linewidths=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#999999")
        S.title(ax, S.LEGEND[net])
        axes.append(ax)
    if len(rows) != 1:
        raise SystemExit(f"FATAL: UMAP panels of different jets ({sorted(rows)})")
    handles = [Line2D([], [], color=c, marker="o", markersize=5, linestyle="none", label=lab) for c, lab in
               [(G.GROUP_COLOUR[g], G.EMBED_NAMES[g]) for g in UMAP_SHOWN] + [(UMAP_GREY, "QCD")]]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=4)
    S.letter_panels(axes)
    return axes


def draw_fig4_umap(path: pathlib.Path) -> None:
    """Fig. C2 (coordinator 2026-12-11; HANDOFF RWCUMAP): the UMAP of the frozen class token of the four nested sets'
    models (run 1, one fit each, umap_v3) for the same test jets, in one row (_umap_panels); a picture, no numbers."""
    gap, side, top = 0.25, 0.15, 1.25
    w = (S.PRINT_W - 2 * side - 3 * gap) / 4
    fig = S.figure_cm(S.PRINT_W, top + w + 0.15)
    _umap_panels(fig, UMAP_MODELS, lambda i: (side + i * (w + gap), top, w), UMAP_DOT)
    S.save(fig, path)


def draw_figE5_umap_mass(path: pathlib.Path) -> None:
    """Fig. E5 (HANDOFF RWCUMAP): as Fig. C2 for 162 classes without (a) and with (b) the mass regression, and 17
    classes without (c) and with (d), run 1 of each, the same jets (_umap_panels); two rows of two."""
    w, gap, left, top, row = 6.6, 0.6, 0.6, 1.25, 0.75             # Fig. C2's earlier panels; row: the next titles
    fig = S.figure_cm(S.PRINT_W, top + 2 * w + row + 0.15)
    _umap_panels(fig, UMAP_MASS_MODELS, lambda i: (left + (i % 2) * (w + gap), top + (i // 2) * (w + row), w), 1.0)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: X->bb against X->cc
BBCC = "bb_vs_cc"
QCD_B = "qcd_b_vs_light"        # Fig. 3(b) (coordinator 2026-12-12: moved from Fig. C4)
QCD_BBCC = "qcd_bb_vs_cc"       # Fig. C3(c) (HANDOFF RWFIGS (3), with old C3)
CURVE_LOOK = {BBCC: (r"$X\to b\bar{b}$ vs $c\bar{c}$", r"Rejection of $X\to c\bar{c}$", r"$X\to b\bar{b}$ efficiency"),
              QCD_B: (r"QCD with $b$ vs light", "Rejection of light QCD", r"Efficiency of QCD with $b$"),
              "bbqq_vs_ccqq": (R.PAIR_TITLE["bbqq_vs_ccqq"], PAIR_YLABEL, PAIR_XLABEL),
              "bc_vs_bq_cs": (R.PAIR_TITLE["bc_vs_bq_cs"], PAIR_YLABEL, PAIR_XLABEL),
              QCD_BBCC: (r"QCD $b\bar{b}$ vs $c\bar{c}$", PAIR_YLABEL, PAIR_XLABEL)}    # RWCFIGS: C1's shared y label


def _curve_panel(fig, x: float, top: float, w: float, h: float, rh: float, docs: dict, key: str,
                 nets: tuple = NETS, ratio_label: bool = True) -> tuple:
    """One pair's rejection curves over the ratio to 188 classes (_pair_curves), with the pair's title and axis labels
    (CURVE_LOOK) and its own y ranges. Returns (the curve axes, the ratio axes)."""
    title, ylabel, xlabel = CURVE_LOOK[key]
    ax, rx, vals = _pair_curves(fig, x, top, w, h, rh, docs, key, nets=nets)
    S.title(ax, title)
    S.labels(ax, ylabel=ylabel)
    S.labels(rx, xlabel=xlabel, ylabel=PAIR_RLABEL if ratio_label else None)
    R._y_range([ax])
    R._ratio_axis([rx], vals, "log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: S.pow10(t)))
    S.clear_edge_labels(ax, low=True)            # RWD2FIGS: its lowest label clear of the ratio panel at 9 pt
    return ax, rx


def draw_fig5_bbcc(path: pathlib.Path) -> None:
    """Appendix (HANDOFF RWEFIGS 3, user RW-E: X->bb vs cc is Fig. 3(a) now): rejection of light QCD jets against the
    efficiency for QCD jets with a bottom quark over its ratio to 188 classes (_pair_curves: curves only where every
    run lets at least 20 background jets through); nested sets and random groupings; one legend above."""
    docs = R._family("pairs")
    w, h, rh, top = 7.6, 4.4, 1.9, 1.25                           # Fig. C2's earlier single panel, centred
    left = (S.PRINT_W - w) / 2 + 0.4
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + rh + 1.15)       # top: the legend's two rows, no title
    qx, _ = _curve_panel(fig, left, top, w, h, rh, docs, QCD_B)
    S.title(qx, "(a)")                     # _start_at_188 finds a panel by its letter
    _start_at_188(fig)
    qx.set_title("")                       # one panel: no letter, no title (the axis labels name the pair)
    _pair_legend(fig)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C1: the other resonant pairs
C1_PAIRS = ("bbqq_vs_ccqq", "bc_vs_bq_cs")


def draw_figC1_pairs(path: pathlib.Path) -> None:
    """HANDOFF RWFIGS (3): the pair-rejection curves not in Fig. 3 in one figure, old C3 and C4: (a) X->YY->bbqq against
    ccqq, (b) X->bc against bq, cs, (c) QCD bb against cc, each over its ratio to 188 classes as Fig. 3(a, b)
    (_curve_panel); HANDOFF RWCFIGS (user RW-C 5): the three in one row, the y labels on (a) only (one axis title for
    all three: CURVE_LOOK); one legend above."""
    docs = R._family("pairs")
    h, rh, gap, left, top = 4.4, 1.9, 0.9, 1.2, 1.9             # Fig. 3's heights; gap: the next panel's tick labels
    w = (S.PRINT_W - 0.35 - left - 2 * gap) / 3                    # the last panel's "1.00" inside the page, as Fig. 3
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + rh + 1.15)
    axes = []
    for i, key in enumerate((*C1_PAIRS, QCD_BBCC)):
        ax = _curve_panel(fig, left + i * (w + gap), top, w, h, rh, docs, key, ratio_label=i == 0)[0]
        if i:
            ax.set_ylabel("")
        axes.append(ax)
    S.letter_panels(axes)
    _start_at_188(fig, step=0.1)                                   # 0.05 ticks touch at 3.9 cm
    _pair_legend(fig)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C2: the flavor-boundary groupings
C2_NETS = ("L188", "FLAV_F1", "FLAV_F1R", "FLAV_F0", "R16_Q1")     # 188 and 17 classes for reference (R.PARTITIONS)


def draw_figC2_flavor(path: pathlib.Path) -> None:
    """Fig. C2 (coordinator 2026-12-11): X->bb against X->cc for the three flavor-boundary groupings with the 188- and 17-class models, the layout of one column of Fig. 6."""
    docs = R._family("pairs")
    w, h, rh, left, top = 7.6, 4.4, 1.9, (S.PRINT_W - 7.6) / 2 + 0.4, 1.55
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + rh + 1.15)
    ax, rx, vals = _pair_curves(fig, left, top, w, h, rh, docs, BBCC, nets=C2_NETS)
    S.labels(ax, ylabel=r"Rejection of $X\to c\bar{c}$")
    S.labels(rx, xlabel=r"$X\to b\bar{b}$ efficiency", ylabel=PAIR_RLABEL)
    R._y_range([ax])
    # blind read 1, A38: the two-run bands reach near the axis's lower end; room of half a decade below the lowest edge,
    # and as much above 1 as the extra decade takes from it, so that its label stays clear of the curve panel's 10^0
    R._ratio_axis([rx], vals + [min(v for v in vals if v > 0) / 10 ** 0.5, 10 ** 0.25], "log")
    S.clear_edge_labels(rx, low=True)          # RWD2FIGS: its lowest label clear of the first x tick at 9 pt
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: S.pow10(t)))
    S.clear_edge_labels(ax, low=True)            # RWD2FIGS: its lowest label clear of the ratio panel at 9 pt
    S.title(ax, "(a)")
    _start_at_188(fig)
    ax.set_title("")
    _pair_legend(fig, C2_NETS)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C3: the pre-registered confusion-share test
CONFUSION = C.P.DATA / "stats" / "confusion_share.json"     # experiments/EVAL/confusion_share.py (PI 2026-11-21)
CONFUSION_NET = {"17 classes": "R16_Q1", "no flavor boundary": "FLAV_F0", "b-quark boundary": "FLAV_F1",
                 "random flavor boundary": "FLAV_F1R"}      # the random partitions: "RAND"


def draw_figC3_confusion(path: pathlib.Path) -> None:
    """Fig. C3 (DECISIONS 2026-11-23, coordinator 2026-12-11): the pre-registered test's two quantities and nothing else,
    one point per 17-group grouping: the share S_g of the 188-class probe's confusion weight between resonant classes
    that the grouping keeps in different groups (exact, no bar) against its JetClass-II linear-probe accuracy, mean +-
    SD over its runs; the five random partitions one point, the mean +- SD over them in both (coordinator 2026-12-11,
    ledger 37: their runs are the five groupings). The Spearman correlation stays over all nine groupings."""
    doc = json.loads(CONFUSION.read_text())
    w, h, top = 7.6, 6.0, 1.3
    left = (S.PRINT_W - w) / 2 + 0.4
    fig = S.figure_cm(S.PRINT_W, top + h + 1.2)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fine_grid(ax)
    points = {}
    for name, g in doc["groupings"].items():
        net = CONFUSION_NET.get(name, "RAND")
        acc = [PERCENT * v for v in g["accuracy_runs"].values()]
        if net == "RAND":                         # one run each: the five groupings are the runs
            xs, ys = points.setdefault(net, ([], []))
            xs.append(PERCENT * g["share_apart"])
            ys += acc
        else:
            points[net] = (PERCENT * g["share_apart"], acc)
    if len(points.get("RAND", ([], []))[0]) != 5:
        raise SystemExit(f"FATAL: {CONFUSION.name}: not five random partitions")
    for net, (x, y) in points.items():
        _bar(ax, x, y, S.SERIES[net], marker=S.MARKERS[net], size=PT_DOT)
    nets = list(points)
    ax.set_xlabel("Confusions kept in different groups (%)", loc="center", fontsize=S.LABEL_PT5)
    ax.set_ylabel("Accuracy on the 188 classes (%)", loc="center", fontsize=S.LABEL_PT5)
    handles = [Line2D([], [], linestyle="none", marker=S.MARKERS[n], markersize=PT_DOT, color=S.SERIES[n],
                      label=S.LEGEND[n]) for n in nets]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. E1: jet mass resolution
MASS_RES = C.P.DATA / "head" / "mass_sd_boot_v5.json"      # experiments/EVAL/mass_sd_boot.py (ATLAS resolution)
MASS_MODELS = (("188 classes", "L188"), ("162 classes", "L162"), ("43 classes", "R42_Q1"), ("17 classes", "R16_Q1"),
               ("162 classes + mass", "L162_MASS"), ("17 classes + mass", "R16_Q1_MASS"))    # mass_sd_boot_v5's keys
MASS_BIN = "all|inclusive"


def _mass_ticks(names: list) -> list:
    """The x tick labels of the mass panels: the paper's names, a word pair a line (9 pt at 1.5 cm a position)."""
    return [S.LEGEND[n].replace(" classes", "\nclasses").replace(" + mass ", "\n+ mass\n") for n in names]


def draw_figE1_mass(path: pathlib.Path) -> None:
    """Fig. E1 (coordinator 2026-12-11): each model's jet-mass resolution (half the 68% range of m/m_gen over its median),
    mean +- SD over runs, each in its label set's colour, in percent; RWFFIGS 3 (rule i): (a) an MLP probe on the frozen
    features (open, all six models), (b) the mass regression output of the two networks pretrained with one (filled),
    one y axis; the soft-drop mass's resolution a dashed line in both; a legend row above. No untrained network, no
    linear probe (the text claims neither)."""
    groups = json.loads(MASS_RES.read_text())["groups"]
    h, top, left, gap, wb = 6.4, 1.45, 1.75, 0.35, 4.1       # top: the legend row above the titles
    wa = S.PRINT_W - left - 0.3 - gap - wb
    fig = S.figure_cm(S.PRINT_W, top + h + 2.3)
    ax = S.axes_cm(fig, left, top, wa, h)
    bx = S.axes_cm(fig, left + wa + gap, top, wb, h, sharey=ax)
    softdrop = {g["mlp"][MASS_BIN]["softdrop"] for g in groups.values() if "mlp" in g}
    if len(softdrop) != 1:
        raise SystemExit(f"FATAL: {MASS_RES.name}: more than one soft-drop resolution {softdrop}")
    softdrop = PERCENT * softdrop.pop()
    vals = [softdrop]
    regressed = [(name, net) for name, net in MASS_MODELS if "regressed" in groups[name]]
    for panel, kind, filled, models in ((ax, "mlp", False, MASS_MODELS), (bx, "regressed", True, regressed)):
        S.fine_grid(panel)
        panel.axhline(softdrop, color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, zorder=1.5)
        for x, (name, net) in enumerate(models):
            base = net.removesuffix("_MASS")          # a mass network in its label set's colour
            runs = [PERCENT * r for r in groups[name][kind][MASS_BIN]["runs"]]
            _bar(panel, x, runs, S.SERIES[base], filled=filled, marker=S.MARKERS[base], size=PT_DOT)
            m, sd = mean_sd(runs)
            vals += [m - sd, m + sd]
        panel.set_xlim(-0.5, len(models) - 0.5)
        panel.xaxis.set_major_locator(ticker.FixedLocator(range(len(models))))
        panel.xaxis.set_major_formatter(ticker.FixedFormatter(_mass_ticks([net for _, net in models])))
        panel.xaxis.set_minor_locator(ticker.NullLocator())
        panel.tick_params(axis="x", which="both", length=0, labelsize=S.TICK_PT5)
    bx.tick_params(axis="y", labelleft=False)
    pad = 0.08 * (max(vals) - min(vals))
    ax.set_ylim(min(vals) - pad, max(vals) + pad)
    S.title(ax, "MLP probe on the frozen features")
    S.title(bx, "Mass regression output")
    S.letter_panels([ax, bx])
    fig.text((left + (S.PRINT_W - left - 0.3) / 2) / S.PRINT_W, 0.15 / (fig.get_figheight() / S.CM), ACC_XLABEL,
             ha="center", va="bottom", fontsize=S.LABEL_PT5)
    ax.set_ylabel(r"Mass resolution $\sigma_r$ (%)", loc="center", fontsize=S.LABEL_PT5)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=PT_DOT, color=S.GREY_DARK, markerfacecolor="white",
                      label="MLP probe on the frozen features"),
               Line2D([], [], linestyle="none", marker="o", markersize=PT_DOT, color=S.GREY_DARK, label="mass regression output"),
               Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, label="soft-drop mass")]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. E2: every row of Table 4, relative change
# user 2026-12-13 (HANDOFF MASSDIFF): drawn from the committed copy of the build's CSV (v2_rev38.aux_rel_csv); where the
# build has just written its own (the checkpoint render, the tests after test_v2_generation), the two must agree
MASSDIFF_COPY = C.P.DATA / "stats" / "massdiff_rel.csv"
MASSDIFF_BUILT = C.P.REPO / "paper/journal/v2/tables/massdiff_rel.csv"
MASSDIFF_SETS = {"162 classes": "L162", "17 classes": "R16_Q1"}
MASSDIFF_LIN = 1.0           # %: the axis is linear within +-1% and logarithmic beyond (mass resolution +26%, rows <1%)


def massdiff_rows() -> list:
    """The CSV's records in Table 4's order; FATAL if the build's fresh CSV and the committed copy differ in a cell. With
    the present resonance study in (xbx_data.new) the build's own is drawn: the copy still holds the first study's rows
    until the first render's file is committed over it."""
    def data(p):
        return [ln for ln in p.read_text().splitlines() if not ln.startswith("#")]
    copy = data(MASSDIFF_COPY)
    if MASSDIFF_BUILT.exists() and data(MASSDIFF_BUILT) != copy:
        if not XD.new(C.P.DATA):
            raise SystemExit(f"FATAL: {MASSDIFF_COPY} is stale: the build's {MASSDIFF_BUILT.name} differs; copy it over")
        return list(csv.DictReader(data(MASSDIFF_BUILT)))
    return list(csv.DictReader(copy))


def _massdiff_label(row: str) -> str:
    """Table 4's row name (LaTeX) as matplotlib draws it: \\% stays only inside math."""
    parts = row.replace(r"\FtSizeESix{}", "$10^6$").split("$")
    return "$".join(s if k % 2 else s.replace(r"\%", "%") for k, s in enumerate(parts))


def draw_figE2_massdiff(path: pathlib.Path) -> None:
    """Fig. E2 (user 2026-12-13; two panels, HANDOFF FIGFIX 14 Dec): every row of Table 4 in its order, grouped by task,
    as the relative change with the mass regression in percent of the value without it, positive = better (the CSV's
    sign); (a) 162 and (b) 17 classes side by side, rows shared (named left of (a) only), one marker per row in the
    panel's colour, filled where resolved, open where not; bars the combined standard deviation of Table E2 over the
    value without (the user's rule for this figure, not a spread over runs); a zero line; the axis linear within
    +-MASSDIFF_LIN % (shaded, marked "linear") and logarithmic beyond, the same symmetric range in both panels, out
    to the decade past every bar end, ticks at the decades (+-30 labels would overlap +-10 at this width)."""
    recs = massdiff_rows()
    lines, ys, group = [], {}, None        # lines: (y, text, a group heading or not); ys: each row's y
    for r in recs:
        if r["group"] != group:
            group = r["group"]
            lines.append((len(lines), group, True))
        if (group, r["row"]) not in ys:
            ys[(group, r["row"])] = len(lines)
            lines.append((len(lines), _massdiff_label(r["row"]), False))
    y = len(lines)
    step, top, w, gap, left = 0.42, 1.25, 4.1, 0.7, 5.8      # gap: (a)'s 100 clear of (b)'s -100
    h = step * y
    fig = S.figure_cm(S.PRINT_W, top + h + 1.2)
    end = max(abs(float(r["rel_pct"])) + float(r["rel_sd_pct"]) for r in recs)
    edge = 10.0 ** math.ceil(math.log10(1.2 * end))     # FIGFIX: the decade past every bar end, symmetric
    xlim = (-edge, edge)
    axes = []
    for j, (name, net) in enumerate(MASSDIFF_SETS.items()):
        ax = S.axes_cm(fig, left + j * (w + gap), top, w, h)
        ax.set_xscale("symlog", linthresh=MASSDIFF_LIN, linscale=1.0)
        ax.axvspan(-MASSDIFF_LIN, MASSDIFF_LIN, color=S.GREY_LIGHT, alpha=0.45, linewidth=0, zorder=0.5)
        shade = 0.55 + 0.45 * np.array(matplotlib.colors.to_rgb(S.GREY_LIGHT))      # the shading over white
        ax.text(0.0, -0.45, "linear", ha="center", va="top", fontsize=S.TICK_PT5, color=S.GREY_DARK, zorder=1.6,
                bbox=dict(facecolor=shade, edgecolor="none", pad=0.6))
        ax.axvline(0.0, color=S.GREY_DARK, linewidth=S.LW_THIN, zorder=1.5)
        for r in recs:
            if r["label_set"] != name:
                continue
            x, sd, yy = float(r["rel_pct"]), float(r["rel_sd_pct"]), ys[(r["group"], r["row"])]
            ax.errorbar(x, yy, xerr=sd, fmt="none", ecolor=S.SERIES[net], elinewidth=BAR, capsize=0.0, zorder=2.5)
            ax.plot([x], [yy], linestyle="none", marker="o", markersize=PT_DOT, markeredgecolor=S.SERIES[net],
                    markeredgewidth=0.9, markerfacecolor=S.SERIES[net] if r["resolved"] == "True" else "white",
                    zorder=2.7)
        ax.set_xlim(*xlim)
        ticks = [0.0] + [s_ * 10.0 ** k for k in range(round(math.log10(edge)) + 1) for s_ in (-1, 1)]
        ax.xaxis.set_major_locator(ticker.FixedLocator(sorted(ticks)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_ylim(y - 0.5, -0.5)
        ax.yaxis.set_major_locator(ticker.NullLocator())
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        for yy, _, head in lines[1:]:
            if head:
                ax.axhline(yy - 0.5, color=S.GREY_MID, linewidth=0.5, zorder=0.6)
        ax.tick_params(axis="x", labelsize=S.TICK_PT5)
        ax.set_title(name, fontsize=S.TITLE_PT5, pad=4.0, color=S.SERIES[net])
        axes.append(ax)
    to = matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for yy, text, head in lines:
        axes[0].text((0.25 if head else 0.55) / S.PRINT_W, yy, text, transform=to, ha="left", va="center",
                     fontsize=S.TICK_PT5, style="italic" if head else "normal")
    fig.text((left + w + gap / 2) / S.PRINT_W, 0.15 * S.CM / fig.get_figheight(),
             "Change with the mass regression (%), positive is better", ha="center", va="bottom",
             fontsize=S.LABEL_PT5)
    S.letter_panels(axes)
    grey = S.GREY_DARK
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=PT_DOT, color=grey, label="significant"),
               Line2D([], [], linestyle="none", marker="o", markersize=PT_DOT, color=grey, markerfacecolor="white",
                      label="not significant")]   # RWFIGS (5): no "resolved"
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=2)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 8: JetClass class by class
JC1_RECALL = (("probe_jc1.json", "linear probe", False), ("ft_jc1_N1000000.json", "fine-tuned", True))
JC1_ARM = "R16_Q1"           # coordinator 2026-12-11: 17 against 188 classes only, as table perclass_jc1
JC1_XLABEL = "Recall, 17 minus 188 classes (points)"
JC1_TITLES = ("Linear probe (frozen)", r"Fine-tuned ($10^6$ jets)")     # RWFFIGS 2: Fig. 5(c, d), as Fig. 4's rows
JC1_OFFSET = 0.17            # rows: the probe above, fine-tuned below the class's line


def jc1_recall_change(fname: str, arm: str = JC1_ARM) -> list:
    """Per JetClass class, the runs of arm's recall less the 188-class run of the same seed, in points
    (perclass_recall/<fname>, the files of table perclass_jc1; the build stops if their classes change)."""
    doc = json.loads((C.P.DATA / "perclass_recall" / fname).read_text())
    if doc["classes"] != list(S.JC1_CLASSES):
        raise SystemExit(f"FATAL: perclass_recall/{fname}: classes {doc['classes']} are not {S.JC1_CLASSES}")
    runs = M._pooled(C.RUNS)
    ref = {_seed(m): m for m in runs["L188"]}
    rec = {m: PERCENT * np.asarray(d["recall"], float) for m, d in doc["models"].items()}
    per = np.array([rec[m] - rec[ref[_seed(m)]] for m in runs[arm]])
    return [list(per[:, c]) for c in range(len(S.JC1_CLASSES))]


def draw_fig8_jetclass(path: pathlib.Path) -> None:
    """Fig. 8 (coordinator 2026-12-11): each JetClass class's recall under the 17-class model less under the 188-class
    one, a linear probe on the frozen features (open) and fine-tuned on 10^6 jets (filled), mean +- SD over the seeds
    of the paired change; a line at zero; one legend above."""
    w, h, left, top = 7.6, 7.2, 4.6, 1.0      # centred with its class names
    fig = S.figure_cm(S.PRINT_W, top + h + 1.2)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fig_legend(fig, _recall_panel(ax), top_cm=S.LEGEND_TOP, ncol=2)
    S.save(fig, path)


def _recall_panel(ax, size: float = PT_DOT, modes: tuple = JC1_RECALL, xlabel: bool = True,
                  caps: float = 0.0) -> list:
    """Fig. 8's panel on ax: per JetClass class the paired recall change, 17 minus 188 classes, for each read-out in
    modes: linear probe (open, above the class's line) and fine-tuned (filled, below), or one read-out on the line (rule
    i, Fig. 5(c, d)); mean +- SD over seeds; a line at zero. Returns the legend keys."""
    S.fine_grid(ax)
    ax.axvline(0.0, color=S.SERIES["L188"], linewidth=S.LW_THIN, zorder=1.5)
    colour = S.SERIES[JC1_ARM]
    handles = []
    for k, (fname, name, filled) in enumerate(modes):
        for c, runs in enumerate(jc1_recall_change(fname)):
            _bar(ax, runs, c + (k - 0.5) * 2 * JC1_OFFSET * (len(modes) > 1), colour, filled=filled,
                 marker=S.MARKERS[JC1_ARM], size=size, caps=caps)
        handles.append(Line2D([], [], linestyle="none", marker=S.MARKERS[JC1_ARM], markersize=size, color=colour,
                              markerfacecolor=colour if filled else "white", label=name))
    ax.set_ylim(len(S.JC1_CLASSES) - 0.5, -0.5)
    ax.yaxis.set_major_locator(ticker.FixedLocator(range(len(S.JC1_CLASSES))))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter([S.JC1_TEX[c] for c in S.JC1_CLASSES]))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis="y", which="both", length=0, labelsize=S.TICK_PT5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    if xlabel:
        ax.set_xlabel(JC1_XLABEL, loc="center", fontsize=S.LABEL_PT5)
    return handles


# ------------------------------------------------------------------ Fig. 4: the resonance benchmark
def draw_fig7_resonance(path: pathlib.Path) -> None:
    """Signal efficiency against background efficiency (both logarithmic) of X->bb and X->bs, from the curves of
    gallery_physics._xbx_series: the classifier on the frozen features of the four nested label sets, each curve the
    mean over runs with a band of their SD (ledger 37, 1.4). Under each panel the ratio to the 188-class mean on a
    linear scale, its band each curve's SD over the 188-class mean; a thin grey line at 1% background efficiency; the
    legend in a row above (coordinator 2026-12-11)."""
    fig, grid, rgrid = S.grid_cm(1, 2, w=6.1, aspect=XBX_ASPECT, ratio=1.0, top=1.8, left=1.25, wgap=1.45,
                                 bottom=1.15)
    axes = list(grid[0])
    S.fig_legend(fig, _resonance(axes, list(rgrid[0])), top_cm=S.LEGEND_TOP, ncol=3)
    S.save(fig, path)


def _resonance(axes: list, raxes: list) -> list:
    """Fig. 7's two panels and their ratio panels on the given axes (X->bb, X->bs); returns the legend keys."""
    XR = C.P._xr()
    panels = [PH._xbx_series(XR, sig, XBX_NETS, PH.CLASSIFIER, False, False) for sig, _ in XR.SIGNALS]
    low, xs, rlo = [], [], []
    for ax, rx, series in zip(axes, raxes, panels):
        rx.set_label(RATIO_LABEL)
        curves = {}
        for key, label, style, rs in series:
            x, y, _ = C.P.xbx_curves(M, rs)
            curves[key] = (x, y * np.sqrt(x))                 # each run's signal efficiency at x
        ref_x, ref_eff = curves["L188"]
        for key, label, style, _ in reversed(series):
            x, eff = curves[key]
            look = {**style, "linewidth": S.LW_CURVE, "linestyle": CURVE_LS[key]}
            m, s = _band(ax, x, eff.T, style["color"], line={**look, "label": label})
            low.append(float(np.min(m - s)))
            xs += [float(np.min(x)), float(np.max(x))]
            common, i, j = np.intersect1d(np.round(x, 12), np.round(ref_x, 12), return_indices=True)
            r, rs_ = _band(rx, common, eff[:, i].T, style["color"], ref_at=ref_eff[:, j].T,
                           line=look)
            rlo += list(r - rs_) + list(r + rs_)
        for a in (ax, rx):
            a.axvline(1e-2, **CURVE_REFERENCE, zorder=1.5)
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
        S.labels(rx, xlabel=X_EPS_B, ylabel=PAIR_RLABEL)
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
    return [Line2D([], [], color=hs[i].get_color(), linestyle=CURVE_LS[n], linewidth=S.LW_CURVE, label=ls[i])
            for n, i in zip(XBX_NETS, order)]


# ------------------------------------------------------------------ Fig. 5: against training size
SIZE_LOWER_Y = "Label set minus\n188 classes (points)"    # ledger 36; RWD2FIGS: which minus which
SIZE_X_END = 1.5             # ledger 37, part 3: the x axis ends just past the largest training set (RWCFIGS: 1.3 ->
                             # 1.5, room for the dodged markers, SIZE_DODGE_CM)
SIZE_SETS = ("L188", "L162", "R42_Q1", "R16_Q1")     # coordinator 2026-12-11: the nested sets only
SIZE_TASKS = (("JetClass-II", "JetClass-II"), ("JetClass", "JetClass"))
SCRATCH_LS = "--"            # trained from scratch grey dashed, as in Fig. 2
SIZE_LEGEND_TOP = S.LEGEND_TOP + 0.45 * 2 + 0.6     # cm above the panels: the legend's two rows


# HANDOFF SIZEFIGS (13 Dec): fine-tuning at every JetClass-II and JetClass size, the kept sizes (10^4, 10^6) from
# e7_size_runs.csv (fixed_metrics.json, Table 3's cells) and the half-decade sizes from the rows' read-out; final only
# when every row is settled and every cell of build_ft_budget_jobs.sizes_row_cells() is read, else FATAL, unless
# MLST_SIZES_PREVIEW=1 (a draft, stamped: the search's seed-1 cells where a row is not settled)
SIZES_METRICS = C.P.DATA / "budget" / "sizes_metrics.json"
SIZES_SEARCH_METRICS = C.P.DATA / "budget" / "sizes_search_metrics.json"
SIZES_PREVIEW_ENV = "MLST_SIZES_PREVIEW"
FT_ROOT = "/data/results/ft_v2/"
FT_TASKS = {"JetClass-II": "jc2b", "JetClass": "jc1"}
ARM_NET = {"l188": "L188", "l162": "L162", "r42q1": "R42_Q1", "r16q1": "R16_Q1", "l162mass": "L162_MASS",
           "r16q1mass": "R16_Q1_MASS"}
DRAFT = "DRAFT"              # the stamp, and the gid of a draft's single-run marks


def sizes_preview() -> bool:
    return os.environ.get(SIZES_PREVIEW_ENV) == "1"


def _readout(path: pathlib.Path) -> tuple:
    """(cells {key: record}, its missing list) of a budget_metrics.py read-out, or ({}, None) if there is none; a key
    is the cell's path under /data/results/ft_v2/ (the read-out's root's name, then its own key). The new sizes' cells
    are lean (user 13 Dec 18:40): accuracy only is read."""
    if not path.exists():
        return {}, None
    doc = json.loads(path.read_text())
    return {f"{pathlib.PurePosixPath(doc['root']).name}/{k}": v for k, v in doc["cells"].items()}, doc["missing"]


def _cell_key(c: dict) -> str:
    return c["out"].removeprefix(FT_ROOT)


def _cell_net(c: dict) -> tuple:
    """(label set, run) of a cell: the pretraining run, or scratch-<seed>."""
    if not c["init"]:
        return "SCRATCH", f"scratch-s{c['s']}"
    return ARM_NET[re.sub(r"-s\d+$", "", c["init"])], f"mtx-{c['init']}"


def ft_size_runs(task: str) -> tuple:
    """({label set: {n_train: {run: accuracy (%)}}}, final): fine-tuned on task at every size (see above). Final: every
    new size's rows settled and each of their cells read; otherwise FATAL, or with MLST_SIZES_PREVIEW=1 a draft from the
    cells that exist, with the search's seed-1 cell at the best validation accuracy where a row is not settled."""
    BF, t = M._rate_builder(), FT_TASKS[task]
    out = {}
    for (tk, mode, n, net), v in size_runs().items():
        if tk == task and mode == "fine-tuned" and n in BF.SIZES_KEPT and net in (*SIZE_SETS, "SCRATCH", *E3_MASS):
            out.setdefault(net, {})[n] = dict(v)
    if ssl := ssl_runs():
        key = {"JetClass-II": "jc2", "JetClass": "jc1"}[task]
        for init, by_n in SS.ssl_ft(M, C.P.DATA)[key].items():
            for n, recs in by_n.items():
                out.setdefault(SS.SSL, {}).setdefault(n, {})[f"mtx-{init}"] = PERCENT * recs[0]["accuracy"]
        if any(set(v) != set(ssl) for v in out[SS.SSL].values()):
            raise SystemExit(f"FATAL: {task}: a size without every self-supervised run")
    rows, missing = _readout(SIZES_METRICS)
    search, _ = _readout(SIZES_SEARCH_METRICS)
    have = {**search, **rows}
    want = [c for c in BF.sizes_row_cells(with_search=True) if c["task"] == t]
    unsettled = [(n, k) for n in BF.SIZES_NEW[t] for k in ("pre", "scratch") if BF.sizes_row_rate(t, n, k) is None]
    absent = [_cell_key(c) for c in want if _cell_key(c) not in have]
    final = missing == [] and not unsettled and not absent
    if not final and not sizes_preview():
        raise SystemExit(f"FATAL: {task} fine-tuning sizes incomplete ({len(unsettled)} rows not settled, "
                         f"{len(absent)} cells not read{', no read-out' if missing is None else ''}); "
                         f"{SIZES_PREVIEW_ENV}=1 draws a draft")
    for c in want:
        if _cell_key(c) in have:
            net, run = _cell_net(c)
            out.setdefault(net, {}).setdefault(c["n"], {})[run] = PERCENT * have[_cell_key(c)]["accuracy"]
    for n, k in unsettled:            # a draft only: the search's seed-1 cell with the best validation accuracy
        for init in BF.FIXED_SEARCH_INITS[k]:
            got = [have[_cell_key(c)] for c in BF.sizes_search_cells() if c["task"] == t and c["n"] == n
                   and c["init"] == init and _cell_key(c) in have]
            if got:
                best = max(got, key=lambda r: r["early_stop"]["best_metric"])
                net, run = _cell_net({"init": init, "s": 1})
                out.setdefault(net, {}).setdefault(n, {})[run] = PERCENT * best["accuracy"]
    return out, final


def _size_nets() -> tuple:
    """Fig. 4's pretrained curves: the nested sets and, when it is shown, the self-supervised model."""
    return SIZE_SETS + ((SS.SSL,) if ssl_runs() else ())


def _single_ok(runs) -> None:
    if len(runs) < 2 and not sizes_preview():
        raise SystemExit(f"FATAL: a point of {len(runs)} run(s) outside a draft ({SIZES_PREVIEW_ENV}=1)")


def _size_curve(ax, by_n: dict, colour: str, look: dict) -> None:
    """A curve against size: the mean over runs with a band of their SD; in a draft, a size with one run is its marker
    alone (gid DRAFT), no band."""
    ns = sorted(by_n)
    one = [n for n in ns if len(by_n[n]) < 2]
    if not one:
        _band(ax, ns, [list(by_n[n].values()) for n in ns], colour, line=look)
        return
    _single_ok(by_n[one[0]])
    many = [n for n in ns if n not in one]
    if many:
        _band(ax, many, [list(by_n[n].values()) for n in many], colour)
    ax.plot(ns, [float(np.mean(list(by_n[n].values()))) for n in ns], **look)
    ax.plot(one, [float(np.mean(list(by_n[n].values()))) for n in one], linestyle="none", gid=DRAFT,
            **{k: v for k, v in look.items() if k.startswith("marker") or k == "color"})


def _draft_stamp(fig, stem: str) -> None:
    fig.text(0.5, 0.5, DRAFT, ha="center", va="center", rotation=30, fontsize=72, color="#D55E00", alpha=0.18,
             gid=DRAFT)
    print(f"DRAFT FIGURE: {stem} (seed 1 where a row is not settled; {SIZES_PREVIEW_ENV}=1)")


SIZE_YPAD = 1.0              # blind read 2, A28: pt added to the upper panels' y-label pad (2 puts Fig. C8(b)'s into (a))
# blind read 1, A35 / 2, A28: the lower panels' markers and SD bars dodged in x between sets; HANDOFF RWCFIGS (user RW-C
# 5): by SIZE_DODGE_CM in print (it was +-5% in x, about 0.06 cm, and the bars at one size overlapped)
SIZE_DODGE_CM = 0.13        # neighbours' markers (0.12 cm) apart, the outer one inside SIZE_X_END's margin


def size_dodge(rx) -> float:
    """The factor in x that moves a marker SIZE_DODGE_CM in print on rx's log x axis (its range set)."""
    lo, hi = rx.get_xlim()
    return 10 ** (SIZE_DODGE_CM * math.log10(hi / lo) / (rx.get_position().width * rx.figure.get_figwidth() / S.CM))


def _dodged_diffs(rx, runs_at: dict, net: str, filled: bool = True, j: float | None = None) -> None:
    """A label set's difference in a lower panel: at each training size {n: the runs}, the mean as its marker with an
    SD bar (_bar), dodged by SIZE_DODGE_CM in x (j; by default 162, 43, 17 classes at -1, 0, +1), joined by the means;
    open markers for the linear probe (filled False). A draft's single run is its marker alone."""
    j = SIZE_SETS.index(net) - 2 if j is None else j
    ns = sorted(runs_at)
    xs = [n * size_dodge(rx) ** j for n in ns]
    for n in ns:
        _single_ok(runs_at[n])
    means = [_bar(rx, x_, runs_at[n] if len(runs_at[n]) > 1 else runs_at[n][0], S.SERIES[net], filled=filled,
                  marker=S.MARKERS[net], size=G.MARKER + 0.5, z=2.7)[1] for x_, n in zip(xs, ns)]
    rx.plot(xs, means, color=S.SERIES[net], linewidth=S.LW_CURVE, zorder=2.5)


def _diff_band(rx, runs_at: dict, net: str) -> None:
    """A label set's difference in a lower panel (RWGFIGS 3, rule i): at each training size {n: the runs}, the mean as a
    solid line in the set's colour, as its upper curve (-ca 17 Dec), with a band of the runs' SD; no markers, no dodge.
    A set read at one size alone is its marker with an SD bar."""
    ns = sorted(runs_at)
    if len(ns) == 1:
        return _dodged_diffs(rx, runs_at, net, j=0)
    for n in ns:
        _single_ok(runs_at[n])
    _band(rx, ns, [runs_at[n] for n in ns], S.SERIES[net],
          line={"color": S.SERIES[net], "linestyle": "-", "linewidth": S.LW_CURVE, "zorder": 2.5})


def _ft_look(net: str, dashed: bool = False, open_: bool = False) -> dict:
    """A size curve's look: filled markers (fine-tuned), open with open_ (a linear probe; rule i)."""
    base = net.removesuffix("_MASS")
    return {"color": S.SERIES[base], "linestyle": "--" if dashed else "-", "linewidth": S.LW_CURVE,
            "marker": S.MARKERS[base], "markersize": (G.MARKER + 0.5) * (S.STAR_SCALE if S.MARKERS[base] == "*" else 1.0),
            "markeredgecolor": S.SERIES[base],
            "markeredgewidth": 0.9, "markerfacecolor": "white" if open_ else S.SERIES[base], "zorder": 2.6}


def draw_fig9_size(path: pathlib.Path) -> None:
    """Fig. 5 (HANDOFF SIZEFIGS): fine-tuned accuracy on JetClass-II and JetClass against the number of training jets,
    every size (ft_size_runs), the four nested sets and the network trained from scratch (grey, dashed), each the mean
    over runs with a band of their SD; under each panel each label set's difference to 188 classes, paired by seed,
    mean +- SD; one legend above both panels. No linear probes, no random grouping."""
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, top = LOWER_OF_UPPER * h, SIZE_LEGEND_TOP
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + lh + 1.0)
    axes, final = _ft_size_panels(fig, top, w, h, lh)
    S.fig_legend(fig, _ft_size_keys(), top_cm=S.LEGEND_TOP, ncol=3, handlelength=1.8, columnspacing=1.6)
    S.letter_panels(axes)
    if not final:
        _draft_stamp(fig, pathlib.Path(path).stem)
    S.save(fig, path)


def _ft_size_panels(fig, top: float, w: float, h: float, lh: float, left: float = G.SIZE_LEFT,
                    tasks: tuple = SIZE_TASKS, gap: float = G.SIZE_WGAP) -> tuple:
    """Fig. 9's two panels (JetClass-II, JetClass) with their lower panels, top cm from the figure's top; returns
    (the upper axes, final)."""
    axes, final, nets = [], True, _size_nets()
    for k, (task, title) in enumerate(tasks):
        by_net, ok = ft_size_runs(task)
        final &= ok
        ns = sorted({n for net in (*SIZE_SETS, "SCRATCH") for n in by_net[net]})     # every size drawn
        ax, rx = _size_axes(fig, left + k * (w + gap), top, w, h, lh, title,
                            (ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END), k == 0)
        axes.append(ax)
        _size_curve(ax, by_net["SCRATCH"], S.GREY_DARK, {"color": S.GREY_DARK, "linestyle": SCRATCH_LS,
                                                         "linewidth": S.LW_CURVE, "marker": "X",
                                                         "markersize": G.MARKER})
        for net in reversed(nets):
            _size_curve(ax, by_net[net], S.SERIES[net], _ft_look(net))
            if net != "L188":            # RWGFIGS 3 (rule i): a line in the set's style with its SD band, no dodge
                _diff_band(rx, paired_diffs(by_net, net), net)
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        _size_ylims(ax, rx)
    return axes, final


def _ft_size_keys() -> list:
    handles = [Line2D([], [], color=S.SERIES[n], linestyle="none", marker=S.MARKERS[n],
                      markersize=(G.MARKER + 0.5) * (S.STAR_SCALE if S.MARKERS[n] == "*" else 1.0),
                      label=S.LEGEND[n]) for n in _size_nets()]
    return handles + [Line2D([], [], color=S.GREY_DARK, linestyle=SCRATCH_LS, marker="X", markersize=G.MARKER,
                             linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"])]


# ------------------------------------------------------------------ Fig. E4: linear probes against training size
# HANDOFF SIZEFIGS (13 Dec): experiments/EVAL/probe_scaling.py, 10^2 to 10^6 jets in half decades (top and q/g also at
# their full training sets, Table 2's fits); Fig. 5's layout, two rows of two panels
PROBE_SCALING = C.P.DATA / "probe_scaling"
PROBE_TASKS = (("jc2bal", "JetClass-II, 188 classes"), ("jc1", "JetClass, 10 classes"), ("top", "Top tagging"),
               ("qg", "Quark–gluon discrimination"))
SIZE_ROW_GAP = 1.55          # cm between a row's lower panel and the next row's title: the x label and tick labels


def probe_scaling_runs(task: str, nets: tuple = SIZE_SETS) -> dict:
    """{label set: {n_train: {run: accuracy (%)}}} of the linear probes on task; FATAL if a run's file is missing, a fit
    did not converge, or the runs do not share their training sizes (nothing is dropped)."""
    runs, out, sizes = M._pooled(C.RUNS), {}, None
    for net in nets:
        for m in runs[net]:
            cells = json.loads((PROBE_SCALING / f"{m}.json").read_text())["cells"][task]
            if [n for n, c in cells.items() if not c["converged"]]:
                raise SystemExit(f"FATAL: {m} {task}: probe fits that did not converge")
            ns = sorted(int(n) for n in cells)
            if sizes is not None and ns != sizes:
                raise SystemExit(f"FATAL: {m} {task}: sizes {ns}, the other runs {sizes}")
            sizes = ns
            for n in ns:
                out.setdefault(net, {}).setdefault(n, {})[m] = PERCENT * cells[str(n)]["accuracy"]
    return out


def paired_diffs(by_net: dict, net: str, ref: str = "L188") -> dict:
    """{n_train: the runs of net less the ref run of the same pretraining seed (points)}; FATAL if a seed has no ref
    (in a draft, MLST_SIZES_PREVIEW=1, a size the ref has not reached yet is left out)."""
    out = {}
    for n, have in by_net[net].items():
        if n not in by_net[ref] and sizes_preview():
            continue
        base = {_seed(m): v for m, v in by_net[ref].get(n, {}).items()}
        if {_seed(m) for m in have} - set(base):
            raise SystemExit(f"FATAL: {net} N={n}: runs without a {ref} run of their seed")
        out[n] = [v - base[_seed(m)] for m, v in have.items()]
    return out


def _size_axes(fig, x: float, top: float, w: float, h: float, lh: float, title: str, xlim: tuple,
               lower_ylabel: bool) -> tuple:
    """A panel against the number of training jets (log x) and its lower panel, Fig. 5's form."""
    ax = S.axes_cm(fig, x, top, w, h)
    rx = S.axes_cm(fig, x, top + h + 0.1, w, lh, sharex=ax)
    rx.set_label(RATIO_LABEL)
    ax.tick_params(labelbottom=False)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    rx.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
    rx.xaxis.set_minor_formatter(ticker.NullFormatter())
    S.title(ax, title)
    S.labels(ax, ylabel="Accuracy (%)")
    ax.yaxis.labelpad += SIZE_YPAD
    S.labels(rx, G.X_JETS, SIZE_LOWER_Y if lower_ylabel else None)
    for a in (ax, rx):
        S.fine_grid(a)
    return ax, rx


def _size_ylims(ax, rx) -> None:
    """Fig. 5's y ranges: the data's above; below, the zero line inside, whole-number steps, true minus signs."""
    S.data_ylim(ax)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    S.data_ylim(rx, pad=0.12)
    lo_, hi_ = rx.get_ylim()
    span = hi_ - lo_
    rx.set_ylim(min(lo_, -0.1 * span), max(hi_, 0.1 * span))
    rx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    S.clear_edge_labels(rx, high=True)
    edge = rx.yaxis.get_major_formatter()
    rx.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, i, f=edge: f(v, i).replace("-", "\N{MINUS SIGN}")))


def draw_figE4_probe_scaling(path: pathlib.Path) -> None:
    """Fig. E4 (HANDOFF SIZEFIGS): linear-probe accuracy against the number of training jets on JetClass-II (188
    classes), JetClass, top tagging and quark-gluon discrimination, the four nested sets, mean over the pretraining
    runs with a band of their SD; under each panel each set's difference to 188 classes paired by seed as a line with an
    SD band (RWGFIGS 3, rule i); one legend above."""
    left = G.SIZE_LEFT + 0.25                       # RWD2FIGS: the lower y label's 9-pt ticks inside the page
    w = (S.PRINT_W - left - G.SIZE_WGAP - G.SIZE_RIGHT) / 2
    h = G.SIZE_ASPECT * w
    lh, top = LOWER_OF_UPPER * h, SIZE_LEGEND_TOP + 0.95
    cell = h + 0.1 + lh + SIZE_ROW_GAP
    fig = S.figure_cm(S.PRINT_W, top + 2 * cell - SIZE_ROW_GAP + 1.0)
    axes = []
    for k, (task, title) in enumerate(PROBE_TASKS):
        by_net = probe_scaling_runs(task)
        ns = sorted(by_net["L188"])
        ax, rx = _size_axes(fig, left + (k % 2) * (w + G.SIZE_WGAP), top + (k // 2) * cell, w, h, lh, title,
                            (ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END), k % 2 == 0)
        axes.append(ax)
        for net in reversed(SIZE_SETS):
            look = {"color": S.SERIES[net], "linestyle": "-", "linewidth": S.LW_CURVE, "marker": S.MARKERS[net],
                    "markersize": G.MARKER + 0.5, "markeredgecolor": S.SERIES[net], "markeredgewidth": 0.9,
                    "markerfacecolor": "white", "zorder": 2.5}
            _band(ax, ns, [list(by_net[net][n].values()) for n in ns], S.SERIES[net], line=look)
            if net != "L188":
                _diff_band(rx, paired_diffs(by_net, net), net)       # RWGFIGS 3 (rule i), as Fig. 4
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        _size_ylims(ax, rx)
    handles = [Line2D([], [], color=S.SERIES[n], linestyle="-", linewidth=S.LW_CURVE, marker=S.MARKERS[n],
                      markersize=G.MARKER + 0.5, markerfacecolor="white", label=S.LEGEND[n]) for n in SIZE_SETS]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=4, handlelength=1.8, columnspacing=1.6, title=ROWS_HEADING,
                 title_fontproperties={"weight": "bold", "size": S.LEGEND_PT5})
    _heading(fig, SIZE_LEGEND_TOP - 0.1, "Linear probe on the frozen network, trained on labeled jets of")
    for a in fig.axes:
        if a.get_xlabel() == G.X_JETS:
            a.xaxis.label.set_text("Number of labeled jets")
    S.letter_panels(axes)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. E3: with and without the mass regression
E3_MASS = ("L162_MASS", "R16_Q1_MASS")
E3_ROWS = ("fine-tuned", "linear probe")
E3_LOWER_Y = "With minus\nwithout (points)"
PROBE_OF = {"JetClass-II": "jc2bal", "JetClass": "jc1"}       # the probe-scaling task of a fine-tuning task


def ft_test_jets(task: str) -> int:
    """The test jets of every fine-tuned cell of task (the rows' read-out: one number, FATAL otherwise; the kept sizes'
    cells, budget/fixed_metrics.json, have the same)."""
    BF, t = M._rate_builder(), FT_TASKS[task]
    rows, _ = _readout(SIZES_METRICS)
    got = {rows[_cell_key(c)]["n_jets"] for c in BF.sizes_row_cells() if c["task"] == t and _cell_key(c) in rows}
    if len(got) != 1:
        raise SystemExit(f"FATAL: {task}: fine-tuned cells tested on {sorted(got)} jets, not one test set")
    return got.pop()


def probe_test_jets(task: str) -> int:
    """The test jets of the probes' binomial term, as the build's (v2_sizes._probe_sides)."""
    if task == "jc2bal":
        return json.loads((VS.JC2BAL / "manifest.json").read_text())["outputs"]["test.parquet"]["rows"]
    return VS.JC1_PROBE_TEST


E3_E2_N = 1_000_000          # the size of Table E2's rows (massdiff_rel.csv): their paired test-jet bootstrap, rule L3
E3_E2_KEY = {("fine-tuned", "JetClass-II"): "FtJcTwo", ("fine-tuned", "JetClass"): "FtJcOne",
             ("linear probe", "JetClass-II"): "LpJcTwo", ("linear probe", "JetClass"): "LpJcOne"}


def mass_tests(by_net: dict, net: str, n_test: int, e2_key: str) -> dict:
    """HANDOFF E3LOWER (as Table E2): {n_train: (delta, sigma)} of net with the mass regression less net without, the
    mean of the runs with less the mean of those without, in points. At E3_E2_N, Table E2's own delta and sigma (row
    e2_key of massdiff_rows: the stored paired bootstrap; FATAL if its delta is not this one); at every other size,
    where no paired bootstrap is stored, the build's unpaired substitute (v2_sizes.side, test: each side's run
    variance plus its binomial term on n_test jets; DECISIONS SC-2)."""
    def recs(runs):
        return {m: {"accuracy": v / PERCENT} for m, v in runs.items()}
    out = {n: VS.test(VS.side(recs(by_net[f"{net}_MASS"][n]), n_test), VS.side(recs(by_net[net][n]), n_test))
           for n in sorted(by_net[net])}
    name = {v: k for k, v in MASSDIFF_SETS.items()}[net]
    row = next(r for r in massdiff_rows() if r["key"] == e2_key and r["label_set"] == name)
    if abs(float(row["delta"]) - out[E3_E2_N][0]) > 1e-3:
        raise SystemExit(f"FATAL: {e2_key} {name}: Table E2's delta {row['delta']}, the runs' {out[E3_E2_N][0]:.4f}")
    out[E3_E2_N] = (float(row["delta"]), float(row["sigma"]))
    return out


def _test_band(rx, tests: dict, net: str) -> None:
    """A lower panel's tests (mass_tests; RWGFIGS, rule i): delta at each training size as a solid line in the set's
    colour with a band of the build's test sigma (TEST_BARS of tests/test_v2_error_bars.py); no markers, no dodge."""
    ns = list(tests)                                  # mass_tests' sizes, in order
    lo = [tests[n][0] - tests[n][1] for n in tests]
    hi = [tests[n][0] + tests[n][1] for n in tests]
    rx.fill_between(ns, y1=lo, y2=hi, color=S.SERIES[net], alpha=L.BAND, linewidth=0, zorder=1.0)
    rx.plot(ns, [tests[n][0] for n in tests], color=S.SERIES[net], linestyle="-", linewidth=S.LW_CURVE, zorder=2.4)


def draw_figE3_mass_size(path: pathlib.Path) -> None:
    """Fig. E3 (HANDOFF SIZEFIGS): JetClass-II and JetClass accuracy against the number of training jets for 162 and
    17 classes without (solid) and with the mass regression (dashed, the same colour, as Fig. B1), fine-tuned
    (ft_size_runs) above, the linear probe (probe_scaling) below, mean over the three runs without and the two with;
    under each panel the build's test of with less without (mass_tests, HANDOFF E3LOWER: difference of the means,
    combined SD, Table E2's at 10^6) as a solid line with a band of that sigma (_test_band; RWGFIGS, rule i: no markers,
    no dodge); RWFFIGS 4: the linear-probe rows' markers open, the fine-tuned rows' filled."""
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, top = LOWER_OF_UPPER * h, SIZE_LEGEND_TOP
    cell = h + 0.1 + lh + SIZE_ROW_GAP
    fig = S.figure_cm(S.PRINT_W, top + 2 * cell - SIZE_ROW_GAP + 1.0)
    axes, final = [], True
    nets = ("L162", "R16_Q1")
    for r, mode in enumerate(E3_ROWS):
        for k, (task, name) in enumerate(SIZE_TASKS):
            if mode == "fine-tuned":
                by_net, ok = ft_size_runs(task)
                final &= ok
                n_test = ft_test_jets(task)
            else:
                by_net = probe_scaling_runs(PROBE_OF[task], nets + E3_MASS)
                n_test = probe_test_jets(PROBE_OF[task])
            ns = sorted({n for net in nets + E3_MASS for n in by_net[net]})               # every size drawn
            ax, rx = _size_axes(fig, G.SIZE_LEFT + k * (w + G.SIZE_WGAP), top + r * cell, w, h, lh,
                                f"{name}, {mode}", (ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END), False)
            if k == 0:
                S.labels(rx, None, E3_LOWER_Y)
            axes.append(ax)
            for net in nets:
                for m, dashed in ((net, False), (f"{net}_MASS", True)):
                    _size_curve(ax, by_net[m], S.SERIES[net], _ft_look(m, dashed, open_=mode == "linear probe"))
                _test_band(rx, mass_tests(by_net, net, n_test, E3_E2_KEY[(mode, task)]), net)   # rule i
            rx.axhline(0.0, color=S.GREY_DARK, linewidth=S.LW_THIN, zorder=2.0)
            _size_ylims(ax, rx)
    handles = [Line2D([], [], color=S.SERIES[n], linestyle="-", linewidth=S.LW_CURVE, marker=S.MARKERS[n],
                      markersize=G.MARKER + 0.5, label=S.LEGEND[n]) for n in nets]
    handles += [Line2D([], [], color=S.GREY_DARK, linestyle="-", linewidth=S.LW_CURVE, label="without mass target"),
                Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, label="with mass target")]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=4, handlelength=1.8, columnspacing=1.6, title=ROWS_HEADING,
                 title_fontproperties={"weight": "bold", "size": S.LEGEND_PT5})
    for a in fig.axes:
        if a.get_xlabel() == G.X_JETS:
            a.xaxis.label.set_text("Number of labeled jets")
    S.letter_panels(axes)
    if not final:
        _draft_stamp(fig, pathlib.Path(path).stem)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C8: top and quark/gluon against training size
BENCH_TASKS = (("top", "Top tagging"), ("qg", "Quark–gluon discrimination"))
BENCH_SHIFT = 0.25           # cm from the gap to the left margin: the lower axis labels are decimals ("−0.5")
BENCH_LOWER_STEP = 0.25      # the lower panels' tick step: three or four labels over their half-point range
BENCH_LOWER = 1.0            # the lower panel as tall as the upper (Fig. 5: LOWER_OF_UPPER): three overlapping bands


def bench_runs(key: str, n: int, net: str) -> dict:
    """{run: fine-tuned accuracy (%)} of a label set, or {seed: ...} trained from scratch, on n training jets: Table
    1's source (G._ft_value, G._scratch_value: mlst_results._ft and summary_scratch, as tab:size reads them)."""
    if net == "SCRATCH":
        return {str(i): PERCENT * v for i, v in enumerate(G._scratch_value(key, n, key, "accuracy"))}
    value = G._ft_value(key, n, key, "accuracy")
    return {m: PERCENT * value(m) for m in M._pooled(C.RUNS)[net]}


def bench_diff(key: str, n: int, net: str) -> list:
    """The runs of a nested set's accuracy less the 188-class run of the same pretraining seed, in points."""
    a, b = bench_runs(key, n, net), {_seed(m): v for m, v in bench_runs(key, n, "L188").items()}
    if {_seed(m) for m in a} != set(b):
        raise SystemExit(f"FATAL: {key} N={n}: the seeds of {net} and the 188-class model differ")
    return [v - b[_seed(m)] for m, v in a.items()]


def draw_figC8_benchmarks_size(path: pathlib.Path) -> None:
    """Fig. C8 (coordinator 2026-12-12): fine-tuned accuracy on top tagging and quark-gluon discrimination against the
    number of training jets, 10^3 to 10^5 with one fixed schedule (the full training sets, fine-tuned with ParT's
    recipe, are in tab:size only), the layout of Fig. 5 (draw_fig9_size): the four nested sets and the network trained
    from scratch (grey, dashed), mean +- SD over the seeds; under each panel the nested sets' difference to 188 classes
    paired by seed, as markers with SD bars dodged by BENCH_DODGE in x and joined by their means (blind read 1, A35)."""
    per = G.I["per"]
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, top = BENCH_LOWER * h, SIZE_LEGEND_TOP
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + lh + 1.0)
    axes = []
    for k, (key, title) in enumerate(BENCH_TASKS):
        ns = sorted({n for init, by_n in per[key].items() if init != M.SCRATCH for n in by_n} - {M.FULL_N[key]})
        x = G.SIZE_LEFT + BENCH_SHIFT + k * (w + G.SIZE_WGAP - BENCH_SHIFT)
        ax = S.axes_cm(fig, x, top, w, h)
        rx = S.axes_cm(fig, x, top + h + 0.1, w, lh, sharex=ax)
        rx.set_label(RATIO_LABEL)
        ax.tick_params(labelbottom=False)
        axes.append(ax)
        ax.set_xscale("log")
        ax.set_xlim(ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END)
        rx.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
        rx.xaxis.set_minor_formatter(ticker.NullFormatter())
        S.title(ax, title)
        S.labels(ax, ylabel="Accuracy (%)")
        ax.yaxis.labelpad += SIZE_YPAD
        S.labels(rx, G.X_JETS, SIZE_LOWER_Y if k == 0 else None)
        for a in (ax, rx):
            S.fine_grid(a)
        _band(ax, ns, [list(bench_runs(key, n, "SCRATCH").values()) for n in ns], S.GREY_DARK,
              line={"color": S.GREY_DARK, "linestyle": SCRATCH_LS, "linewidth": S.LW_CURVE, "marker": "X",
                    "markersize": G.MARKER})
        for net in reversed(SIZE_SETS):
            look = {"color": S.SERIES[net], "linestyle": "-", "linewidth": S.LW_CURVE, "marker": S.MARKERS[net],
                    "markersize": G.MARKER + 0.5, "markeredgecolor": S.SERIES[net], "markeredgewidth": 0.9,
                    "markerfacecolor": S.SERIES[net], "zorder": 2.6}
            _band(ax, ns, [list(bench_runs(key, n, net).values()) for n in ns], S.SERIES[net], line=look)
            if net != "L188":            # A35: markers with SD bars, dodged, joined by their means; no bands
                _dodged_diffs(rx, {n: bench_diff(key, n, net) for n in ns}, net)
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        S.data_ylim(ax)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        S.clear_edge_labels(ax, high=True)      # blind read 2, A28: no label at the top, where the y label ends
        S.data_ylim(rx, pad=0.12)
        lo_, hi_ = rx.get_ylim()
        span = hi_ - lo_
        rx.set_ylim(min(lo_, -0.1 * span), max(hi_, 0.1 * span))
        rx.yaxis.set_major_locator(ticker.MultipleLocator(BENCH_LOWER_STEP))
        S.clear_edge_labels(rx, high=True)
        edge = rx.yaxis.get_major_formatter()
        rx.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, i, f=edge: f(v, i).replace("-", "\N{MINUS SIGN}")))
    handles = [Line2D([], [], color=S.SERIES[n], linestyle="none", marker=S.MARKERS[n], markersize=G.MARKER + 0.5,
                      label=S.LEGEND[n]) for n in SIZE_SETS]
    handles += [Line2D([], [], color=S.GREY_DARK, linestyle=SCRATCH_LS, marker="X", markersize=G.MARKER,
                       linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"])]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3, handlelength=1.8, columnspacing=1.6)
    S.letter_panels(axes)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C2
LAST = 10                 # the checkpoint is the best of the last ten epochs (Methods)
CKPT = C.P.DATA / "ckpt_identity" / "identity.json"


def chosen_epochs() -> dict:
    """{run: the 0-based epoch of its checkpoint}, from the build's record of the checkpoint each run is evaluated at,
    each the epoch of the highest validation accuracy among the last LAST (the build stops otherwise)."""
    runs = json.loads(CKPT.read_text())["runs"]
    third = [m for net in BOUND_NETS for m in flavor_third(net)]
    if third:
        runs |= json.loads(CKPT.with_name("identity_flavor3.json").read_text())["runs"]
    docs = M._load(C.P.DATA / "compute")
    out = {}
    if any(m not in runs for m in third):
        raise SystemExit(f"FATAL: no checkpoint record of {third}")
    for m, r in runs.items():
        e = int(re.search(r"epoch-(\d+)", r["best70"]).group(1))
        if m in docs:
            va = [x["val_acc"] for x in docs[m]["epochs"]]
            if e != max(range(len(va) - LAST, len(va)), key=lambda k: va[k]):
                raise SystemExit(f"FATAL: {m}: checkpoint epoch {e} is not the best of the last {LAST}")
        out[m] = e
    return out


def draw_figB1_validation(path: pathlib.Path) -> None:
    """The old VAL (gallery_labelset._draw_val's form and data, compute/) for Table 2's pretrained rows: each model's
    validation accuracy (%) on its own label set against the pretraining epoch, the mean over runs and a band of their
    SD; the last ten epochs shaded (the checkpoint is the best of them, chosen_epochs checks it); the legend in a row
    above, the y range the data's (coordinator 2026-12-11; ledger 37, 1.7 and part 3: no per-run ticks)."""
    chosen_epochs()                     # the build's checkpoints are the best of the last ten epochs
    docs, runs = M._load(C.P.DATA / "compute"), M._pooled(C.RUNS)
    runs = {**runs, **{net: [*runs[net], *flavor_third(net)] for net in BOUND_NETS}}
    w, left, top = 11.0, 2.4, 2.2             # top: the legend's four rows (RWGFIGS 6: no empty band)
    h = 0.7 * w
    fig = S.figure_cm(S.PRINT_W, top + h + 1.25)
    ax = S.axes_cm(fig, left, top, w, h)
    S.fine_grid(ax)
    low, high = [], []
    flav = tuple(net for net, *_ in BOUND_SETS)
    for row in SUMMARY_ROWS + flav:     # HANDOFF RWD2FIGS: every pretraining run, the flavor-boundary ones too
        have = PERCENT * np.array([[e["val_acc"] for e in docs[m]["epochs"]] for m in runs[row]
                                   if m in docs and "val_acc" in docs[m]["epochs"][0]])
        if len(have) != len(runs[row]):
            raise C.Absent(f"validation accuracy per epoch for {len(have)} of the {len(runs[row])} runs of {row}")
        x = np.arange(1, have.shape[1] + 1)
        base = row[:-len("_MASS")] if row.endswith("_MASS") else row     # A36: + mass regression dashed, same colour
        if row in flav:                       # Fig. 3's colours (names()), their curve line styles
            look = {"color": S.SERIES[row], "linestyle": CURVE_LS[row], "linewidth": S.LW_CURVE, "label": S.LEGEND[row]}
        else:
            look = {**S.look(base), "linestyle": "--" if base != row else "-", "linewidth": S.LW_CURVE,
                    "label": S.LEGEND[row]}
        m, s = _band(ax, x, have.T, look["color"], line=look)
        low.append(float(np.min(m - s)))
        high.append(float(np.max(m + s)))
    n_ep = len(next(iter(docs.values()))["epochs"])
    ax.axvspan(n_ep - LAST + 0.5, n_ep + 0.5, color=S.GREY_LIGHT, alpha=0.5, linewidth=0, zorder=0.6)
    ax.set_xlim(0, n_ep + 1)
    lo, hi = min(low), max(high)
    pad = 0.04 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Pretraining epoch", fontsize=S.LABEL_PT5)             # HANDOFF RWCFIGS: Figs 2-5's sizes at scale 1
    ax.set_ylabel("Validation accuracy on the pretraining labels (%)", fontsize=S.LABEL_PT5)
    handles = ax.get_legend_handles_labels()[0][:len(SUMMARY_ROWS) + len(flav)]
    handles.insert(len(SUMMARY_ROWS), Patch(facecolor=S.GREY_LIGHT, alpha=0.5, linewidth=0, label=f"last {LAST} epochs"))
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3, columnspacing=1.0, handlelength=1.8)
    S.save(fig, path)


# ------------------------------------------------------------------ HANDOFF RWDFIGS (user RW-D, 16 Dec): the five figures
# Journal rules (MLST): 15 cm, vector, every letter at least 9 pt at print size, symbols as well as colour, legible in
# greyscale; stored results only (names(): 9 pt and a marker shape per label set in every paper figure).


def _rows(ax, labels: list, ys: list, rules: list = ()) -> None:
    """A dot plot's rows: labels at ys (top to bottom), no y ticks, thin rules between rows at the y in rules."""
    ax.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
    ax.yaxis.set_major_locator(ticker.FixedLocator(ys))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter(labels))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis="y", which="both", length=0)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, which="major", color=S.GREY_LIGHT, linewidth=0.5)
    ax.set_axisbelow(True)
    for y in rules:
        ax.axhline(y, color=S.GREY_MID, linewidth=0.5, zorder=0.6)


def _log_ticks(ax, lo: float, hi: float, steps=(1, 2, 5)) -> None:
    """A log x axis from lo to hi, labelled at steps x 10^k in plain numbers (thousands with a comma)."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [m * 10 ** k for k in range(-1, 5) for m in steps if lo <= m * 10 ** k <= hi]
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: f"{t:,.0f}" if t >= 1 else f"{t:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


# Fig. 2: when do the rankings disagree? Three aligned dot plots, rows the label sets, the random grouping apart.
RANK_Y = (0.0, 1.0, 2.0, 3.0, 4.4)
RANK_DIVIDER = 3.7
RANK_ROWS = {"L188": "188 classes", "L162": "162 classes", "R42_Q1": "43 classes", "R16_Q1": "17 classes",
             "RAND": "17 classes (random)"}      # RW-E (b): the paper's names
ROWS_HEADING = "Pretraining"        # over the row names of Figs. 2 and 5 and the legend of Fig. 4
RANK_SSL_Y, RANK_SSL_DIVIDER = 5.8, 5.1       # the self-supervised model's row, when it is shown
RANK_DOT, RANK_CAP = 5.0, 1.6
BIG_LABEL = "Background rejection at 90% signal efficiency"
BETTER = "higher is better"
RANK_COLS = ((None, "Accuracy, 188 classes", f"Accuracy (%)\n{BETTER}"),          # RWGFIGS 2: (column key, heading, x label)
             (BBCC, r"$X\to b\bar b$ against $X\to c\bar c$", f"{BIG_LABEL}\n{BETTER}, logarithmic scale"),
             (QCD_B, r"QCD, $b$ against light", f"{BIG_LABEL}\n{BETTER}, logarithmic scale"))
# (macro word, name, filled): one row of panels per readout (user 21 Dec)
EFF_MODES = (("Lp", "Linear probe", False), ("Attn", "Attentive probe", False), ("Ft", "Fine-tuned", True))
EFF_MACRO = {"L188": "Full", "L162": "Res", "R42_Q1": "Mid", "R16_Q1": "Coarse", "RAND": "Rand", "SCRATCH": "Scratch",
             SS.SSL: "Ssl"}
NUMBERS_BUILT = C.P.REPO / "paper/journal/v2/tables/numbers.tex"     # the build's macros, where it has just run


def built_macros() -> dict:
    """{macro: value} of the build's numbers.tex where the build has just written it (the checkpoint render, the
    tests after the generation); {} otherwise (as MASSDIFF_BUILT)."""
    if not NUMBERS_BUILT.exists():
        return {}
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}", NUMBERS_BUILT.read_text()))


def big_rejections() -> dict:
    """{(mode, pair): {label set: each run's rejection}} on the large pair samples (v2_readouts.big_sets); FATAL unless
    each mean +- SD is the build's macro and prints as the cell of the table tab:bigrejection."""
    import v2_readouts as RO
    ssl, out = ssl_runs(), {}
    built, table = {**RO.big_pairs(C.P.DATA, ssl), **built_macros()}, RO.big_table(C.P.DATA, ssl)
    word = {"Lp": "Lin"}
    for mode, *_ in EFF_MODES:
        w = word.get(mode, mode)
        for p, pair in RO.BIG_PAIRS:
            sets = RO.big_sets(C.P.DATA, pair, w, ssl)
            for net, a in EFF_MACRO.items():
                if a not in sets:
                    continue
                v = sets[a]["rejection"]
                m, sd = mean_sd(v)
                if RO.raw(m, sd) != built[f"VBig{w}{p}{a}"] or RO.big_cell(m, sd) not in table:
                    raise SystemExit(f"FATAL: Fig. 2 {mode} {pair} {net}: {m:.4f} +- {sd:.4f}, the build's "
                                     f"{built[f'VBig{w}{p}{a}']}")
                out.setdefault((mode, pair), {})[net] = v
    return out


def rank_values() -> dict:
    """{(mode, column): {label set: runs (%)}} for Fig. 2's grid: the accuracy on the 188 JetClass-II classes at 10^6
    jets (accuracy_runs: Table 2, the attentive probe's own test accuracy; checked against the build's VLpJcTwo*,
    VReadAttnAcc* and VFtJcTwo* where it has just run) and the background rejection at 90% signal efficiency of the
    188-way scores for X->bb vs cc and QCD with b vs light on the large samples (big_rejections: the table
    tab:bigrejection); the fine-tuned mode with the networks trained from scratch (SCRATCH)."""
    acc, built = dict(accuracy_runs("JetClass-II")), built_macros()
    attn, runs_of = SS.attn_accuracy(C.P.DATA), M._pooled(C.RUNS)
    acc["attn"] = {net: [PERCENT * attn[m] for m in runs_of[net]] for net in NETS}
    ssl = ssl_runs()
    ft = SS.ssl_ft(M, C.P.DATA)["jc2"] if ssl else {}
    out = big_rejections()
    for mode, key, w in (("Lp", "probe", "LpJcTwo"), ("Attn", "attn", "ReadAttnAcc"), ("Ft", "ft", "FtJcTwo")):
        out[(mode, None)] = dict(acc[key])
        if mode == "Ft":
            out[(mode, None)]["SCRATCH"] = acc["scratch"]
        if ssl and mode != "Lp":
            out[(mode, None)][SS.SSL] = [PERCENT * (attn[m] if mode == "Attn" else
                                                    ft[m.removeprefix("mtx-")][1_000_000][0]["accuracy"]) for m in ssl]
        for net, runs in out[(mode, None)].items():
            want = built.get(f"VSslAcc{mode}" if net == SS.SSL else f"V{w}{EFF_MACRO[net]}")
            if want is not None and f"{np.mean(runs):.1f}" != want:
                raise SystemExit(f"FATAL: Fig. 2 {mode} {net}: {np.mean(runs):.1f}, the build's {want}")
    return out


def _rows_heading(fig, left: float, top: float) -> None:
    """ROWS_HEADING over the row names that end left cm from the figure's left edge, its top edge top cm from the top."""
    W, H = fig.get_figwidth() / S.CM, fig.get_figheight() / S.CM
    fig.text((left - 0.12) / W, 1 - top / H, ROWS_HEADING, ha="right", va="top", fontsize=S.LABEL_PT5, fontweight="bold")


def _mode_grid(fig, left: float, top: float, w: float, unit: float, gap_c: float, gap_r: float, cols: tuple,
               vals: dict) -> list:
    """One row of panels per test (EFF_MODES), one column per (key, heading, x label) of cols, x shared within a
    column (RWFFIGS, rule i): the linear probe on the class token and the attentive probe on the particle tokens of the
    frozen networks (open), then fine-tuned on 10^6 jets (filled) with the networks trained from scratch as a dashed
    line and band; rows as NETS, unit cm apart, names on the left column; every panel named after its test, the quantity
    of a column in its heading; mean +- SD over runs of vals[(mode, key)]. The self-supervised model, when it is shown,
    is one more row of the tests that measure it, so not of the linear probe on the class token, which it does not
    train. Returns the axes, top row first."""
    grid, ssl, H = [], bool(ssl_runs()), fig.get_figheight() / S.CM
    marker, y0 = {**CURVE_MARKERS, SS.SSL: SSL_MARKER}, top
    for r, (mode, name, filled) in enumerate(EFF_MODES):
        own = ssl and mode != "Lp"
        nets, ys = (NETS + (SS.SSL,), RANK_Y + (RANK_SSL_Y,)) if own else (NETS, RANK_Y)
        row, h = [], unit * (ys[-1] + 1.2)
        for c, (key, *_) in enumerate(cols):
            ax = S.axes_cm(fig, left + c * (w + gap_c), y0, w, h,
                           **({"sharex": grid[0][c]} if r else {}), **({"sharey": row[0]} if c else {}))
            _rows(ax, [{**RANK_ROWS, SS.SSL: SS.SSL_LABEL}[n] for n in nets], ys)
            for y in (RANK_DIVIDER, RANK_SSL_DIVIDER)[:1 + own]:
                ax.axhline(y, color="0.45", linewidth=0.7, linestyle=":", zorder=0.6)
            for y, net in zip(ys, nets):
                _bar(ax, vals[(mode, key)][net], y, S.SERIES[net], filled=filled, marker=marker[net],
                     caps=RANK_CAP, size=RANK_DOT * (0.9 if marker[net] == "D" else 1.0))
            if mode == "Ft":
                _hband(ax, vals[(mode, key)]["SCRATCH"], S.GREY_DARK, vertical=True)
            if c:
                ax.tick_params(axis="y", labelleft=False)
            S.title(ax, name)
            if r < len(EFF_MODES) - 1:         # x shared: the numbers under the last row only, clear of the letters
                ax.tick_params(axis="x", labelbottom=False)
            row.append(ax)
        grid.append(row)
        y0 += h + gap_r
    for ax, (_, heading, _) in zip(grid[0], cols):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 1 - (top - 0.95) / H, heading, ha="center", va="top", fontsize=S.LABEL_PT5,
                 fontweight="bold")
    _rows_heading(fig, left, top - 0.95)
    for c, (key, *_) in enumerate(cols):        # x shared within a column: every mean +- SD and the scratch band
        ends = [m + k * sd for mode, *_ in EFF_MODES for v in vals[(mode, key)].values()
                for m, sd in [mean_sd(v)] for k in (-1, 1)]
        if key:                                  # a rejection: a log scale
            pad = (max(ends) / min(ends)) ** 0.08
            lo, hi = min(ends) / pad, max(ends) * pad
            _log_ticks(grid[0][c], lo, hi, steps=(1, 2, 5) if hi / lo < 12 else (1, 3))      # labels apart at 9 pt
            continue
        pad = 0.08 * (max(ends) - min(ends))
        grid[0][c].set_xlim(min(ends) - pad, max(ends) + pad)
        grid[0][c].xaxis.set_major_locator(ticker.MaxNLocator(4, steps=[1, 2, 4, 10]))
        grid[0][c].xaxis.set_minor_locator(ticker.NullLocator())
    S.letter_panels([ax for row in grid for ax in row])
    c = 0                                     # one x label under each run of columns that share it
    while c < len(cols):
        e = c
        while e + 1 < len(cols) and cols[e + 1][2] == cols[c][2]:
            e += 1
        x0, x1 = grid[-1][c].get_position().x0, grid[-1][e].get_position().x1
        fig.text((x0 + x1) / 2, 1 - (y0 - gap_r + 0.6) / H, cols[c][2], ha="center", va="top", fontsize=S.LABEL_PT5)
        c = e + 1
    return grid


def draw_fig2_rankings(path: pathlib.Path) -> None:
    """User 21 Dec: three rows, one per read-out (_mode_grid), x three columns: (a, d, g) accuracy on the 188 JetClass-II
    classes (Tables 2 and C3), (b, e, h) X->bb vs cc and (c, f, i) QCD with b vs light, background rejection at 90%
    signal efficiency of the 188-way scores on the large samples (tab:bigrejection), log scales; the linear and the
    attentive probe (open), fine-tuned on 10^6 jets (filled) with trained from scratch; one x label per column under the
    bottom row, (b) and (c)'s shared."""
    left, w, gap_c, gap_r, top, unit = 3.3, 3.62, 0.3, 0.75, 1.9, 0.45      # top: the key and the columns' headings
    ys = [RANK_SSL_Y if ssl_runs() and mode != "Lp" else RANK_Y[-1] for mode, *_ in EFF_MODES]
    fig = S.figure_cm(S.PRINT_W, top + sum(unit * (y + 1.2) + gap_r for y in ys) - gap_r + 1.5)
    _mode_grid(fig, left, top, w, unit, gap_c, gap_r, RANK_COLS, rank_values())
    S.fig_legend(fig, [Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE,
                              label=S.LEGEND["SCRATCH"] + " (g\N{EN DASH}i)")], top_cm=S.LEGEND_TOP, ncol=1,
                 handlelength=1.8)
    S.save(fig, path)


# Fig. 3 (user RW-E): X->bb against X->cc for every pretraining label set, as Fig. 5(a, b): (a) the nested label sets
# and the random groupings, (b) the flavor-boundary groupings with 188 and 17 classes as thin references
# (label set, its name, colour, marker): not the random groupings' orange diamond of Fig. 2
# named after what happens to the four-quark decays; colours at least 14 (OKLab x 100) from every set of the paper
BOUND_SETS = (("FLAV_F0", "four-quark decays in one label", "#444444", "o"),
              ("FLAV_F1R", "four-quark decays split at random", "#C2479A", "^"),
              ("FLAV_F1", r"four-quark decays split by $b$ quarks", "#0090D0", "s"))
BOUND_NETS = tuple(net for net, *_ in BOUND_SETS)
BOUND_REFS = ("L188", "R16_Q1")       # (b)'s references, thin, their means only
REF_LW = 1.1                          # pt: a reference line


# user 22 Dec: the curves of the 188-class scores on the large pair samples, one folder a readout (EVAL/large_pair_curves.py)
BIG_CURVES = {"linear": "large_linear", "attentive": "large_attentive", "fine-tuned": "large_ft"}


def big_curves(readout: str) -> dict:
    """{run: its curves} of the 188-class scores of one readout on the large pair samples; FATAL until the folder is
    complete, or when a run's rejection at 90% efficiency is not the one of figure 2 and the table tab:bigrejection."""
    d = C.P.DATA / "curves_v2" / BIG_CURVES[readout]
    if not (d / "DONE").exists():
        raise SystemExit(f"FATAL: {d.name}: no DONE")
    docs, have = M._load(d), json.loads((C.P.DATA / "large_pairs/rejection.json").read_text())
    for net, name in zip(NETS + BOUND_NETS, ("188", "162", "43", "17", "random", "flavf0", "flavf1r", "flavf1")):
        x = have[BBCC][readout]["0.9"]["sets"].get(name)
        if x is None:
            raise SystemExit(f"FATAL: large_pairs/rejection.json: no {name}")
        got = [c[1][int(np.argmin(np.abs(c[0] - 0.9)))] for m in [*R._models(docs, net, BBCC), *flavor_third(net)]
               for c in [M.V4.roc_series(docs[m], BBCC)]]
        if len(got) != x["runs"] or not np.allclose(got, x["rejection"], rtol=0.02):      # one jet at the threshold: under 1%
            raise SystemExit(f"FATAL: {d.name} {net}: rejections {got} at 90% efficiency, the table's {x['rejection']}")
    return docs


NESTED_TITLE = "Pretrained with the nested label sets or the random groupings"
BOUND_TITLE = "Pretrained with the flavor-boundary groupings of the four-quark decays (17 classes)"


def draw_fig3_boundary(path: pathlib.Path) -> None:
    """Fig. 3 (user 29 Dec): the 188-class scores on the large pair samples, as in Fig. 2 and the table tab:bigrejection:
    columns the linear probe on the class token and the fine-tuned networks, (a, b) the nested label sets and the random
    groupings, (c, d) the flavor-boundary groupings with 188 and 17 classes as thin references (_boundary)."""
    tests = (("Linear probe", big_curves("linear")), ("Fine-tuned", big_curves("fine-tuned")))
    _boundary(path, [(NESTED_TITLE, tests, NETS, ()), (BOUND_TITLE, tests, BOUND_NETS + BOUND_REFS, BOUND_REFS)])


def draw_figC_boundary_attentive(path: pathlib.Path) -> None:
    """Appendix (29 Dec): Fig. 3 for the attentive probe on the particle tokens of the frozen networks."""
    docs = big_curves("attentive")
    _boundary(path, [(None, (("Nested label sets, random groupings", docs, NETS, ()),
                             ("Four-quark decays treated differently", docs, BOUND_NETS + BOUND_REFS, BOUND_REFS)), NETS + BOUND_NETS, ())])


def _boundary(path: pathlib.Path, rows: list) -> None:
    """Rejection of X->cc against X->bb efficiency, each curve the mean over runs with an SD band, over its ratio to 188
    classes (_pair_curves: only where every run lets at least MIN_BKG background jets through); a set in refs a thin line
    of its mean. rows: (heading or None, two panels (title, curves[, nets, refs]), the row's nets, its refs); every row
    its heading, its own legend and two panels; one y range and one ratio range for all."""
    w, h, rh, gap, left = 6.1, 3.9, 1.7, 1.25, 1.2
    head, leg, foot = 0.42, 0.95, 1.15                  # cm: a heading, a 9-pt legend's two rows, the x labels
    tops, y = [], 0.12
    leg_of = lambda nets: leg + 0.42 * (BOUND_NETS[0] in nets)       # noqa: E731 - the flavor boundaries' long names: three rows
    for heading, _, nets, _ in rows:
        y += head * bool(heading)
        tops.append(y)
        y += leg_of(nets) + 0.6 + h + 0.1 + rh + foot + 0.25
    fig = S.figure_cm(S.PRINT_W, y - 0.25)
    axes, raxes, vals = [], [], [10 ** 0.25]                        # room above 1: its label clear of the curve panel
    for (heading, panels, nets, refs), top in zip(rows, tops):
        if heading:
            _heading(fig, top - head, heading)
        for k, (title, docs, *own) in enumerate(panels):
            n, f = own or (nets, refs)
            ax, rx, v = _pair_curves(fig, left + k * (w + gap), top + leg_of(nets) + 0.6, w, h, rh, docs, BBCC, nets=n,
                                      refs=f)
            S.title(ax, title)
            S.labels(ax, ylabel=None if k else r"Rejection of $X\to c\bar{c}$")
            S.labels(rx, xlabel=r"$X\to b\bar{b}$ efficiency", ylabel=None if k else PAIR_RLABEL)
            axes, raxes, vals = axes + [ax], raxes + [rx], vals + v
        keys = [Line2D([], [], **S.look(n, linestyle=CURVE_LS[n]), linewidth=REF_LW if n in refs else S.LW_CURVE,
                       label=S.LEGEND[n] + (" (reference)" if n in refs else "")) for n in nets]
        if len(nets) > len(NETS) and not refs:           # both families: the flavor boundaries in the last column
            keys.insert(len(NETS), Line2D([], [], linestyle="none", label=" "))
        S.fig_legend(fig, keys, top_cm=top, ncol=2 if refs else 3, columnspacing=1.4, handlelength=2.0)
    R._y_range(axes)
    R._ratio_axis(raxes, vals, "log")
    for a in axes:
        a.set_ylim(bottom=0.5)                          # the lowest label, a rejection of 1, clear of the ratio panel
        a.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: S.pow10(t)))
    S.letter_panels(axes)
    _start_at_188(fig)
    for a in axes + raxes:               # RWHFIGS (user RW-H): 90% signal efficiency, as Fig. 5's 1% guide
        a.axvline(0.9, **CURVE_REFERENCE, zorder=1.5)
    S.save(fig, path)


# Fig. 4: what changes after fine-tuning? Fig. 9's panels.
FIG4_TASKS = (("JetClass-II", "JetClass-II, 188 classes"), ("JetClass", "JetClass, 10 classes"))
FIG4_HEADING = "Fine-tuned, or trained from scratch, on labeled jets of"


def draw_fig4_finetune(path: pathlib.Path) -> None:
    """HANDOFF RWDFIGS 4, RWGFIGS 3: Fig. 9's fine-tuned accuracy on JetClass-II and JetClass against the number of
    training jets with the difference to 188 classes of the same seed below (_ft_size_panels: lines with SD bands, rule
    i); the heavy-flavor panels moved to Fig. 2 (RWGFIGS 2)."""
    left = gap = G.SIZE_LEFT + 0.25                 # the lower y labels' 9-pt ticks: inside the page and the gap
    w = (S.PRINT_W - left - gap - G.SIZE_RIGHT) / 2
    h = G.SIZE_ASPECT * w
    head = SIZE_LEGEND_TOP + 0.25                   # the heading's top, under the legend with its title
    lh, top = 0.5 * h, head + 1.0                   # RW-D: compact difference panels
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + lh + 1.15)
    axes, final = _ft_size_panels(fig, top, w, h, lh, left, FIG4_TASKS, gap)
    _heading(fig, head, FIG4_HEADING, (left + w + gap / 2) / S.PRINT_W)
    for ax in axes:
        S.clear_edge_labels(ax, low=True)          # the lowest label clear of the lower panel
    for a in fig.axes:
        for ln in a.lines:                         # 162 classes dashed over 188, whose curve it follows
            if ln.get_color() == S.SERIES["L162"] and len(ln.get_xdata()) > 2:
                ln.set(linestyle="--", zorder=2.8)
        if a.get_label() == RATIO_LABEL:           # the self-supervised model has no label set
            S.labels(a, ylabel=SIZE_LOWER_Y.replace("Label set", "Model"))
            for ln in a.lines:                     # the shapes of the upper panel: two of the colours are alike
                if len(ln.get_xdata()) > 2:
                    ln.set(marker=next(S.MARKERS[n] for n in _size_nets() if S.SERIES[n] == ln.get_color()),
                           markersize=G.MARKER)
        if a.get_xlabel() == G.X_JETS:
            a.xaxis.label.set_text("Number of labeled jets")
    S.letter_panels(axes)
    keys = _ft_size_keys()
    for key, net in zip(keys, _size_nets()):       # each key as its curve
        key.set(linestyle="--" if net == "L162" else "-", linewidth=S.LW_CURVE)
    S.fig_legend(fig, keys, top_cm=S.LEGEND_TOP, ncol=3, handlelength=2.6, columnspacing=1.6, title=ROWS_HEADING,
                 title_fontproperties={"weight": "bold", "size": S.LEGEND_PT5})
    if not final:
        _draft_stamp(fig, pathlib.Path(path).stem)
    S.save(fig, path)


# Fig. 5: which effects transfer? The resonance benchmark at its working point; Fig. 8's JetClass recall change.
RES_SIGNALS = (("xbb", r"$X\to b\bar b$"), ("xbs", r"$X\to bs$"))
RES_TESTS = (("class", "class token"), ("mean", "mean particle token"))
RES_XLABEL = f"Signal efficiency at 1% background efficiency (%), {BETTER}"
RECALL_HEADING = "Share of the jets of each JetClass class identified correctly (recall)"
RECALL_XLABEL = "Recall after pretraining with 17 classes minus that with 188 classes (points)\n" + BETTER


def resonance_values() -> dict:
    """{(token, signal): {label set: runs (%)}}: signal efficiency at 1% background efficiency on the frozen networks, the
    classifier on the class token (the table's) and the linear probe on the mean particle token (v2_readouts.meantoken_eff),
    the only one of the two that measures the self-supervised model."""
    import v2_readouts as RO
    XR, mem, out = C.P._xr(), RO.members(M, C.RUNS), {}
    for sig, _ in RES_SIGNALS:
        out["class", sig] = {n: [PERCENT * r["eps_s_at_star"] for r in PH._xbx_runs(XR, sig, n, PH.CLASSIFIER)]
                             for n in NETS}
        out["mean", sig] = dict(RO.meantoken_eff(C.P.DATA, mem, sig))
        if ssl := ssl_runs():
            out["mean", sig][SS.SSL] = SS.resonance(C.P.DATA, ssl, sig)
    return out


def draw_fig5_transfer(path: pathlib.Path) -> None:
    """User 29 Dec: (a-d) signal efficiency at 1% background efficiency of X->bb and X->bs, one row of panels per token of
    the frozen network, so that a mean-token result never shares a panel with a class-token one (resonance_values);
    (e, f) Fig. 8's recall change per JetClass class, 17 minus 188 classes of the same seed, linear probe (open) and
    fine-tuned (filled), a line at zero (_recall_panel). Mean +- SD over runs; one heading per dataset."""
    left, gap, unit, head = 3.3, 0.4, 0.42, 0.45
    w = (S.PRINT_W - left - 0.3 - gap) / 2
    vals = resonance_values()
    rows = []
    for tok, _ in RES_TESTS:
        own = SS.SSL in vals[tok, "xbb"]
        rows.append((NETS + (SS.SSL,), RANK_Y + (RANK_SSL_Y,)) if own else (NETS, RANK_Y))
    hs, foot, key = [unit * (ys[-1] + 1.2) for _, ys in rows], 1.05, 0.5      # cm: a row's numbers and x label, a legend row
    y_rec = 0.12 + head + sum(0.6 + h + foot for h in hs) + 0.3
    h_rec = 4.6
    fig = S.figure_cm(S.PRINT_W, y_rec + head + key + 0.6 + h_rec + 1.5)
    H, mid = fig.get_figheight() / S.CM, (left + w + gap / 2) / S.PRINT_W
    marker = {**CURVE_MARKERS, SS.SSL: SSL_MARKER}
    _heading(fig, 0.12, "Resonance against QCD, frozen network", mid)
    _rows_heading(fig, left, 0.12 + head + 0.12)
    axes, top = [], 0.12 + head + 0.6
    for (tok, token), (nets, ys), h in zip(RES_TESTS, rows, hs):
        row = []
        for k, (sig, name) in enumerate(RES_SIGNALS):
            ax = S.axes_cm(fig, left + k * (w + gap), top, w, h, **({"sharex": row[0]} if row else {}))
            _rows(ax, [{**RANK_ROWS, SS.SSL: SS.SSL_LABEL}[n] for n in nets], ys)
            for y in (RANK_DIVIDER, RANK_SSL_DIVIDER)[:len(nets) - len(NETS) + 1]:
                ax.axhline(y, color="0.45", linewidth=0.7, linestyle=":", zorder=0.6)
            for y, net in zip(ys, nets):
                _bar(ax, vals[tok, sig][net], y, S.SERIES[net], filled=False, marker=marker[net], caps=RANK_CAP,
                     size=RANK_DOT * (0.9 if marker[net] == "D" else 1.0))
            ax.tick_params(axis="y", labelleft=not k)
            S.title(ax, f"{name}, {token}")
            row.append(ax)
        # one range a test: the models are compared within a panel, not across the two classifiers
        ends = [m + j * sd for sig, _ in RES_SIGNALS for r in vals[tok, sig].values() for m, sd in [mean_sd(r)] for j in (-1, 1)]
        pad = 0.08 * (max(ends) - min(ends))
        row[0].set_xlim(min(ends) - pad, max(ends) + pad)
        row[0].xaxis.set_major_locator(ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
        row[0].xaxis.set_minor_locator(ticker.NullLocator())
        fig.text(mid, 1 - (top + h + 0.5) / H, RES_XLABEL, ha="center", va="top", fontsize=S.LABEL_PT5)
        axes += row
        top += h + foot + 0.6
    _heading(fig, y_rec, RECALL_HEADING, mid)
    S.fig_legend(fig, [Line2D([], [], color=S.SERIES["L188"], linewidth=S.LW_THIN, label="188 classes (reference)"),
                       *(Line2D([], [], linestyle="none", marker=S.MARKERS[JC1_ARM], markersize=RANK_DOT, color=S.SERIES[JC1_ARM],
                                markerfacecolor=S.SERIES[JC1_ARM] if filled else "white", label=f"17 classes, {test}")
                         for test, filled in (("linear probe", False), ("fine-tuned", True)))], top_cm=y_rec + head - 0.05, ncol=3)
    cxs = []
    for k, (mode, title) in enumerate(zip(JC1_RECALL, ("Linear probe", "Fine-tuned"))):    # rule i: one test a panel
        cx = S.axes_cm(fig, left + k * (w + gap), y_rec + head + key + 0.6, w, h_rec,
                       **({"sharex": cxs[0], "sharey": cxs[0]} if cxs else {}))
        _recall_panel(cx, size=RANK_DOT, modes=(mode,), xlabel=False, caps=RANK_CAP)
        S.title(cx, title)
        if k:
            cx.tick_params(axis="y", labelleft=False)
        cxs.append(cx)
    fig.text(mid, 1 - (y_rec + head + key + 0.6 + h_rec + 0.6) / H, RECALL_XLABEL, ha="center", va="top",
             fontsize=S.LABEL_PT5)
    S.letter_panels(axes + cxs)
    S.save(fig, path)


# ================================================================== the five main figures (user 1 Jan 2027)
# Six models in every figure, in one order, with one color, marker and line style each. A readout of a model with
# generator matching is None until all three of its runs are pulled (gen_third): its row or key then says "awaited".
BASE = "BASE"                     # the network without pretraining: untrained when frozen, trained from scratch when fine-tuned
SIX = ("L188", "L188_GEN", "R16_Q1", "R16_Q1_GEN", SS.SSL, BASE)
GEN_ARMS = tuple(GEN.RUNS)
V2_SERIES.update({"L188_GEN": "#A36FD0", "R16_Q1_GEN": "#3FB68B"})      # a lighter purple and a lighter green; CIEDE2000 at
V2_MARKERS.update({"L188_GEN": "P", "R16_Q1_GEN": ">"})                  # least 18 from each other model, color-blind vision included
CURVE_LS.update({"L188_GEN": "--", "R16_Q1_GEN": "-.", SS.SSL: (0, (5, 1.2, 1, 1.2)), BASE: (0, (3, 1.6))})
AWAITED_INK = "#808080"
ROW_NAMES = {"L188": "188 classes", "L188_GEN": GEN.NAMES["L188_GEN"], "R16_Q1": "17 classes", "R16_Q1_GEN": GEN.NAMES["R16_Q1_GEN"],
             SS.SSL: SS.SSL_LABEL}
BASE_NAMES = {"frozen": "untrained network", "ft": "trained from scratch"}
SIX_Y = (0.0, 1.0, 2.0, 3.0, 4.0, 5.2)      # the last name may take two lines
SIX_LEFT = 4.05                   # cm: the row names
SIX_DOT = 5.2


def _members() -> dict:
    import v2_readouts as RO
    return RO.members(M, C.RUNS)


def six_values(readout: str) -> dict:
    """{model of SIX: its runs' values, or None while they are awaited} of one readout (the keys of gen_third.READOUTS that
    are numbers: attn, jc2, jc1, charm_frozen, charm_ft, angle, xbs, mass)."""
    import v2_readouts as RO
    data, mem, ssl = C.P.DATA, _members(), ssl_runs()
    out = {a: GEN.runs_of(data, a, readout) for a in GEN_ARMS}
    if readout == "attn":
        acc = SS.attn_accuracy(data)
        out |= {n: [PERCENT * acc[m] for m in runs] for n, runs in
                (("L188", mem["L188"]), ("R16_Q1", mem["R16_Q1"]), (SS.SSL, ssl), (BASE, M.INIT_BN_MODELS))}
    elif readout in ("jc2", "jc1"):
        v = accuracy_runs({"jc2": "JetClass-II", "jc1": "JetClass"}[readout])
        cells = SS.ssl_ft(M, data)[readout]
        out |= {"L188": v["ft"]["L188"], "R16_Q1": v["ft"]["R16_Q1"], BASE: v["scratch"],
                SS.SSL: [PERCENT * cells[m.removeprefix("mtx-")][ACC_N][0]["accuracy"] for m in ssl]}
    elif readout in GEN.CHARM:
        sets = RO.big_sets(data, BBCC, {"charm_frozen": "Attn", "charm_ft": "Ft"}[readout], ssl)
        names = {"L188": "Full", "R16_Q1": "Coarse", SS.SSL: "Ssl", BASE: "Init" if readout == "charm_frozen" else "Scratch"}
        out |= {n: sets[a]["rejection"] for n, a in names.items()}
    elif readout == "angle":
        sets = json.loads((data / "bb_angle/summary.json").read_text())["pooled"]["sets"]
        out |= {n: [PERCENT * x for x in sets[a]["accuracy"]] for n, a in (("L188", "188"), ("R16_Q1", "17"), (SS.SSL, "ssl"), (BASE, "untrained"))}
    elif readout in ("xbb", "xbs"):
        eff = RO.meantoken_eff(data, mem, readout)
        docs = [json.loads((XD.path(data, "meantoken/xbx") / readout / f"init-s{k}.json").read_text()) for k in (1, 2, 3)]
        out |= {"L188": eff["L188"], "R16_Q1": eff["R16_Q1"], SS.SSL: SS.resonance(data, ssl, readout),
                BASE: [PERCENT * d["signals"][readout]["linear"]["eps_s_at_star"] for d in docs]}
    elif readout == "mass":
        runs = {"L188": mem["L188"], "R16_Q1": mem["R16_Q1"], SS.SSL: ssl, BASE: [f"init-s{k}" for k in (1, 2, 3)]}
        out |= {n: mass_runs(r) for n, r in runs.items()}
    else:
        raise SystemExit(f"FATAL: six_values: no readout {readout}")
    return {n: out[n] for n in SIX}


MASS_SPAN = (16, 24)              # %: the axis of the jet-mass panel until its first file is pulled
MASS_DIR = "mass_meantoken"       # experiments/EVAL: the jet mass from the mean particle token, one file a run


def mass_runs(runs: list) -> list | None:
    """The runs' jet-mass resolution (%) from the mean particle token, None until every one of them is pulled."""
    ps = [C.P.DATA / MASS_DIR / f"{m}.json" for m in runs]
    if not all(p.exists() for p in ps):
        return None
    return [PERCENT * json.loads(p.read_text())["estimators"]["mlp"]["all"]["inclusive"]["resolution"] for p in ps]


def soft_drop_resolution() -> float | None:
    """The resolution (%) of the measured soft-drop mass on the same test jets, or None until a file is pulled."""
    got = {round(json.loads(p.read_text())["estimators"]["groomed"]["all"]["inclusive"]["resolution"], 9)
           for p in sorted((C.P.DATA / MASS_DIR).glob("*.json"))}
    if len(got) > 1:
        raise SystemExit(f"FATAL: {MASS_DIR}: {len(got)} values of the soft-drop mass, so the runs' test jets differ")
    return PERCENT * got.pop() if got else None


def _awaited(ax, y: float) -> None:
    """The word in place of a marker whose runs are not finished."""
    ax.text(0.5, y, GEN.AWAITED, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=MAIN_PT, style="italic",
            color=AWAITED_INK)


def _six_look(net: str) -> tuple:
    """(color, marker) of a model."""
    return (S.GREY_DARK, "X") if net == BASE else (S.SERIES[net], S.MARKERS[net])


def _six_name(net: str, base: str) -> str:
    """A model's name; base: the last model's, a key of BASE_NAMES or, where a figure shows both tests, its own words."""
    return BASE_NAMES.get(base, base) if net == BASE else ROW_NAMES[net]


def _six_panel(fig, x: float, top: float, w: float, unit: float, vals: dict, filled: bool, title: str, xlabel: str,
               base: str, labels: bool = True, log: bool = False, lines: tuple = (), span: tuple = (0, 1), **kw):
    """One readout of the six models: a row each, its mean over the runs with their SD, open on the frozen network and
    filled after fine-tuning; "awaited" where the runs are not finished, once in the middle of a panel without any (its axis
    then runs over span). lines: [(value, style)] of a reference."""
    ax = S.axes_cm(fig, x, top, w, unit * (SIX_Y[-1] + 1.2), **kw)
    _rows(ax, [_six_name(n, base) for n in SIX], SIX_Y)
    have = [v for v in vals.values() if v is not None]
    ends = [m + k * s for v in have for m, s in [mean_sd(v)] for k in (-1, 1)] + [v for v, _ in lines]
    if ends and log:
        pad = (max(ends) / min(ends)) ** 0.1
        _log_ticks(ax, min(ends) / pad, max(ends) * pad, steps=(1,))
    elif ends:
        pad = 0.1 * (max(ends) - min(ends))
        ax.set_xlim(min(ends) - pad, max(ends) + pad)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    else:
        ax.set_xlim(*span)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        _awaited(ax, (SIX_Y[0] + SIX_Y[-1]) / 2)
    for y, net in zip(SIX_Y, SIX):
        colour, marker = _six_look(net)
        if vals[net] is None:
            if have:
                _awaited(ax, y)
        else:
            _bar(ax, vals[net], y, colour, filled=filled, marker=marker, caps=RANK_CAP, size=SIX_DOT)
    for v, style in lines:
        ax.axvline(v, zorder=1.0, linewidth=0.9, **style)
    if not labels:
        ax.tick_params(axis="y", labelleft=False)
    S.title(ax, title)
    ax.set_xlabel(xlabel, fontsize=S.LABEL_PT5)
    return ax


def _six_keys(awaited: dict, filled: bool = True, lines: bool = True, markers: bool = True, base: str = "ft", nets: tuple = SIX) -> list:
    """Legend keys of the six models, each with its line style and marker; awaited: {model: the words after its name}."""
    out = []
    for net in nets:
        colour, marker = _six_look(net)
        name = _six_name(net, base)
        out.append(Line2D([], [], color=colour, linestyle=CURVE_LS[net] if lines else "none", linewidth=S.LW_CURVE,
                          label=name + (f" ({awaited[net]})" if net in awaited else ""),
                          **(dict(marker=marker, markersize=(G.MARKER + 0.8) * (S.STAR_SCALE if marker == "*" else 1.0),
                                  markerfacecolor=colour if filled else "white", markeredgecolor=colour) if markers else {})))
    return out


def _grey_awaited(legend) -> None:
    for t in legend.get_texts():
        if t.get_text().endswith(f"({GEN.AWAITED})"):
            t.set(style="italic", color=AWAITED_INK)


def _span_heading(fig, axes: tuple, top: float, text: str) -> None:
    """A bold heading centred over the panels axes, its top edge top cm from the figure's top."""
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    _heading(fig, top, text, (x0 + x1) / 2)


# ------------------------------------------------------------------ Fig. 1: what each objective asks about one jet
OBJ_JET = "X_bb"
OBJ_HIDDEN, OBJ_SEED = 0.4, 3            # the share of the particles hidden in the masked row (the objective's own)


def _jet_disc(ax, x: float, y: float, r: float, jet: dict, size: float, hidden=()) -> None:
    """A jet's particles in the disc of the jet radius: a dot each, its area growing with the square root of pT; those
    in hidden are empty circles."""
    disc = matplotlib.patches.Circle((x, y), r, facecolor="#F6F6F6", edgecolor="#BBBBBB", linewidth=0.7, zorder=0)
    ax.add_patch(disc)
    px, py, pt = (np.asarray(jet[c], float) for c in ("x", "y", "pt"))
    sc, hide = r / FIG1_DR, np.isin(np.arange(len(pt)), list(hidden))
    area = size * np.sqrt(pt / jet["jet_pt"]) + 0.035 * size
    for which, kw in ((~hide, dict(color=FIG1_PARTICLE, linewidths=0)),
                      (hide, dict(facecolor="white", edgecolor="#666666", linewidths=0.6))):
        o = np.flatnonzero(which)[np.argsort(pt[which])]
        ax.scatter(x + sc * px[o], y + sc * py[o], s=area[o], zorder=2, **kw).set_clip_path(disc)


def draw_fig_objectives(path: pathlib.Path) -> None:
    """One simulated X->bb jet, large, and beside it a row for each pretraining objective: its name, its question and the
    answer for this jet, drawn where it is not a word (the generated quarks; the hidden particles)."""
    jet = json.loads(FIG1_JETS_JSON.read_text())[OBJ_JET]
    n = len(jet["pt"])
    hidden = np.random.default_rng(OBJ_SEED).permutation(n)[:round(OBJ_HIDDEN * n)]
    rows = (("188 classes", "Which of 188 decays and\nquark flavors is it?", r"$X\to b\bar b$", 1.0),
            ("17 classes", "Which of 17 decays is it, if\nquark flavor does not count?", "$X\\to$ two quarks\nor gluons", 1.0),
            ("generator matching", "Which generated particles\nbelong to this jet?", "record", 2.05),
            ("self-supervised", "What are the hidden\nparticles of this jet?", "masked", 2.05),
            ("mass target", "What mass did the jet have\nbefore the detector?", r"$m_\mathrm{gen}$", 1.0))
    head, W = 0.62, S.PRINT_W
    H = head + sum(h for *_, h in rows) + 0.08
    fig = S.figure_cm(W, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    R0, x0, xn, xq, xa = 2.0, 2.05, 4.55, 7.95, 13.35
    txt = dict(fontsize=MAIN_PT, va="center", color="black")
    yj = (H - head) / 2
    _jet_disc(ax, x0, yj, R0, jet, 60.0)
    top = H - head / 2
    ax.text(x0, top, "One simulated jet", ha="center", fontweight="bold", **txt)
    for x, name, ha in ((xn, "Objective", "left"), (xq, "Question", "left"), (xa, "Answer for this jet", "center")):
        ax.text(x, top, name, ha=ha, fontweight="bold", **txt)
    y = H - head
    for name, question, answer, h in rows:
        ax.plot([xn, W - 0.05], [y, y], color=S.GREY_MID, linewidth=0.5, zorder=0.5)
        mid = y - h / 2
        ax.text(xn, mid, name, ha="left", **txt)
        ax.text(xq, mid, question, ha="left", linespacing=1.15, **txt)
        r = 0.92
        if answer == "record":
            disc = matplotlib.patches.Circle((xa, mid), r, facecolor="#F6F6F6", edgecolor="#BBBBBB", linewidth=0.7, zorder=0)
            ax.add_patch(disc)
            for q in jet["products"]:
                qx, qy = xa + r / FIG1_DR * q["x"], mid + r / FIG1_DR * q["y"]
                ax.scatter([qx], [qy], s=16, color="black", linewidths=0, zorder=2)
                ax.text(qx, qy + 0.27, r"$b$" if q["pid"] > 0 else r"$\bar b$", ha="center", **txt)
        elif answer == "masked":
            _jet_disc(ax, xa, mid, r, jet, 30.0, hidden)
        else:
            ax.text(xa, mid, answer, ha="center", linespacing=1.15, **txt)
        y -= h
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 2: recognizing the decay
def draw_fig_accuracy(path: pathlib.Path) -> None:
    """Top, points at the largest labeled samples: (a) JetClass-II, attentive probe on the frozen network, (b) JetClass-II
    and (c) JetClass, fine-tuned. Below, fine-tuned accuracy against the number of labeled jets, (d) JetClass-II and
    (e) JetClass, over the difference to the 188-class model of the same seed."""
    unit, gap, top = 0.46, 0.4, 1.15
    w = (S.PRINT_W - SIX_LEFT - 2 * gap - 0.25) / 3
    hp = unit * (SIX_Y[-1] + 1.2)
    y_leg = top + hp + 1.15                       # the curves' legend, three rows
    cw, ch, cl, cg, lh = 5.55, 3.6, 1.6, 1.95, 1.75
    ctop = y_leg + 1.95
    fig = S.figure_cm(S.PRINT_W, ctop + ch + 0.1 + lh + 1.05)
    panels = (("attn", False, "frozen", "Accuracy (%)"), ("jc2", True, "fine-tuned", "Accuracy (%)"), ("jc1", True, "fine-tuned", "Accuracy (%)"))
    axes = [_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, six_values(key), filled, title, xl,
                       "untrained (a) or\ntrained from scratch (b, c)", labels=not k) for k, (key, filled, title, xl) in enumerate(panels)]
    _rows_heading(fig, SIX_LEFT, 0.1)
    _span_heading(fig, (axes[0], axes[1]), 0.1, "JetClass-II, 188 classes")
    _span_heading(fig, (axes[2],), 0.1, "JetClass, 10 classes")
    partial, curves = {}, []
    for k, (task, key, title) in enumerate((("JetClass-II", "jc2", "JetClass-II, fine-tuned"), ("JetClass", "jc1", "JetClass, fine-tuned"))):
        by_net = six_sizes(task, key)
        ns = sorted({n for v in by_net.values() for n in (v or {})})
        ax, rx = _size_axes(fig, cl + k * (cw + cg), ctop, cw, ch, lh, title, (ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END), False)
        S.labels(rx, "Number of labeled jets", "Difference to\n188 classes")
        for net in reversed(SIX):
            if by_net[net] is None or len(by_net[net]) < len(ns):
                partial[net] = GEN.AWAITED if by_net[net] is None else f"fewer jets {GEN.AWAITED}"
            if by_net[net] is None:
                continue
            colour, marker = _six_look(net)
            look = {"color": colour, "linestyle": CURVE_LS[net], "linewidth": S.LW_CURVE, "marker": marker, "markeredgecolor": colour,
                    "markersize": (G.MARKER + 0.5) * (S.STAR_SCALE if marker == "*" else 1.0), "markerfacecolor": colour, "zorder": 2.6}
            _size_curve(ax, by_net[net], colour, look)
            if net != "L188":
                diffs = paired_diffs(by_net, net)
                at = sorted(diffs)
                _band(rx, at, [diffs[n] for n in at], colour, line=look)
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        _size_ylims(ax, rx)
        S.clear_edge_labels(ax, low=True)
        curves.append(ax)
    _grey_awaited(S.fig_legend(fig, _six_keys(partial), top_cm=y_leg, ncol=2, handlelength=2.6, columnspacing=2.5))
    S.letter_panels(axes + curves)
    S.save(fig, path)


def six_sizes(task: str, key: str) -> dict:
    """{model of SIX: {labeled jets: {run: fine-tuned accuracy (%)}}, or None while awaited}: the sizes each model has."""
    by_net, final = ft_size_runs(task)
    if not final:
        raise SystemExit(f"FATAL: {task}: fine-tuning sizes of the label sets incomplete")
    out = {"L188": by_net["L188"], "R16_Q1": by_net["R16_Q1"], SS.SSL: by_net.get(SS.SSL), BASE: by_net["SCRATCH"]}
    for a in GEN_ARMS:
        got = {n: cells for n in sorted(by_net["L188"]) if (cells := GEN.fine_tuned(C.P.DATA, a, key, n)) is not None}
        out[a] = {n: {m: PERCENT * c["accuracy"] for m, c in zip(GEN.RUNS[a], cells)} for n, cells in got.items()} or None
    return {n: out[n] for n in SIX}


# ------------------------------------------------------------------ Fig. 3: bottom from charm
def six_curves(readout: str) -> dict:
    """{model of SIX: (bottom efficiency, the runs' charm rejection), or None while awaited} on the large samples."""
    docs, mem = big_curves(readout), _members()
    runs = {"L188": mem["L188"], "R16_Q1": mem["R16_Q1"], SS.SSL: ssl_runs(),
            BASE: M.INIT_BN_MODELS if readout == "attentive" else list(M.FT_SCRATCH_MODELS)}
    if readout == "fine-tuned":
        runs[BASE] = R._models(docs, "SCRATCH", BBCC)
    for a in GEN_ARMS:
        ps = GEN.runs_of(C.P.DATA, a, "curves_frozen" if readout == "attentive" else "curves_ft")
        runs[a] = None if ps is None else [p.stem for p in ps]
    out = {}
    for net in SIX:
        if runs[net] is None:
            out[net] = None
            continue
        if missing := [m for m in runs[net] if m not in docs]:
            raise SystemExit(f"FATAL: {readout} curves: none of {missing}")
        out[net] = _runs_curve([M.V4.roc_series(docs[m], BBCC) for m in runs[net]])
    return out


def _six_curve_panel(fig, x: float, top: float, w: float, h: float, rh: float, curves: dict) -> tuple:
    """Rejection against efficiency, a line for each model with its SD band, over the ratio to the 188-class mean."""
    ax = S.axes_cm(fig, x, top, w, h)
    rx = S.axes_cm(fig, x, top + h + 0.1, w, rh, sharex=ax)
    ax.tick_params(labelbottom=False)
    R._roc_axes(ax)
    S.fine_grid(rx)
    ref_eps, ref_rej = curves["L188"]
    start, vals = float(np.min(ref_eps)), []
    for net in reversed(SIX):
        if curves[net] is None:
            continue
        colour, _ = _six_look(net)
        look = {"color": colour, "linestyle": CURVE_LS[net], "linewidth": S.LW_CURVE, "zorder": 2.0}
        eps, rej = curves[net]
        keep = eps >= start - 1e-9
        eps, rej = eps[keep], rej[:, keep]
        _band(ax, eps, rej.T, colour, line=look)
        common, a, b = np.intersect1d(np.round(eps, 9), np.round(ref_eps, 9), return_indices=True)
        m, s = _band(rx, common, rej[:, a].T, colour, ref_at=ref_rej[:, b].T, line=look)
        vals += list(m - s) + list(m + s)
    return ax, rx, vals


def draw_fig_charm(path: pathlib.Path) -> None:
    """X->bb against X->cc on the large samples, from the 188 scores. Top: charm rejection at 90% bottom efficiency, (a)
    attentive probe on the frozen network, (b) fine-tuned. Below, charm rejection against bottom efficiency, the same two
    tests, over the ratio to the 188-class model; the vertical line marks 90%."""
    unit, gap, top = 0.46, 0.4, 1.0
    w = (S.PRINT_W - SIX_LEFT - gap - 0.3) / 2
    hp = unit * (SIX_Y[-1] + 1.2)
    y_leg = top + hp + 1.2
    cw, ch, cl, cg, rh = 5.75, 3.6, 1.6, 1.6, 1.9
    ctop = y_leg + 1.95
    fig = S.figure_cm(S.PRINT_W, ctop + ch + 0.1 + rh + 1.05)
    vals = [six_values("charm_frozen"), six_values("charm_ft")]
    axes = []
    for k in (0, 1):
        axes.append(_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, vals[k], bool(k), ("frozen", "fine-tuned")[k], "",
                               "untrained (a) or\ntrained from scratch (b)", labels=not k, log=True))
    lo, hi = (f(a.get_xlim()[i] for a in axes) for i, f in enumerate((min, max)))      # one range: the two tests side by side
    for a in axes:
        _log_ticks(a, lo, hi, steps=(1,))
    fig.text((SIX_LEFT + w + gap / 2) / S.PRINT_W, 1 - (top + hp + 0.55) / (fig.get_figheight() / S.CM),
             "Charm rejection at 90% bottom efficiency", ha="center", va="top", fontsize=S.LABEL_PT5)
    _rows_heading(fig, SIX_LEFT, top - 0.62)
    curves = [six_curves("attentive"), six_curves("fine-tuned")]
    cax, crx, cvals = [], [], [10 ** 0.25]
    for k in (0, 1):
        ax, rx, v = _six_curve_panel(fig, cl + k * (cw + cg), ctop, cw, ch, rh, curves[k])
        S.title(ax, ("frozen", "fine-tuned")[k])
        S.labels(ax, ylabel=None if k else "Charm rejection")
        S.labels(rx, xlabel="Bottom efficiency", ylabel=None if k else "Ratio to\n188 classes")
        cax, crx, cvals = cax + [ax], crx + [rx], cvals + v
    R._y_range(cax)
    R._ratio_axis(crx, cvals, "log")
    for a in cax:
        a.set_ylim(bottom=0.5)
        a.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: S.pow10(t)))
    awaited = {n: GEN.AWAITED for n in SIX if any(c[n] is None for c in curves)}
    _grey_awaited(S.fig_legend(fig, _six_keys(awaited, markers=False, base="untrained (c) or trained from scratch (d)"),
                               top_cm=y_leg, ncol=2, handlelength=2.6, columnspacing=2.5))
    S.letter_panels(axes + cax)
    _start_at_188(fig)
    for a in cax + crx:
        a.axvline(0.9, **CURVE_REFERENCE, zorder=1.5)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 4: what no label names
def draw_fig_unnamed(path: pathlib.Path) -> None:
    """Three quantities no label names, read from the mean particle token of the frozen networks: (a) the opening angle of
    the two b quarks of X->bb in ten intervals, (b) the jet mass, (c) X->bs against QCD at 1% background."""
    unit, gap, top = 0.48, 0.4, 1.0
    w = (S.PRINT_W - SIX_LEFT - 2 * gap - 0.25) / 3
    fig = S.figure_cm(S.PRINT_W, top + unit * (SIX_Y[-1] + 1.2) + 1.45)
    kin = json.loads((C.P.DATA / "bb_angle/summary.json").read_text())["class"]["sets"]["kinematics"]["accuracy"]
    dashed = {"color": S.GREY_DARK, "linestyle": "--"}
    drop = soft_drop_resolution()
    panels = (("angle", "opening angle", "Jets in the correct\ninterval (%)", ((PERCENT * float(np.mean(kin)), dashed),)),
              ("mass", "jet mass", "Resolution (%),\nlower is better", ((drop, dashed),) if drop else ()),
              ("xbs", r"$X\to bs$ against QCD", "Signal efficiency at 1%\nbackground efficiency (%)", ()))
    axes = [_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, six_values(key), False, title, xl, "frozen", labels=not k, lines=lines, span=MASS_SPAN)
            for k, (key, title, xl, lines) in enumerate(panels)]
    _rows_heading(fig, SIX_LEFT, top - 0.62)
    S.letter_panels(axes)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: what in the labels matters
LABEL_ROWS = (*NETS, *BOUND_NETS)
LABEL_MARKERS = {"FLAV_F0": "p", "FLAV_F1R": "h", "FLAV_F1": "d"}        # no shape of another model of the paper
LABEL_Y = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0)      # the flavor-boundary groupings under their heading at 5
LABEL_NAMES = {**RANK_ROWS, "FLAV_F0": "in one label", "FLAV_F1R": "split at random", "FLAV_F1": r"split by $b$ quarks"}
FLAV_FT = "budget/flav_metrics.json"                     # the nine fine-tuned flavor-boundary runs' test accuracy


def label_values() -> dict:
    """{(test, quantity): {label set: runs}}: accuracy on the 188 classes (%) and charm rejection at 90% bottom efficiency,
    attentive probe on the frozen network and fine-tuned, for the nested sets, the random and the flavor-boundary groupings."""
    import v2_readouts as RO
    data, mem = C.P.DATA, _members()
    acc, ft = SS.attn_accuracy(data), accuracy_runs("JetClass-II")["ft"]
    flav = json.loads((data / FLAV_FT).read_text())["cells"]
    stem = {"FLAV_F0": "flavf0", "FLAV_F1R": "flavf1r", "FLAV_F1": "flavf1"}
    runs = {**mem, **{n: [f"mtx-{s}-s{k}" for k in (1, 2, 3)] for n, s in stem.items()}}
    out = {("frozen", "accuracy"): {n: [PERCENT * acc[m] for m in runs[n]] for n in LABEL_ROWS},
           ("ft", "accuracy"): {n: ft[n] if n in NETS else [PERCENT * flav[m.removeprefix("mtx-")]["accuracy"] for m in runs[n]]
                                for n in LABEL_ROWS}}
    word = {"L188": "Full", "L162": "Res", "R42_Q1": "Mid", "R16_Q1": "Coarse", "RAND": "Rand", "FLAV_F0": "FlavZero", "FLAV_F1R": "FlavOneR",
            "FLAV_F1": "FlavOne"}
    for test, w in (("frozen", "Attn"), ("ft", "Ft")):
        sets = RO.big_sets(data, BBCC, w, ssl_runs())
        out[test, "charm"] = {n: sets[word[n]]["rejection"] for n in LABEL_ROWS}
    return out


def draw_fig_labels(path: pathlib.Path) -> None:
    """Rows the label sets, columns accuracy on the 188 classes and charm rejection at 90% bottom efficiency (log scale);
    (a, b) the frozen networks read with the attentive probe, (c, d) fine-tuned."""
    unit, gap, top, left, between = 0.46, 0.45, 1.15, 4.85, 1.0
    w = (S.PRINT_W - left - gap - 0.35) / 2
    h = unit * (LABEL_Y[-1] + 1.2)
    fig = S.figure_cm(S.PRINT_W, top + 2 * h + between + 1.4)
    vals, axes, cols = label_values(), [], {"accuracy": [], "charm": []}
    for r, (test, name) in enumerate((("frozen", "frozen"), ("ft", "fine-tuned"))):
        for c, quantity in enumerate(("accuracy", "charm")):
            ax = S.axes_cm(fig, left + c * (w + gap), top + r * (h + between), w, h, **({"sharex": cols[quantity][0]} if r else {}))
            _rows(ax, [LABEL_NAMES[n] for n in LABEL_ROWS], LABEL_Y)
            for y, net in zip(LABEL_Y, LABEL_ROWS):
                _bar(ax, vals[test, quantity][net], y, S.SERIES[net], filled=bool(r), caps=RANK_CAP,
                     marker=LABEL_MARKERS.get(net, S.MARKERS[net]), size=SIX_DOT * (0.9 if net == "RAND" else 1.1 if net in BOUND_NETS else 1.0))
            if c:
                ax.tick_params(axis="y", labelleft=False)
            else:
                ax.text(-0.02, 5.0, "17 classes, four-quark decays", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=MAIN_PT,
                        style="italic")
            if not r:
                ax.tick_params(axis="x", labelbottom=False)
            S.title(ax, name)
            axes.append(ax)
            cols[quantity].append(ax)
    for quantity, label in (("accuracy", "Accuracy on the\n188 classes (%)"), ("charm", "Charm rejection at\n90% bottom efficiency")):
        ends = [m + k * s for (_, q), v in vals.items() if q == quantity for x in v.values() for m, s in [mean_sd(x)] for k in (-1, 1)]
        ax = cols[quantity][0]
        if quantity == "charm":
            pad = (max(ends) / min(ends)) ** 0.08
            _log_ticks(ax, min(ends) / pad, max(ends) * pad, steps=(1, 2, 5))
        else:
            pad = 0.08 * (max(ends) - min(ends))
            ax.set_xlim(min(ends) - pad, max(ends) + pad)
            ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
            ax.xaxis.set_minor_locator(ticker.NullLocator())
        cols[quantity][1].set_xlabel(label, fontsize=S.LABEL_PT5)
    _rows_heading(fig, left, 0.1)
    for ax, text in zip(axes, ("Accuracy", "Charm rejection")):
        _span_heading(fig, (ax,), 0.1, text)
    S.letter_panels(axes)
    S.save(fig, path)


# the tallest figure the paper's page holds at the text width with a caption of up to 80 words: A4 less 2.5 cm top and
# bottom margins (24.7 cm), less five 12 pt caption lines and the caption skips (about 3.1 cm); figcheck sets a taller
# figure at this height (as it does at the results book's 18.5 cm), so its text would print smaller
PAPER_MAX_H_CM = 21.6
MAIN = ("fig_objectives", "fig_accuracy", "fig_charm", "fig_unnamed", "fig_labels")
# (file stem, its drawing, printed width in cm, figcheck's least panel width in cm), in the paper's order
# (coordinator 2026-12-11: the five main figures of DECISIONS RW-3, then the appendix's in the order the text cites them;
# the stems keep their earlier names)
# HANDOFF RWDFIGS (user RW-D): the five figures of the MLST rebuild, then the appendix's in the order the text cites
# them (RWD2FIGS, user RW-D2; -ca 16 Dec)
FIGURES = (("fig_objectives", draw_fig_objectives, 15.0, 3.3), ("fig_accuracy", draw_fig_accuracy, 15.0, 3.3),
           ("fig_charm", draw_fig_charm, 15.0, 5.0), ("fig_unnamed", draw_fig_unnamed, 15.0, 3.3), ("fig_labels", draw_fig_labels, 15.0, 4.5),
           ("fig1_design", draw_fig1, 15.0, 6.1), ("fig2_rankings", draw_fig2_rankings, 15.0, 3.3),
           ("fig3_boundary", draw_fig3_boundary, 15.0, 6.1), ("fig4_finetune", draw_fig4_finetune, 15.0, 6.0),
           ("fig5_transfer", draw_fig5_transfer, 15.0, 5.2),
           ("figB1_validation", draw_figB1_validation, 15.0, 6.1),
           ("figE4_probe_scaling", draw_figE4_probe_scaling, 15.0, 6.0),     # user 18 Dec: back in the appendix
           ("figC_boundary_attentive", draw_figC_boundary_attentive, 15.0, 6.1),       # 29 Dec: Fig. 3 for the attentive probe
           ("figC1_pairs", draw_figC1_pairs, 15.0, 3.8), ("fig4_umap", draw_fig4_umap, 15.0, 3.4),
           ("fig7_resonance", draw_fig7_resonance, 15.0, 6.1),       # 29 Dec: the curves behind Fig. 5(a, b)
           ("figE3_mass_size", draw_figE3_mass_size, 15.0, 6.1), ("figE5_umap_mass", draw_figE5_umap_mass, 15.0, 6.1))
# not in the paper; still drawn, after the paper's: HANDOFF RWFIGS (user RW-T 4) C3 and E2; -ca 15 Dec (user RW-C 2c)
# C8, its runs below the full sets on the mid-November step rule; HANDOFF RWD2FIGS (user RW-D2) the earlier Fig. 2s,
# Fig. 7 (now Fig. 5a, b), Fig. 9 (Fig. 4a, b) and Fig. 8 (Fig. 5c); HANDOFF RWEFIGS (user RW-E) C2 (now Fig. 3b);
# HANDOFF RWGFIGS 5 (user RW-G: "Keep just what we need"): C1 merges, C2 QCD pair, C4 pairs, E3 mass resolution (tables
# C1, C2, E2 hold them) and C5 probe scaling (-ca's addendum)
RELEASE = (("figC3_confusion", draw_figC3_confusion, 15.0, 6.1), ("figE2_massdiff", draw_figE2_massdiff, 15.0, 6.1),
           ("figC8_benchmarks_size", draw_figC8_benchmarks_size, 15.0, 6.1),
           ("fig2_accuracy_pair", draw_fig2_pair, 15.0, 6.1), ("fig2_accuracy", draw_fig2, 15.0, 6.1),
           ("figE1_mass", draw_figE1_mass, 15.0, 4.0), ("fig9_size", draw_fig9_size, 15.0, 6.1),
           ("fig8_jetclass", draw_fig8_jetclass, 15.0, 6.1), ("figC2_flavor", draw_figC2_flavor, 15.0, 6.1),
           ("fig3_merges", draw_fig3_merges, 15.0, 6.1), ("fig5_bbcc", draw_fig5_bbcc, 15.0, 6.1))
# the figure names for the text: \vfig{<stem>} with these labels (the writer's \label), in the paper's order
FIGURE_NAMES = {"fig_objectives": "fig:objectives", "fig_accuracy": "fig:accuracy", "fig_charm": "fig:charm", "fig_unnamed": "fig:unnamed",
                "fig_labels": "fig:labels", "fig1_design": "fig:design", "fig2_rankings": "fig:rankings", "fig3_boundary": "fig:boundary",
                "fig4_finetune": "fig:finetune", "fig5_transfer": "fig:transfer", "figB1_validation": "fig:validation",
                "figE4_probe_scaling": "fig:probescaling", "figC_boundary_attentive": "fig:attentiveboundary",
                "figC1_pairs": "fig:otherpairs", "fig4_umap": "fig:umap",
                "fig7_resonance": "fig:resonancecurves", "figE3_mass_size": "fig:masssize", "figE5_umap_mass": "fig:umapmass"}
# figcheck's panel shapes where they differ from its default: the curve panels with their ratio panels
ASPECT_OF = {"fig_accuracy": (0.3, 1.3), "fig_charm": (0.3, 1.3), "fig_unnamed": (0.5, 1.3), "fig_labels": (0.5, 1.3),
             "fig5_bbcc": (0.5, 1.3), "fig5_transfer": (0.3, 1.3), "fig2_rankings": (0.3, 1.3),
             "fig3_boundary": (0.5, 1.3), "figC_boundary_attentive": (0.5, 1.3), "fig4_finetune": (0.3, 1.3), "figE1_mass": (0.5, 1.7),      # RW-D: dot plots of rows, wide
             "fig7_resonance": (0.5, 1.3), "figC1_pairs": (0.5, 1.3),
             "figC2_flavor": (0.5, 1.3)}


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
        spec = {stem: (cm, least) for stem, _, cm, least in FIGURES + RELEASE}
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
        for stem, draw, _, _ in FIGURES + RELEASE:
            v2_style()
            draw(a.outdir / stem)
            print(f"{stem}: drawn")
    print("V2 FIGURES COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

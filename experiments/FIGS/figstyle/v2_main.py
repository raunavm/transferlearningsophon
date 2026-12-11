#!/usr/bin/env python3
"""The paper's main and appendix figures (PI 2026-11-30, ledger 36, part C: the figures of commit 8f73f2d1 restored with
the listed fixes; PI 2026-12-01, ledger 37: one rule for every error bar; ledger 38, section C of
docs/REVIEW_38_final_fb0166f.md: Figs. 1 and 2 redrawn, Fig. 3(c) as a ratio, probes in Fig. 5, Fig. A1 no longer drawn),
drawn with the rewrite's names (RW-5):

    python3 experiments/FIGS/figstyle/v2_main.py [--outdir paper/journal/v2/figures] [--check]

  fig1_design         Fig. 1: pretraining, the two uses, and the label sets as blocks of the 188 classes
  fig2_accuracy       Fig. 2: accuracy of each label set, linear probe and fine-tuned, trained from scratch dashed
  fig3_classes        Fig. 3: per-class recall of the 43- and 17-class models against the 188-class one; Rej90 of the
                      pairs of classes over the 188-class value, one row a pair
  fig5_resonance      Fig. 4: X->bb and X->bs, signal efficiency against background efficiency, the ratio to 188 classes
  fig4_training_size  Fig. 5: fine-tuned and linear-probe accuracy on JetClass-II and JetClass against the number of
                      training jets, with the difference to 188 classes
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
XBX_NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")      # ledger 38, E9: the random groupings in Fig. 4
XBX_ASPECT = 0.62            # Fig. 4's upper panels, height over width; its ratio panels as tall (ledger 38: at least half)
X_EPS_B = r"Background efficiency ($\varepsilon_B$)"
LOWER = 0.4            # ledger 36: a lower panel 40% of its panel's height, upper and lower parts together
LOWER_OF_UPPER = LOWER / (1 - LOWER)      # the same as a share of the upper part's height
RATIO_LABEL = "<ratio>"                   # figcheck: a lower panel, part of the panel above it
DIRECT = "direct label"                   # figcheck: a label of a line or marker, inside its panel
GREY_NOTE = "#6B6B6B"                     # the grey notes under the pair names of Fig. 3(c)
DOT, BAR = 4.0, 1.0                       # pt: a mean's point and its standard-deviation bar in the point plots
RAND_MARKER = "D"     # user 2026-12-11: a diamond (a plus reads as an error bar's caps)
# user 2026-12-11 (Option A): the nested label sets dark to light in their order, the random groupings orange; nested
# sets circles, the random groupings diamonds. Paper figures only (names()); the results book keeps style_v5's colours.
V2_SERIES = {"L188": "#440154", "L162": "#31678E", "R42_Q1": "#26AD81", "R16_Q1": "#8FC31F", "RAND": "#D55E00"}
V2_MARKERS = {"L188": "o", "L162": "o", "R42_Q1": "o", "R16_Q1": "o", "RAND": RAND_MARKER}
APPENDIX_PT = 9.0                         # ledger 37, part 3: Figs. A1 and C2, every text above 8 pt at print size


@contextlib.contextmanager
def names():
    """The rewrite's names in every legend the gallery's parts draw, and the random grouping's marker, for the length
    of a drawing."""
    legend, tag, series, markers = dict(S.LEGEND), PH.DIRECT_TAG, dict(S.SERIES), dict(S.MARKERS)
    S.LEGEND.update(NAMES)
    PH.DIRECT_TAG = OUTPUT_SCORES
    S.SERIES.update(V2_SERIES)
    S.SERIES.update({"L162_MASS": S.tint(V2_SERIES["L162"]), "R16_Q1_MASS": S.tint(V2_SERIES["R16_Q1"])})
    S.MARKERS.update(V2_MARKERS)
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


def v2_style() -> None:
    S.use_style5(simplify=True)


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


def _hband(ax, runs, colour) -> tuple:
    """A horizontal line at the mean of the runs with a band of their standard deviation (trained from scratch)."""
    m, s = mean_sd(runs)
    ax.axhspan(m - s, m + s, color=colour, alpha=L.BAND, linewidth=0, zorder=0.9)
    ax.axhline(m, color=colour, linestyle="--", linewidth=S.LW_CURVE, zorder=1.0)
    return m, s


def _curve_mean(runs_at) -> np.ndarray:
    """The mean curve of runs_at (as _band) where no band is drawn."""
    return np.array([mean_sd(r)[0] for r in runs_at])


# ------------------------------------------------------------------ the runs against training size (E7) and pairing
E7_CSV = C.P.DATA / "stats" / "e7_size_runs.csv"
PAIRED = ("L162", "R42_Q1", "R16_Q1", "L162_MASS", "R16_Q1_MASS")     # pretrained with the 188-class run's seeds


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


def diff_runs(runs: dict, key: tuple, ref: str = "L188") -> list:
    """The runs of a label set less the 188-class model (ledger 38, A6.2): for the nested sets each run less the
    188-class run of its pretraining seed; for the others (the random groupings, trained from scratch) each run less the
    188-class mean. The runs of the difference, in points."""
    task, mode, n, net = key
    a, b = runs[key], runs[(task, mode, n, ref)]
    if net == ref:
        return [0.0 for _ in a]
    if net in PAIRED:
        by = {_seed(r): v for r, v in b.items()}
        if {_seed(r) for r in a} - set(by):
            raise SystemExit(f"FATAL: {key}: runs without a 188-class run of their seed")
        return [v - by[_seed(r)] for r, v in a.items()]
    ref_mean = mean_sd(list(b.values()))[0]
    return [v - ref_mean for v in a.values()]


# ------------------------------------------------------------------ Fig. 1: pretraining, use, the label sets
LABEL_MAP = C.P.REPO / "configs/labelmaps/rung_label_maps.v1.csv"
RAND_MAP = C.P.REPO / "configs/labelmaps/rand_label_map.v2.csv"
# user 2026-12-11: a schematic, little text (Sophon's and MPM's figures as the model). (c)'s rows: (column of the label
# map, row name); the random row is grouping 5 of rand_label_map.v2
FIG1_ROWS = (("L188", "188"), ("L162", "162"), ("R42_Q1", "43"), ("R16_Q1", "17"), ("RAND2_p5", "17 random"))
# the 17 classes' colours by prong count (2, 3, 4 prongs: blues, greens, oranges), neighbours light and dark; QCD grey
FIG1_GROUP_COLOURS = ("#08519C", "#9ECAE1", "#3182BD", "#C6DBEF",
                      "#006D2C", "#A1D99B", "#31A354", "#C7E9C0", "#74C476",
                      "#A63603", "#FDAE6B", "#E6550D", "#FDD0A2", "#D94801", "#FD8D3C", "#7F2704", "#BDBDBD")
FIG1_FAMILIES = (("2P_", "2 prongs"), ("3P_", "3 prongs"), ("4P_", "4 prongs"), ("QCD", "QCD"))
FIG1_FS, FIG1_TITLE = 8.0, 9.0
INK, FROZEN_FILL, NET_FILL, LATENT_FILL, OUT_FILL, NEW_FILL = (
    "#4A4A4A", "#D9D9D9", "#DCEAF7", "#9ECAE1", "#FCBBA1", "#FDAE6B")


def fig1_strip() -> tuple:
    """(the 188 classes in order, [(row name, colour key, [(first class, classes, colour)])], [(family, first, n)]):
    the classes sorted by their 17-, 43-, 162- and 188-class groups, so that every nested set's groups are contiguous
    (checked); for each label set the runs of consecutive classes in one group, coloured by the 17-class group (the
    random row by its random group, the same colours). The families: the classes of 2-, 3-, 4-prong decays and QCD."""
    rows = list(csv.DictReader(LABEL_MAP.open()))
    rand = {r["class_name"]: r for r in csv.DictReader(RAND_MAP.open())}
    order = sorted(rows, key=lambda r: tuple(int(r[k]) for k in ("R16_Q1", "R42_Q1", "L162", "L188")))
    if len({int(r["R16_Q1"]) for r in rows}) != len(FIG1_GROUP_COLOURS):
        raise SystemExit("FATAL: Fig. 1: one colour a 17-class group")
    out = []
    for key, row_name in FIG1_ROWS:
        group = [rand[r["class_name"]][key] if key.startswith("RAND") else r[key] for r in order]
        colour = [FIG1_GROUP_COLOURS[int(rand[r["class_name"]][key] if key.startswith("RAND") else r["R16_Q1"])]
                  for r in order]
        runs, k = [], 0
        while k < len(group):
            n = 1
            while k + n < len(group) and group[k + n] == group[k]:
                n += 1
            if not key.startswith("RAND") and group[k] in group[k + n:]:
                raise SystemExit(f"FATAL: Fig. 1, {key}: the group {group[k]} is not contiguous")
            runs.append((k, n, colour[k]))
            k += n
        out.append((row_name, "RAND" if key.startswith("RAND") else key, runs))
    fams = []
    for prefix, name in FIG1_FAMILIES:
        ks = [k for k, r in enumerate(order) if r["R16_Q1_name"].startswith(prefix)]
        if ks != list(range(ks[0], ks[0] + len(ks))):
            raise SystemExit(f"FATAL: Fig. 1: the {name} classes are not contiguous")
        fams.append((name, ks[0], len(ks)))
    return [r["class_name"] for r in order], out, fams


def draw_fig1(path: pathlib.Path) -> None:
    """User 2026-12-11: a schematic. (a) Pretraining: a jet, the Particle Transformer, its latent layer and the output
    layer of one label set. (b) The two uses on a new task: the linear probe (network grey and locked, a new linear
    layer) and fine-tuning (everything trained, a new output layer). (c) The label sets: one thin cell a class, all
    188, coloured by the 17-class group; a set's groups drawn as blocks (fig1_strip)."""
    W = S.PRINT_W
    H = 6.35
    fig = S.figure_cm(W, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.exact_size = True
    txt = dict(fontsize=FIG1_FS, va="center", ha="center", color="#000000")
    thin = dict(color="#B5B5B5", linewidth=0.25, zorder=1)

    def box(x, yc, w, h, fill, text=None, z=2):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                                       facecolor=fill, edgecolor=INK, linewidth=0.7, zorder=z))
        if text:
            ax.text(x + w / 2, yc, text, **txt, linespacing=1.05, zorder=z + 1)

    def column(x, yc, h, n, fill, node="white"):
        """A layer: a rounded bar with n nodes; returns the nodes' centres."""
        w, r = 0.26, 0.075
        box(x - w / 2, yc, w, h, fill, z=3)
        ys = [yc - h / 2 + (k + 0.5) * h / n for k in range(n)]
        for y in ys:
            ax.add_patch(matplotlib.patches.Circle((x, y), r, facecolor=node, edgecolor=INK, linewidth=0.5, zorder=4))
        return [(x, y) for y in ys]

    def dense(a, b):
        for xa, ya in a:
            for xb, yb in b:
                ax.plot([xa, xb], [ya, yb], **thin)

    def arrow(x0, x1, yy):
        ax.annotate("", xy=(x1, yy), xytext=(x0, yy), arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.8,
                                                                  "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})

    def jet(x, yc, length, half):
        """A jet: a grey cone opening to the right, a few particles in it."""
        ax.add_patch(matplotlib.patches.Polygon([(x, yc), (x + length, yc + half), (x + length, yc - half)],
                                                closed=True, facecolor=FROZEN_FILL, edgecolor="none", zorder=2))
        ax.add_patch(matplotlib.patches.Ellipse((x + length, yc), 0.28 * half, 2 * half, facecolor="#C4C4C4",
                                                edgecolor="none", zorder=2))
        for f in (-0.6, -0.15, 0.3, 0.7):
            ax.plot([x, x + 0.9 * length], [yc, yc + 0.9 * f * half], color=INK, linewidth=0.5, zorder=3)

    def lock(x, y, s):
        """A padlock, s wide, its body's lower left at (x, y)."""
        ax.add_patch(matplotlib.patches.Arc((x + s / 2, y + 0.75 * s), 0.62 * s, 0.9 * s, theta1=0, theta2=180,
                                            color=INK, linewidth=1.0, zorder=6))
        ax.plot([x + 0.19 * s, x + 0.19 * s], [y + 0.5 * s, y + 0.75 * s], color=INK, linewidth=1.0, zorder=6)
        ax.plot([x + 0.81 * s, x + 0.81 * s], [y + 0.5 * s, y + 0.75 * s], color=INK, linewidth=1.0, zorder=6)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), s, 0.62 * s, boxstyle="round,pad=0,rounding_size=0.03",
                                                       facecolor=INK, edgecolor="none", zorder=6))

    # (a) pretraining
    top = H - 0.25
    ax.text(0.1, top, "(a) Pretraining", fontsize=FIG1_TITLE, va="center")
    yc = top - 0.35 - 1.3
    jet(0.2, yc, 1.0, 0.45)
    arrow(1.3, 1.6, yc)
    box(1.65, yc, 2.0, 1.9, NET_FILL, "Particle\nTransformer")
    lat = column(4.05, yc, 1.9, 8, LATENT_FILL)
    ax.plot([3.65, 4.05 - 0.13], [yc, yc], color=INK, linewidth=0.8, zorder=2)
    out = column(5.55, yc, 2.3, 10, OUT_FILL)
    dense(lat, out)
    xp, pw, ph = 6.0, 0.95, 0.3
    tags = [(n, k) for _, (k, n) in zip(range(5), ((k, n) for k, n in FIG1_ROWS))]
    for j, (name, key) in enumerate(tags):
        yy = yc + (2 - j) * (ph + 0.1)
        c = S.SERIES["RAND" if key.startswith("RAND") else key]
        ax.add_patch(matplotlib.patches.FancyBboxPatch((xp, yy - ph / 2), pw + (0.45 if j == 4 else 0), ph,
                                                       boxstyle="round,pad=0,rounding_size=0.12", facecolor="white",
                                                       edgecolor=c, linewidth=0.8, zorder=2))
        ax.text(xp + (pw + (0.45 if j == 4 else 0)) / 2, yy, name, **{**txt, "color": c})
    ax.text(5.55, yc + 1.15 + 0.22, "classes: one label set", **txt)

    # (b) use on a new task
    xb = 8.25
    ax.text(xb, top, "(b) Use on a new task", fontsize=FIG1_TITLE, va="center")
    for j, (name, fill, frozen) in enumerate((("linear probe", FROZEN_FILL, True), ("fine-tuning", NET_FILL, False))):
        yy = yc + 0.55 - j * 1.35
        ax.text(xb + 0.05, yy, name, **{**txt, "ha": "left"})
        x0, bw = xb + 1.95, 1.8
        box(x0, yy, bw, 0.95, fill, "Particle\nTransformer")
        if frozen:
            lock(x0 + bw - 0.4, yy + 0.475 + 0.05, 0.24)          # above the box's right corner
        lt = column(x0 + bw + 0.4, yy, 0.95, 5, FROZEN_FILL if frozen else LATENT_FILL)
        ax.plot([x0 + bw, x0 + bw + 0.4 - 0.13], [yy, yy], color=INK, linewidth=0.8, zorder=2)
        if frozen:
            nw = column(x0 + bw + 1.55, yy, 0.5, 2, NEW_FILL)
            dense(lt, nw)
        else:
            hid = column(x0 + bw + 1.3, yy, 0.95, 4, NEW_FILL)
            nw = column(x0 + bw + 2.2, yy, 0.5, 2, NEW_FILL)
            dense(lt, hid)
            dense(hid, nw)
    ax.text(x0 + bw + 1.75, yc + 0.55 + 0.72, "new layers", **txt)

    # (c) the label sets
    yt = yc - 1.15 - 0.45
    ax.text(0.1, yt, "(c) Label sets: one cell per class", fontsize=FIG1_TITLE, va="center")
    left, right = 1.7, W - 0.15
    _, rows, fams = fig1_strip()
    cw = (right - left) / 188
    rh, rg = 0.3, 0.08
    yf = yt - 0.45
    for name, k0, n in fams:
        x0, x1 = left + k0 * cw, left + (k0 + n) * cw
        ax.plot([x0 + 0.02, x0 + 0.02, x1 - 0.02, x1 - 0.02], [yf - 0.12, yf - 0.05, yf - 0.05, yf - 0.12],
                color=INK, linewidth=0.6)
        ax.text((x0 + x1) / 2, yf + 0.1, name, **txt)
    y = yf - 0.2 - rh
    for row_name, key, runs in rows:
        ax.text(left - 0.12, y + rh / 2, row_name, **{**txt, "ha": "right", "color": S.SERIES[key]})
        for k0, n, c in runs:
            ax.add_patch(matplotlib.patches.Rectangle((left + k0 * cw, y), n * cw, rh, facecolor=c,
                                                      edgecolor="white", linewidth=0.3))
        y -= rh + rg
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 2: accuracy of each label set
# User 2026-12-11 (reverses ledger 38's C-F2 "differences"): plain accuracy, not the change from 188 classes; rows the
# linear probe and fine-tuned, columns JetClass-II and JetClass; the two panels of a dataset share their y axis and every
# panel spans the same number of points; one marker a label set at its tick, no offsets, no connectors.
ACC_SETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")
ACC_X = (0.0, 1.0, 2.0, 3.0, 4.6)        # the random groupings apart, behind a dotted divider at ACC_DIVIDER
ACC_DIVIDER = 3.8
ACC_TICKS = ("188", "162", "43", "17", "17\nrandom")
ACC_XLIM = (-0.5, 5.1)
ACC_ROWS = (("probe", "linear probe", False), ("ft", "fine-tuned", True))     # (mode, its name, filled)
ACC_TASKS = ("JetClass-II", "JetClass")
ACC_N = 1_000_000            # Table 3's fine-tuning and Table 2's probes: 10^6 training jets
ACC_W, ACC_H, ACC_LEFT, ACC_WGAP, ACC_TOP, ACC_HGAP, ACC_BOTTOM = 5.9, 3.55, 1.45, 1.4, 0.5, 1.75, 1.15
ACC_FIG_H = ACC_TOP + 2 * ACC_H + ACC_HGAP + ACC_BOTTOM
ACC_STEP = 2.0               # points between gridlines; a panel spans a whole number of steps
ACC_PAD = 0.3                # points kept free between the outermost bar or line and the frame
ACC_LEGEND_PANEL = 1         # (b): its empty band between the probes and trained from scratch
ACC_DOT, ACC_BAR, ACC_CAP, ACC_MEW = 6.0, 1.3, 2.5, 1.4      # pt: marker, bar width, cap length, marker edge
ACC_YLABEL = "Accuracy (%)"
ACC_XLABEL = "Pretraining label set (classes)"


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
    band in both rows; the legend inside (b)."""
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
               Line2D([], [], color=S.GREY_DARK, linestyle="--", linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"])]
    axes[ACC_LEGEND_PANEL].legend(handles=handles, loc="center left", bbox_to_anchor=(0.02, 0.5), ncol=1,
                                  fontsize=8.0, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
                                  handlelength=2.2, handletextpad=0.5, labelspacing=0.25, borderpad=0.3)
    S.save(fig, path)


def _ylim(ax, vals: list, pad: float = 0.12) -> None:
    lo, hi = min(vals), max(vals)
    d = (hi - lo or 1.0) * pad
    ax.set_ylim(lo - d, hi + d)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


# ------------------------------------------------------------------ Fig. 3: classes and pairs of classes
RECALL_JSON = C.P.DATA / "perclass_recall" / "probe_jc2.json"
# ledger 38, C Fig. 3(a,b): merge types in colours that share no hue with the label sets, and grey levels with shapes
# viewer round 1: shapes that no label set uses in any figure (hexagon, pentagon, down-triangle, star, x)
MERGE_LOOK = {"Qcd": ("QCD", "#000000", "h"), "Quark": ("quark flavor", "#8C8C8C", "p"),
              "Lepton": ("lepton flavor", "#AA3377", "v"), "Both": ("both", "#E69F00", "*"),
              "Neither": ("neither", "#9A9A9A", "x")}


def recall_runs() -> tuple:
    """({run: recall of each class in percent}, the merge type of a class under a label set): the build's per-class
    recall of every linear probe (perclass_recall/probe_jc2.json) and the evidence build's merge types
    (v2_rev38._kind, as E1 counts them)."""
    import v2_rev38 as RV
    doc = json.loads(RECALL_JSON.read_text())
    rec = {m: PERCENT * np.asarray(d["recall"], float) for m, d in doc["models"].items()}
    return rec, RV._kind(M, C.P.REPO)


def merge_summary(arm: str, rec: dict, kind) -> dict:
    """{merge type: (classes, mean recall change in points)} of arm against 188 classes, as E1: per seed the mean over
    the type's classes of the change, then the mean over seeds."""
    runs = M._pooled(C.RUNS)
    ref = {_seed(m): m for m in runs["L188"]}
    out = {}
    for k in MERGE_LOOK:
        cs = [c for c in range(188) if kind(arm, c) == k]
        if cs:
            per = [float(np.mean(rec[m][cs] - rec[ref[_seed(m)]][cs])) for m in runs[arm]]
            out[k] = (len(cs), mean_sd(per)[0])
    return out


def _recall(fig, slots: list, rows: tuple) -> list:
    """One panel per (compared, reference) of rows at slots [(x, top, w)] cm: each JetClass-II class's recall (%)
    against its recall under the reference, mean +- SD over each side's runs, coloured and shaped by what the panel's
    labels merge the class with (E1's merge types); one range for every panel; each panel's legend gives each type's
    number of classes and its mean recall change (ledger 38, C Fig. 3(a,b))."""
    rec, kind = recall_runs()
    runs = M._pooled(C.RUNS)
    pts = [[([rec[m][c] for m in runs[b]], [rec[m][c] for m in runs[a]], c) for c in range(188)] for a, b in rows]
    vals = [m + j * s for panel in pts for side in panel for m, s in (mean_sd(side[0]), mean_sd(side[1]))
            for j in (-1, 1)]
    pad = 0.04 * (max(vals) - min(vals))
    lim = (min(vals) - pad, max(vals) + pad)
    axes = []
    for k, ((a, b), panel, (x0, y0, w)) in enumerate(zip(rows, pts, slots)):
        ax = S.axes_cm(fig, x0, y0, w, w)
        S.fine_grid(ax)
        ax.plot(lim, lim, **S.REFERENCE)
        for xr, yr, c in panel:
            _, colour, marker = MERGE_LOOK[kind(a, c)]
            _bar(ax, xr, yr, colour, marker=marker, size=PC.DOT[2], elw=0.4, bar_alpha=0.6,
                 z=3.1 if kind(a, c) in ("Lepton", "Neither") else 3.0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        S.title(ax, f"({'abcdefg'[k]}) {S.LEGEND[a]}")
        ax.set_xlabel(f"Recall (%), {S.LEGEND[b]}", loc="center", fontsize=S.LABEL_PT5)
        ax.set_ylabel(f"Recall (%), {S.LEGEND[a]}", loc="center", fontsize=S.LABEL_PT5)
        summary = merge_summary(a, rec, kind)
        handles = [Line2D([], [], linestyle="none", marker=MERGE_LOOK[t][2], markersize=4.0, color=MERGE_LOOK[t][1],
                          label=f"{MERGE_LOOK[t][0]} ({n}): {m:+.1f}".replace("-", "$-$"))
                   for t, (n, m) in summary.items()]
        S.legend(ax, handles=handles, loc="upper left", handletextpad=0.3, handlelength=1.0,
                 title="merged (classes): recall change (points)", title_fontsize=S.LEGEND_PT5)
        ax.get_legend()._legend_box.align = "left"
        axes.append(ax)
    return axes


# PI 2026-11-25 (ledger 33.2(b)): X->gg against X->qq, a binary linear probe on the class-balanced test jets
GG_QQ = C.P.DATA / "stats" / "ledger33_exports.json"
GG_QQ_TITLE = r"$X\to gg$ vs $q\bar{q}$"
# Fig. 3(c): the pairs, one row each; the three QCD pairs together at the end (ledger 38, C Fig. 3(c) 4)
PAIRS_C = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "gg_vs_qq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
PAIRS_REJ90 = C.P.DATA / "pairs_rej90"      # ledger 37, 1.3: <pair>.json, Rej90 of every run from its probe scores
MIN_BKG = 20                 # background jets that must pass at 90% signal efficiency (ledger 37, 1.3)
NESTED = (("L162", "162"), ("R42_Q1", "43"), ("R16_Q1", "17"))
PAIR_SETS = ("L162", "R42_Q1", "R16_Q1", "RAND")         # the points of Fig. 3(c); 188 classes is the line at 1
PAIR_ROW = 1.15              # cm: a row of Fig. 3(c)
# coordinator's look at 5982020: each label set its own fixed lane in every row, in PAIR_SETS's order from the top, so
# no marker covers another; a lane PAIR_LANE cm below the last
PAIR_LANE, PAIR_DOT = 0.26, 4.5
PAIR_XLIM = (0.05, 1.2)      # ledger 38: the ratio to 188 classes on a log axis from 0.05 to 1.2
QCD_NOTE = "QCD labels merged in all but 188"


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


def pair_ratio_runs(vals: dict, k: str, net: str) -> list:
    """The runs of a label set's Rej90 over the 188-class value (ledger 38): the nested sets each run over the
    188-class run of its seed, the random groupings each over the 188-class mean."""
    ref = vals[k]["L188"]
    if net in PAIRED:
        by = {_seed(m): v for m, v in ref.items()}
        return [v / by[_seed(m)] for m, v in vals[k][net].items()]
    ref_mean = mean_sd(list(ref.values()))[0]
    return [v / ref_mean for v in vals[k][net].values()]


def pair_status(k: str, net: str) -> str:
    """"merged", "partly" or "apart": whether a nested label set puts every class of the pair's two sides in one class,
    some of them, or none (the label maps, mlst_results.merge_status; the export's status for X->gg vs X->qq)."""
    if k == "gg_vs_qq":
        return json.loads(GG_QQ.read_text())["gg_vs_qq"]["status_of_label_sets"][net]
    return R.PAIR_STATUS[net][k]


def merge_note(k: str) -> str:
    """Where the nested sets merge a pair (ledger 36: "one class at 17", "from 43 on"); the QCD pairs: QCD_NOTE."""
    if k.startswith("qcd_"):
        return QCD_NOTE
    st = {n: pair_status(k, net) for net, n in NESTED}
    first = next(n for n, s in st.items() if s == "merged")
    note = "one class at 17" if first == "17" else f"one class from {first} on"
    partly = [n for n, s in st.items() if s == "partly"]
    return f"partly at {partly[0]}, {note}" if partly else note


def _pair_title(k: str) -> str:
    return GG_QQ_TITLE if k == "gg_vs_qq" else R.PAIR_TITLE[k]


def pair_lane(j: int) -> float:
    """The vertical offset, in rows, of the j-th label set of PAIR_SETS within every row of Fig. 3(c)."""
    return (j - (len(PAIR_SETS) - 1) / 2) * PAIR_LANE / PAIR_ROW


def _ref_label(runs: list) -> str:
    """The 188-class Rej90 as Table C1 prints it: the build's formatter (make_tables.fmt_pm, the mean rounded to its
    SD's place) on the same runs' mean and SD, the mean alone (coordinator: the figure and the table cannot disagree)."""
    import make_tables as MT
    m, s = mean_sd(runs)
    return MT.fmt_pm(m, s).split("\\,$\\pm$")[0].replace("{,}", ",")


def _pairs_panel(ax) -> None:
    """Fig. 3(c): one row a pair; each label set's Rej90 over the 188-class value on a log axis from 0.05 to 1.2, a
    dotted line at 1 (188 classes), all markers of a row on one line, mean +- SD over runs or the runs as small points
    where the bar is smaller than the marker; the 188-class Rej90 printed at the right end of each row; under each
    pair's name in grey where the nested sets merge it; one legend in an empty part of the panel (ledger 38)."""
    vals = pair_rej90()
    ax.set_xscale("log")
    ax.set_xlim(*PAIR_XLIM)
    ax.set_ylim(len(PAIRS_C) - 0.5, -0.5)
    ax.axvline(1.0, **S.REFERENCE, zorder=1.5)
    for i, k in enumerate(PAIRS_C):
        for j, net in enumerate(PAIR_SETS):
            _bar(ax, pair_ratio_runs(vals, k, net), i + pair_lane(j), S.SERIES[net], marker=S.MARKERS[net],
                 size=PAIR_DOT)
        ax.text(1.015, i, _ref_label(list(vals[k]["L188"].values())), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=S.TICK_PT5, color=S.SERIES["L188"], gid=DIRECT)
    ax.text(1.015, -0.5, "188-class\nRej$_{90}$", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=S.TICK_PT5, color=S.SERIES["L188"], gid=DIRECT, linespacing=1.0)
    ax.xaxis.set_major_locator(ticker.FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: f"{t:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_locator(ticker.FixedLocator([i - 0.18 for i in range(len(PAIRS_C))]))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter([_pair_title(k) for k in PAIRS_C]))
    ax.tick_params(axis="y", which="both", length=0, labelsize=S.TICK_PT5)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    for i, k in enumerate(PAIRS_C):
        ax.text(-0.015, i + 0.22, merge_note(k), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=S.TICK_PT5, color=GREY_NOTE, gid=DIRECT, linespacing=1.0)
    for y in np.arange(0.5, len(PAIRS_C) - 0.5):
        ax.axhline(y, color=S.GREY_LIGHT, linewidth=S.LW_THIN, zorder=0.5)
    ax.xaxis.grid(True, which="major", linestyle="-", linewidth=0.35, color="#b0b0b0", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xlabel("Rejection at 90% signal efficiency, relative to 188 classes", loc="center", fontsize=S.LABEL_PT5)
    handles = [Line2D([], [], linestyle="none", marker=S.MARKERS[n], markersize=PAIR_DOT, color=S.SERIES[n],
                      label=S.LEGEND[n]) for n in PAIR_SETS]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(PAIR_XLIM[0], PAIR_LEGEND_ROW),
              bbox_transform=ax.transData, ncol=2, fontsize=S.LEGEND_PT5, frameon=False, handletextpad=0.3,
              handlelength=1.0, columnspacing=0.8, borderaxespad=0.3, borderpad=0.1, labelspacing=0.15)


PAIR_LEGEND_ROW = 3          # the legend in the left part of this row (X->gg vs X->qq: every point near 1)
FIG3_ROWS = (("R42_Q1", "L188"), ("R16_Q1", "L188"))
FIG3_NAMES_W = 4.4           # cm: the pair names and their grey notes left of (c)
FIG3_REF_W = 1.25            # cm: the 188-class values right of (c)


def draw_fig3(path: pathlib.Path) -> None:
    """(a, b) the recall panels of the 43- and 17-class models, each with its legend of merge types; (c) the pairs of
    classes (_pairs_panel), the row names left of it, the 188-class values right of it."""
    w, left, wgap = 6.1, 1.35, 1.45
    y_ab = 0.6
    y_c = y_ab + w + 1.05 + 0.7
    xc, wc = FIG3_NAMES_W, S.PRINT_W - FIG3_NAMES_W - FIG3_REF_W
    hc = PAIR_ROW * len(PAIRS_C)
    fig = S.figure_cm(S.PRINT_W, y_c + hc + 1.05)
    _recall(fig, [(left, y_ab, w), (left + w + wgap, y_ab, w)], FIG3_ROWS)
    ax = S.axes_cm(fig, xc, y_c, wc, hc)
    _pairs_panel(ax)
    S.title(ax, "(c) Pairs of classes")
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. C1: the pair curves
A_PAIRS = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
A_PAIRS_ASPECT = 0.55        # three rows, their ratio panels and a caption of 60 words on one page
A_PAIRS_RATIO = 0.3 / 0.7    # ledger 36: a ratio panel about 30% of its panel, upper and lower parts together
C1_LEGEND_PANEL = 1          # ledger 38: the legend inside a panel, (b)'s upper right
C1_LEGEND_ROOM = 30.0        # (b)'s y range this many times higher: the legend's room above its curves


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
    top = 0.65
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
    lo, hi = mains[C1_LEGEND_PANEL].get_ylim()
    mains[C1_LEGEND_PANEL].set_ylim(lo, hi * C1_LEGEND_ROOM)     # its legend above the curves
    mains[C1_LEGEND_PANEL].legend(handles=[handles[n] for n in NETS if n in handles], loc="upper right", fontsize=8.0,
                                  borderaxespad=0.6,
                                  frameon=False, handlelength=1.6, handletextpad=0.4, borderpad=0.2, labelspacing=0.15)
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
    fig, grid, rgrid = S.grid_cm(1, 2, w=6.1, aspect=XBX_ASPECT, ratio=1.0, top=0.6, left=1.25, wgap=1.45,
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
    S.legend(axes[0], handles=[hs[i] for i in order], labels=[ls[i].replace(", random", ",\nrandom") for i in order],
             loc="lower right", handlelength=1.0, handletextpad=0.3, borderaxespad=0.2, fontsize=8.0)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: against training size
SIZE_LOWER_Y = "Difference to\n188 classes (points)"      # ledger 36
SIZE_X_END = 1.3             # ledger 37, part 3: the x axis ends just past the largest training set
SIZE_SETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")
SIZE_TASKS = (("JetClass-II", "JetClass-II"), ("JetClass", "JetClass"))
SIZE_MODES = (("fine-tuned", "-", True), ("linear probe", "--", False))     # (mode, line style, filled marker)
SCRATCH_LS = ":"             # viewer round 1: trained from scratch dotted, so that dashed means the linear probe only
SIZE_RAND_SHIFT = 1.15       # viewer round 1: the random grouping drawn this factor right of its training size
SIZE_LEGEND_TOP = S.LEGEND_TOP + 0.45 * 3 + 0.6     # cm above the panels: the legend's three rows


def size_series(task: str, mode: str, net: str) -> dict:
    """{n_train: the runs' accuracy (%)} of a label set (e7_size_runs.csv); the sizes with fewer than two runs left out
    (fine-tuned JetClass-II at 10^4 and 10^5 does not exist for the random groupings)."""
    runs = size_runs()
    return {n: list(v.values()) for (t, m, n, s), v in sorted(runs.items())
            if (t, m, s) == (task, mode, net) and len(v) >= 2}


def size_diff_series(task: str, mode: str, net: str) -> dict:
    """{n_train: the runs of the label set's difference to 188 classes (diff_runs: paired by seed for the nested
    sets)}, at the sizes both have."""
    runs = size_runs()
    out = {}
    for n in sorted({k[2] for k in runs if k[:2] == (task, mode)}):
        key = (task, mode, n, net)
        if key in runs and len(runs[key]) >= 2 and (task, mode, n, "L188") in runs:
            out[n] = diff_runs(runs, key)
    return out


def draw_fig4(path: pathlib.Path) -> None:
    """Accuracy on JetClass-II and JetClass against the number of training jets (ledger 38, A7.1, C Fig. 5): each label
    set fine-tuned (solid, filled) and its linear probe (dashed, open), and the network trained from scratch (dark grey,
    dashed), each the mean over runs with a band of their SD; under each panel each label set's difference to 188
    classes, paired by seed for the nested sets, mean +- SD over its runs; one legend above both panels."""
    w, h = G.SIZE_W, G.SIZE_ASPECT * G.SIZE_W
    lh, top = LOWER_OF_UPPER * h, SIZE_LEGEND_TOP
    fig = S.figure_cm(S.PRINT_W, top + h + 0.1 + lh + 1.0)
    axes = []
    for k, (task, title) in enumerate(SIZE_TASKS):
        x = G.SIZE_LEFT + k * (w + G.SIZE_WGAP)
        ax = S.axes_cm(fig, x, top, w, h)
        rx = S.axes_cm(fig, x, top + h + 0.1, w, lh, sharex=ax)
        rx.set_label(RATIO_LABEL)
        ax.tick_params(labelbottom=False)
        axes.append(ax)
        ax.set_xscale("log")
        ax.set_xlim(1e4 / G.SIZE_PAD, 1e6 * SIZE_X_END)
        rx.xaxis.set_major_formatter(ticker.FuncFormatter(S.pow10))
        rx.xaxis.set_minor_formatter(ticker.NullFormatter())
        S.title(ax, title)
        S.labels(ax, ylabel="Accuracy (%)")
        S.labels(rx, G.X_JETS, SIZE_LOWER_Y)
        for a in (ax, rx):
            S.fine_grid(a)
        scratch = size_series(task, "fine-tuned", "SCRATCH")
        ns = sorted(scratch)
        _band(ax, ns, [scratch[n] for n in ns], S.GREY_DARK, line={"color": S.GREY_DARK, "linestyle": SCRATCH_LS,
                                                                    "linewidth": S.LW_CURVE, "marker": "X",
                                                                    "markersize": G.MARKER})
        for net in reversed(SIZE_SETS):
            for mode, ls, filled in SIZE_MODES:
                look = {"color": S.SERIES[net], "linestyle": ls, "linewidth": S.LW_CURVE, "marker": S.MARKERS[net],
                        "markersize": G.MARKER + 0.5, "markeredgecolor": S.SERIES[net], "markeredgewidth": 0.9,
                        "markerfacecolor": S.SERIES[net] if filled else "white", "zorder": 2.6 if filled else 2.5}
                if net == "RAND":
                    look["zorder"] += 0.2                  # drawn over the nested sets, beside them
                at = SIZE_RAND_SHIFT if net == "RAND" else 1.0
                series = size_series(task, mode, net)
                ns = sorted(series)
                _band(ax, [n * at for n in ns], [series[n] for n in ns], S.SERIES[net], line=look)
                if net != "L188":
                    diffs = size_diff_series(task, mode, net)
                    ns = sorted(diffs)
                    _band(rx, [n * at for n in ns], [diffs[n] for n in ns], S.SERIES[net], line=look)
        rx.axhline(0.0, color=S.SERIES["L188"], linewidth=S.LW_CURVE, zorder=2.0)
        S.data_ylim(ax)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        S.data_ylim(rx, pad=0.12)
        lo_, hi_ = rx.get_ylim()
        span = hi_ - lo_
        rx.set_ylim(min(lo_, -0.1 * span), max(hi_, 0.1 * span))      # the 188-class line inside
        rx.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        S.clear_edge_labels(rx, high=True)
    handles = [Line2D([], [], color=S.SERIES[n], linestyle="none", marker=S.MARKERS[n], markersize=G.MARKER + 0.5,
                      label=S.LEGEND[n]) for n in SIZE_SETS]
    handles += [Line2D([], [], color="#000000", linestyle="-", marker="o", markersize=G.MARKER, linewidth=S.LW_CURVE,
                       label="fine-tuned"),
                Line2D([], [], color="#000000", linestyle="--", marker="o", markerfacecolor="white",
                       markersize=G.MARKER, linewidth=S.LW_CURVE, label="linear probe"),
                Line2D([], [], color=S.GREY_DARK, linestyle=SCRATCH_LS, marker="X", markersize=G.MARKER,
                       linewidth=S.LW_CURVE, label=S.LEGEND["SCRATCH"])]
    # viewer round 2: the five label sets in two columns, the three line styles together in the third
    blank = Line2D([], [], linestyle="none", label="")
    handles = handles[:5] + [blank] + handles[5:]
    S.fig_legend(fig, handles, top_cm=S.LEGEND_TOP, ncol=3, handlelength=1.8, columnspacing=1.6)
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
           ("fig4_training_size", draw_fig4, 15.0, 6.1), ("figA_pairs", draw_figA_pairs, 15.0, 6.1),
           ("figA5", draw_figA5, 15.0, 6.1))
# the figure names for the text: \vfig{<stem>} with these labels (the writer's \label), in the paper's order
FIGURE_NAMES = {"fig1_design": "fig:design", "fig2_accuracy": "fig:accuracy", "fig3_classes": "fig:classes",
                "fig5_resonance": "fig:resonance", "fig4_training_size": "fig:size", "figA_pairs": "fig:pairs",
                "figA5": "fig:validation"}
# figcheck's panel shapes where they differ from its default: Fig. 3(c) a wide row panel, Fig. C1's short panels
ASPECT_OF = {"fig3_classes": (0.3, 1.3), "figA_pairs": (0.5, 1.3), "fig5_resonance": (0.5, 1.3)}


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

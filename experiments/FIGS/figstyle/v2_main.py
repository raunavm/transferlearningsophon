#!/usr/bin/env python3
"""The figures of the paper (structure of January 2027, LEDGER 1 Jan 2027):

    python3 experiments/FIGS/figstyle/v2_main.py [--outdir paper/journal/v2/figures] [--check]

  fig1_design         Fig. 1: how the nested label sets merge the classes, over eight simulated jets
  fig_objectives      Fig. 2: masked particle modeling (a) and contrastive matching (b), drawn with simulated jets
  fig_accuracy        Fig. 3: the 188 classes of JetClass-II, frozen (a) and fine-tuned (b), and JetClass (c), (d, e) against the number of labeled jets
  fig_charm           Fig. 4: charm rejection against bottom efficiency, frozen (a) and fine-tuned (b)
  fig_unnamed         Fig. 5: opening angle (a), jet mass (b), the X->bs resonance (c), all frozen
  fig_labels          Fig. 6: the label sets and the two kinds of grouping, accuracy and charm rejection
  figB1_validation    appendix: validation accuracy during pretraining
  figC_labelcurves    appendix: charm rejection against bottom efficiency for every label set
  figC_umap           appendix: maps of the class tokens, the nested label sets
  figC_umapmass       appendix: the same maps for two label sets, without and with the mass target

Rules. 15 cm wide, every letter at least 9 pt. A model has one color and one marker everywhere (the six models of the main text: SIX). Open
markers are frozen networks, filled ones fine-tuned. One marker for each position. Every bar and band is the mean +- one standard deviation
over the runs (ddof 1), from mean_sd, drawn by _bar and _band alone; no single runs. A model whose runs are not all there keeps its row or
legend entry with the word "awaited" and nothing else (gen_third.py); the files that arrive fill it without a change here.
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
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import gallery_common as C  # noqa: E402
import gallery_labelset as G  # noqa: E402
import gallery_physics as PH  # noqa: E402
import gallery_roc as R  # noqa: E402
import lines_v6 as L  # noqa: E402
import style_v5 as S  # noqa: E402
import gen_third as GEN  # noqa: E402
import v2_ssl as SS  # noqa: E402
import xbx_data as XD  # noqa: E402

M = C.M
OUT = C.P.REPO / "paper/journal/v2/figures"
# RW-5: one name each
NAMES = {"RAND": "17 classes (random)",       # HANDOFF RWFIGS (2): one name in every legend and axis
         "L162_MASS": "162 classes + mass regression",
         "R16_Q1_MASS": "17 classes + mass regression", "SCRATCH": "trained from scratch", "SOPHON": "Sophon (released)",
         "INIT_BN": "random weights"}
OUTPUT_SCORES = "(output scores)"        # Sophon's X->bb discriminant, summed from the network's output scores
PERCENT = 100.0                          # PI 2026-11-25 (ledger 32.3): accuracy in percent on every accuracy axis
SUMMARY_ROWS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "L162_MASS", "R16_Q1_MASS")     # Table 2's pretrained rows
NETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")       # the nested sets and the random grouping (its five groupings)
RATIO_LABEL = "<ratio>"                   # figcheck: a lower panel, part of the panel above it
DOT, BAR = 3.5, 0.8                       # pt: a mean's point and its standard-deviation bar (user 15 Dec: lighter)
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


def _heading(fig, top: float, text: str, x: float = 0.5, weight: str = "bold") -> None:
    """A heading over the rows of panels that belong together, its top edge top cm from the figure's top, centred
    at the share x of the width."""
    fig.text(x, 1 - top / (fig.get_figheight() / S.CM), text, ha="center", va="top", fontsize=S.LABEL_PT5,
             fontweight=weight)


# ------------------------------------------------------------------ ledger 37, 1.1: the one source of every bar
def mean_sd(runs) -> tuple:
    """The mean and the standard deviation (ddof 1) of a quantity over its runs, the only uncertainty a figure draws.
    One run is refused: ledger 37 draws no single-run point or curve."""
    v = np.asarray(runs, float).ravel()
    if v.size < 2:
        raise ValueError(f"mean_sd: {v.size} run(s); a quantity with one run is not drawn (ledger 37)")
    return float(v.mean()), float(v.std(ddof=1))


STAR = 1.2 * S.STAR_SCALE            # the star's size over the other shapes' at the same look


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
    size = size * (STAR if marker == "*" else 1.0)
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


# ------------------------------------------------------------------ Fig. 2: masked particle modeling and contrastive matching
OBJ_KEY = "X_qq"                         # the jet of Fig. 1 whose empty circles are told apart best
OBJ_MASK, OBJ_SEED = 0.4, 1              # the share of the particles that are masked, and the random draw that is shown
OBJ_QUARK = {1: "$q$", -1: r"$\bar q$"}   # by particle code
OBJ_RED = V2_SERIES_SSL                  # the masked particles, in the color of the self-supervised model
OBJ_JET = ("#D6E8CF", "#5B8C4A")         # the colors of CLIP's Fig. 1 (user, 1 Jan 2027: color for the networks, not gray): fill and outline
OBJ_GEN = ("#DFD3EA", "#7C5FA3")         # of the networks that read jets and of their vectors, the same for the generator-level particles, and
OBJ_PAIR = ("#CFE0F3", "#4F7FB5")        # the matching pairs
OBJ_EDGE, OBJ_SEEN = "#A6A6A6", "#B5B5B5"     # outline of the discs and of the other pairs; the visible particles beside the predicted ones
OBJ_R, OBJ_STACK = 0.76, (0.07, 0.14)    # cm: radius of a disc, and the offsets of the discs behind it
OBJ_NET = (1.56, 1.96, 1.32)             # cm: length of a network, its height at the wide and at the narrow end
OBJ_CELL = (0.97, 0.66)                  # cm: width and height of a cell
OBJ_GAP, OBJ_SEP = 0.32, 0.12            # cm: length of the short arrows; distance of the vectors from the matrix
OBJ_BATCH = ("1", "2", "3", None, "N")   # the jets of the batch, None for the dots


def draw_fig_objectives(path: pathlib.Path) -> None:
    """In the manner of CLIP's Fig. 1, on a grid of two rows. (b): a batch of generator-level particles (upper row) and of jets (lower row), their
    encoders, vectors and products. (a): a jet with masked particles and, below it, the same jet with these particles predicted."""
    P, jet = matplotlib.patches, json.loads(FIG1_JETS_JSON.read_text())[OBJ_KEY]
    r, (length, wide, narrow), (cw, ch), gap, edge = OBJ_R, OBJ_NET, OBJ_CELL, OBJ_GAP, 0.05
    n, W, sc = len(OBJ_BATCH), S.PRINT_W, r / FIG1_DR
    low = edge + n * ch / 2                                       # the lower row, centered on the matrix
    y_g = edge + n * ch + OBJ_SEP                                 # the vectors g
    up = y_g + ch + gap                                           # the upper row
    H = up + wide / 2 + 0.55
    x_m = W - edge - n * cw                                       # the matrix, then from right to left: the vectors u, the branches, the networks, the discs
    x_u = x_m - OBJ_SEP - cw
    x_b = x_u - gap
    x_net = x_b - 0.3 - length
    x_disc = x_net - gap - OBJ_STACK[-1] - r
    x_a = edge + r                                                # (a): the discs, the networks
    x_anet = x_a + r + gap

    fig = S.figure_cm(W, H)
    fig.exact_size = True
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def text(x, y, words, height=0.216, **kw):
        """Words whose letters, height cm tall, are centered at y."""
        ax.text(x, y - height / 2, words, **{**dict(fontsize=MAIN_PT, ha="center", va="baseline", color=FIG1_INK, zorder=5), **kw})

    def line(*points, head=True):
        ax.plot(*zip(*points), color=FIG1_INK, linewidth=FIG1_LW, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)
        if head:
            ax.add_patch(P.FancyArrowPatch(*points[-2:], arrowstyle="-|>,head_length=2.8,head_width=1.5", mutation_scale=1, linewidth=FIG1_LW, color=FIG1_INK,
                                           shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=1))

    def discs(x, y, offsets=()):
        for d in (*offsets[::-1], 0):
            ax.add_patch(P.Circle((x + d, y - d), r, facecolor="#F7F7F7", edgecolor=OBJ_EDGE, linewidth=0.6, zorder=2))

    def network(x, y, words, look):
        corners = [(x, y - wide / 2), (x, y + wide / 2), (x + length, y + narrow / 2), (x + length, y - narrow / 2)]
        ax.add_patch(P.Polygon(corners, facecolor=look[0], edgecolor=look[1], linewidth=FIG1_LW, joinstyle="miter", zorder=2))
        for i, word in enumerate(words):
            text(x + length / 2, y + 0.37 * ((len(words) - 1) / 2 - i), word)

    def cell(x, y, words, look=("white", OBJ_EDGE), z=2):
        ax.add_patch(P.Rectangle((x, y), cw, ch, facecolor=look[0], edgecolor=look[1], linewidth=0.6, zorder=z))
        text(x + cw / 2, y + ch / 2, words, height=0.16)

    px, py, pt = (np.asarray(jet[c], float) for c in ("x", "y", "pt"))
    size = 20 * np.sqrt(pt / jet["jet_pt"]) + 1.8
    masked = np.zeros(len(pt), bool)
    masked[np.random.default_rng(OBJ_SEED).choice(len(pt), round(OBJ_MASK * len(pt)), replace=False)] = True

    def particles(x, y, which, **kw):
        ax.scatter(x + sc * px[which], y + sc * py[which], s=size[which], **kw).set_clip_path(P.Circle((x, y), r, transform=ax.transData))

    # (a)
    for y, words in ((up, ["Encoder"]), (low, ["Decoder"])):
        discs(x_a, y)
        network(x_anet, y, words, OBJ_JET)
    line((x_a + r, up), (x_anet, up))
    line((x_anet + length, up), (x_anet + length + gap, up), (x_anet + length + gap, low), (x_anet + length, low))
    line((x_anet, low), (x_a + r, low))
    particles(x_a, up, ~masked, color=FIG1_PARTICLE, linewidths=0, zorder=3)
    particles(x_a, up, masked, facecolor="white", edgecolor=OBJ_RED, linewidths=0.6, zorder=4)
    particles(x_a, low, ~masked, color=OBJ_SEEN, linewidths=0, zorder=3)
    particles(x_a, low, masked, color=OBJ_RED, linewidths=0, zorder=4)

    # (b)
    for y, words, look in ((up, ["Generator", "encoder"], OBJ_GEN), (low, ["Jet", "encoder"], OBJ_JET)):
        discs(x_disc, y, OBJ_STACK)
        line((x_disc + r, y), (x_net, y))
        network(x_net, y, words, look)
    for p in jet["products"]:
        ax.scatter(x_disc + sc * p["x"], up + sc * p["y"], s=22, color=OBJ_GEN[1], linewidths=0, zorder=4)
        text(x_disc + sc * p["x"], up + 0.3, OBJ_QUARK[p["pid"]])
    particles(x_disc, low, slice(None), color=FIG1_PARTICLE, linewidths=0, zorder=4)
    line((x_net + length, low), (x_b, low), head=False)
    line((x_u, edge + ch / 2), (x_b, edge + ch / 2), (x_b, edge + (n - 0.5) * ch), (x_u, edge + (n - 0.5) * ch), head=False)
    line((x_net + length, up), (x_m + (n - 0.5) * cw, up), (x_m + (n - 0.5) * cw, y_g + ch))
    for j, a in enumerate(OBJ_BATCH):
        x, y = x_m + j * cw, edge + (n - 1 - j) * ch
        cell(x, y_g, rf"$\mathbf{{g}}_{a}$" if a else r"$\cdots$", OBJ_GEN)
        cell(x_u, y, rf"$\mathbf{{u}}_{a}$" if a else r"$\vdots$", OBJ_JET)
        if a:
            line((x + cw / 2, up), (x + cw / 2, y_g + ch))
            line((x_b, y + ch / 2), (x_u, y + ch / 2))
        for k, b in enumerate(OBJ_BATCH):
            words = rf"$\mathbf{{u}}_{a}\!\cdot\!\mathbf{{g}}_{b}$" if a and b else r"$\cdots$" if a else r"$\vdots$" if b else r"$\ddots$"
            cell(x_m + k * cw, y, words, *((OBJ_PAIR, 3) if j == k else ()))

    for x, words in ((x_a, "(a) Masked particle modeling"), (x_disc, "(b) Contrastive matching")):
        text(x - r, H - 0.2, words, ha="left", color="black")
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 3: accuracy of each label set
# User 2026-12-11 (reverses ledger 38's C-F2 "differences"): plain accuracy, not the change from 188 classes; rows the
# linear probe and fine-tuned, columns JetClass-II and JetClass; the two panels of a dataset share their y axis and every
# panel spans the same number of points; one marker a label set at its tick, no offsets, no connectors.
ACC_SETS = ("L188", "L162", "R42_Q1", "R16_Q1", "RAND")
ACC_ROWS = (("probe", "linear probe", False), ("ft", "fine-tuned", True))     # (mode, its name, filled)
ACC_N = 1_000_000            # Table 3's fine-tuning and Table 2's probes: 10^6 training jets


def accuracy_runs(task: str) -> dict:
    """{"probe" | "ft": {label set: its runs' accuracy in percent}, "scratch": the runs trained from scratch}, at ACC_N
    training jets (size_runs). Trained from scratch is one network, drawn in both rows."""
    runs = size_runs()
    out = {mode: {net: list(runs[(task, name, ACC_N, net)].values()) for net in ACC_SETS} for mode, name, _ in ACC_ROWS}
    out["scratch"] = list(runs[(task, "fine-tuned", ACC_N, "SCRATCH")].values())
    return out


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


# user 2026-12-12 (coordinator): no markers on the efficiency curves, which suggest measured points; each label set its
# line style and colour, the convention for such curves
CURVE_LS = {"L188": "-", "L162": "--", "R42_Q1": "-.", "R16_Q1": ":", "RAND": (0, (8, 3)), "FLAV_F0": (0, (10, 2, 2, 2)),
            "FLAV_F1": (0, (4, 1.5, 1, 1.5, 1, 1.5)), "FLAV_F1R": (0, (5, 2))}
CURVE_REFERENCE = {"color": "#666666", "linestyle": "-", "linewidth": 0.8}     # the 1% line, unlike the dotted 17 (RWD2FIGS: darker)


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


# ------------------------------------------------------------------ Fig. 4: X->bb and X->cc in the frozen features
UMAP_SET = "two_prong"
# pretraining run 1, as the gallery's (L12); HANDOFF RWCUMAP (user RW-C, 16 Dec): the four nested sets in one row
UMAP_MODELS = (("mtx-l188-s1", "L188"), ("mtx-l162-s1", "L162"), ("mtx-r42q1-s1", "R42_Q1"), ("mtx-r16q1-s1", "R16_Q1"))
# without and with the mass target
UMAP_MASS_MODELS = (("mtx-l162-s1", "L162"), ("mtx-l162mass-s1", "L162_MASS"), ("mtx-r16q1-s1", "R16_Q1"), ("mtx-r16q1mass-s1", "R16_Q1_MASS"))
UMAP_SHOWN = ("bb", "cc", "qq")  # HANDOFF FIGFIX: the three decays in colour, QCD (27 classes) grey under them
UMAP_GREY = "#C8C8C8"
UMAP_DOT, UMAP_MASS_DOT = 0.6, 0.9        # pt^2: 8,000 jets on a 3.4 cm and on a 4.9 cm panel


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


def draw_figC_umap(path: pathlib.Path) -> None:
    """Appendix: the UMAP of the frozen class token of the four nested sets' models, run 1 of each, the same test jets (_umap_panels); one row,
    a picture without numbers."""
    gap, left, top = 0.35, 0.15, 1.3
    w = (S.PRINT_W - 2 * left - 3 * gap) / 4
    fig = S.figure_cm(S.PRINT_W, top + w + 0.15)
    _umap_panels(fig, UMAP_MODELS, lambda i: (left + i * (w + gap), top, w), UMAP_DOT)
    S.save(fig, path)


def draw_figC_umapmass(path: pathlib.Path) -> None:
    """Appendix (the author, 1 Jan 2027: both figures stay): the same jets for 162 classes (upper row) and 17 classes (lower row), without (left)
    and with (right) the mass target."""
    gap, w, top, row = 0.8, 4.9, 1.3, 0.75                          # row: the next titles
    left = (S.PRINT_W - 2 * w - gap) / 2
    fig = S.figure_cm(S.PRINT_W, top + 2 * w + row + 0.15)
    _umap_panels(fig, UMAP_MASS_MODELS, lambda i: (left + (i % 2) * (w + gap), top + (i // 2) * (w + row), w), UMAP_MASS_DOT)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: X->bb against X->cc
BBCC = "bb_vs_cc"


# ------------------------------------------------------------------ Fig. 5: against training size
SIZE_LOWER_Y = "Label set minus\n188 classes (points)"    # ledger 36; RWD2FIGS: which minus which
SIZE_X_END = 1.5             # ledger 37, part 3: the x axis ends just past the largest training set (RWCFIGS: 1.3 ->
                             # 1.5, room for the dodged markers, SIZE_DODGE_CM)
SIZE_SETS = ("L188", "L162", "R42_Q1", "R16_Q1")     # coordinator 2026-12-11: the nested sets only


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


SIZE_YPAD = 1.0              # blind read 2, A28: pt added to the upper panels' y-label pad (2 puts Fig. C8(b)'s into (a))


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


# ------------------------------------------------------------------ Fig. E3: with and without the mass regression
E3_MASS = ("L162_MASS", "R16_Q1_MASS")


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
    w, left, top = 11.0, 2.4, 2.65            # top: the legend's five rows
    h = 0.58 * w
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
            look = {"color": S.SERIES[row], "linestyle": CURVE_LS[row], "linewidth": S.LW_CURVE,
                    "label": "17 classes, " + LABEL_NAMES[row]}
        else:
            look = {**S.look(base), "linestyle": "--" if base != row else "-", "linewidth": S.LW_CURVE,
                    "label": S.LEGEND[row]}
        m, s = _band(ax, x, have.T, look["color"], line=look)
        low.append(float(np.min(m - s)))
        high.append(float(np.max(m + s)))
    late = []
    for arm in GEN_ARMS:                     # the models with matching: their accuracy on the same labels, or the word
        have = GEN.runs_of(C.P.DATA, arm, "validation")
        look = {"color": V2_SERIES[arm], "linestyle": ":", "linewidth": S.LW_CURVE, "label": GEN.NAMES[arm] + ("" if have else f" ({GEN.AWAITED})")}
        late.append(Line2D([], [], **look))
        if have:
            m, s = _band(ax, np.arange(1, len(have[0]) + 1), np.array(have).T, look["color"], line=look)
            low, high = low + [float(np.min(m - s))], high + [float(np.max(m + s))]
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
    _grey_awaited(S.fig_legend(fig, handles + late, top_cm=S.LEGEND_TOP, ncol=3, columnspacing=1.0, handlelength=1.8))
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


def _log_ticks(ax, lo: float, hi: float, steps=(1, 2, 5), minor: bool = False) -> None:
    """A log x axis from lo to hi, labelled at steps x 10^k in plain numbers (thousands with a comma); minor: a small tick
    at every other whole multiple of a power of ten, by which a log scale is known."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [m * 10 ** k for k in range(-1, 5) for m in steps if lo <= m * 10 ** k <= hi]
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: f"{t:,.0f}" if t >= 1 else f"{t:g}"))
    ax.xaxis.set_minor_locator(ticker.LogLocator(subs=range(1, 10), numticks=100) if minor else ticker.NullLocator())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


RANK_ROWS = {"L188": "188 classes", "L162": "162 classes", "R42_Q1": "43 classes", "R16_Q1": "17 classes",
             "RAND": "17 classes (random)"}      # RW-E (b): the paper's names
ROWS_HEADING = "Pretraining"        # over the row names of Figs. 2 and 5 and the legend of Fig. 4
RANK_DOT, RANK_CAP = 5.0, 1.6


def _rows_heading(fig, left: float, top: float) -> None:
    """ROWS_HEADING over the row names that end left cm from the figure's left edge, its top edge top cm from the top."""
    W, H = fig.get_figwidth() / S.CM, fig.get_figheight() / S.CM
    fig.text((left - 0.12) / W, 1 - top / H, ROWS_HEADING, ha="right", va="top", fontsize=S.LABEL_PT5, fontweight="bold")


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


def draw_figC_labelcurves(path: pathlib.Path) -> None:
    """Appendix (1 Jan 2027): the curves behind Fig. 5 for every label set, columns the frozen networks read with the attentive
    probe and the fine-tuned ones, (a, b) the nested label sets and the random groupings, (c, d) the flavor-boundary groupings
    with 188 and 17 classes as thin references (_boundary)."""
    tests = (("Frozen", big_curves("attentive")), ("Fine-tuned", big_curves("fine-tuned")))
    _boundary(path, [(NESTED_TITLE, tests, NETS, ()), (BOUND_TITLE, tests, BOUND_NETS + BOUND_REFS, BOUND_REFS)])


def _boundary(path: pathlib.Path, rows: list) -> None:
    """Rejection of X->cc against X->bb efficiency, each curve the mean over runs with an SD band, over its ratio to 188
    classes (_pair_curves: only where every run lets at least MIN_BKG background jets through); a set in refs a thin line
    of its mean. rows: (heading or None, two panels (title, curves[, nets, refs]), the row's nets, its refs); every row
    its heading, its own legend and two panels; one y range and one ratio range for all."""
    w, h, rh, gap, left = 6.1, 3.9, 1.7, 1.2, 1.32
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
            _heading(fig, top - head, heading, weight="normal")
        for k, (title, docs, *own) in enumerate(panels):
            n, f = own or (nets, refs)
            ax, rx, v = _pair_curves(fig, left + k * (w + gap), top + leg_of(nets) + 0.6, w, h, rh, docs, BBCC, nets=n,
                                      refs=f)
            S.title(ax, title)
            S.labels(ax, ylabel=None if k else "Charm rejection")
            S.labels(rx, xlabel="Bottom efficiency", ylabel=None if k else "Ratio to\n188 classes")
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


# ================================================================== the five main figures (user 1 Jan 2027)
# Six models in every figure, in one order, with one color, marker and line style each. A readout of a model with
# generator matching is None until all three of its runs are pulled (gen_third): its row or key then says "awaited".
BASE = "BASE"                     # the network without pretraining: random weights when frozen, trained from scratch when fine-tuned
SIX = ("L188", "L188_GEN", "R16_Q1", "R16_Q1_GEN", SS.SSL, BASE)
GEN_ARMS = tuple(GEN.RUNS)
V2_SERIES.update({"L188_GEN": "#A36FD0", "R16_Q1_GEN": "#3FB68B"})      # a lighter purple and a lighter green; CIEDE2000 at
V2_MARKERS.update({"L188_GEN": "P", "R16_Q1_GEN": ">"})                  # least 18 from each other model, color-blind vision included
CURVE_LS.update({"L188_GEN": "--", "R16_Q1_GEN": "-.", SS.SSL: (0, (5, 1.2, 1, 1.2)), BASE: (0, (3, 1.6))})
AWAITED_INK = "#808080"
ROW_NAMES = {"L188": "188 classes", "L188_GEN": GEN.NAMES["L188_GEN"], "R16_Q1": "17 classes", "R16_Q1_GEN": GEN.NAMES["R16_Q1_GEN"],
             SS.SSL: SS.SSL_LABEL}
BASE_NAMES = {"frozen": "random weights", "ft": "trained from scratch"}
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
        runs = {"L188": mem["L188"], "R16_Q1": mem["R16_Q1"], SS.SSL: ssl, BASE: GEN.UNTRAINED}
        out |= {n: mass_runs(r) for n, r in runs.items()}
    else:
        raise SystemExit(f"FATAL: six_values: no readout {readout}")
    if readout in GEN.untrained_late(data):
        out[BASE] = None
    return {n: out[n] for n in SIX}


MASS_SPAN = (16, 24)              # %: the axis of the jet-mass panel until its first file is pulled
MASS_DIR = "mass_meantoken"       # experiments/EVAL: the jet mass from the mean particle token, one file a run


def mass_runs(runs: list) -> list | None:
    """The runs' jet-mass resolution (%) from the mean particle token, None until every one of them is pulled."""
    ps = [C.P.DATA / MASS_DIR / f"{m}.json" for m in runs]
    if not all(p.exists() for p in ps):
        return None
    return [PERCENT * json.loads(p.read_text())["estimators"]["mlp"]["all"]["inclusive"]["resolution"] for p in ps]


def soft_drop_resolution() -> float:
    """The resolution (%) of the measured soft-drop mass on the same test jets; FATAL when a model was tested on others."""
    got = {round(json.loads(p.read_text())["estimators"]["groomed"]["all"]["inclusive"]["resolution"], 9)
           for p in sorted((C.P.DATA / MASS_DIR).glob("*.json")) if p.stem != "summary"}
    if len(got) != 1:
        raise SystemExit(f"FATAL: {MASS_DIR}: {len(got)} values of the soft-drop mass, so the runs' test jets differ")
    return PERCENT * got.pop()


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
        _log_ticks(ax, min(ends) / pad, max(ends) * pad, steps=(1,), minor=True)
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
                          **(dict(marker=marker, markersize=(G.MARKER + 0.8) * (STAR if marker == "*" else 1.0),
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


# ------------------------------------------------------------------ Fig. 3: recognizing the decay
def draw_fig_accuracy(path: pathlib.Path) -> None:
    """Top, points at the largest labeled samples: (a) JetClass-II, attentive probe on the frozen network, (b) JetClass-II
    and (c) JetClass, fine-tuned. Below, fine-tuned accuracy against the number of labeled jets, (d) JetClass-II and
    (e) JetClass, over the difference to the 188-class model of the same seed."""
    unit, gap, top = 0.46, 0.4, 1.5
    w = (S.PRINT_W - SIX_LEFT - 2 * gap - 0.25) / 3
    hp = unit * (SIX_Y[-1] + 1.2)
    y_leg = top + hp + 1.15                       # the curves' legend, three rows
    cw, ch, cl, cg, lh = 5.55, 3.6, 1.6, 1.95, 1.75
    ctop = y_leg + 1.95
    fig = S.figure_cm(S.PRINT_W, ctop + ch + 0.1 + lh + 1.05)
    panels = (("attn", False, "Frozen", "Accuracy (%)"), ("jc2", True, "Fine-tuned", "Accuracy (%)"), ("jc1", True, "Fine-tuned", "Accuracy (%)"))
    axes = [_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, six_values(key), filled, title, xl,
                       "random weights (a) or\ntrained from scratch (b, c)", labels=not k) for k, (key, filled, title, xl) in enumerate(panels)]
    _rows_heading(fig, SIX_LEFT, top - 0.62)
    _span_heading(fig, (axes[0], axes[1]), 0.1, "Task: JetClass-II\n(188 classes)")
    _span_heading(fig, (axes[2],), 0.1, "Task: JetClass\n(10 classes)")
    partial, curves = {}, []
    for k, (task, key, title) in enumerate((("JetClass-II", "jc2", "JetClass-II, fine-tuned"), ("JetClass", "jc1", "JetClass, fine-tuned"))):
        by_net = six_sizes(task, key)
        ns = sorted({n for v in by_net.values() for n in (v or {})})
        ax, rx = _size_axes(fig, cl + k * (cw + cg), ctop, cw, ch, lh, title, (ns[0] / G.SIZE_PAD, ns[-1] * SIZE_X_END), False)
        S.labels(rx, "Number of labeled jets", "Difference\n(points)")
        for net in reversed(SIX):
            if by_net[net] is None or len(by_net[net]) < len(ns):
                partial[net] = GEN.AWAITED if by_net[net] is None else f"fewer jets {GEN.AWAITED}"
            if by_net[net] is None:
                continue
            colour, marker = _six_look(net)
            look = {"color": colour, "linestyle": CURVE_LS[net], "linewidth": S.LW_CURVE, "marker": marker, "markeredgecolor": colour,
                    "markersize": (G.MARKER + 0.5) * (STAR if marker == "*" else 1.0), "markerfacecolor": colour,
                    "zorder": 2.8 if marker == "*" else 2.6}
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


# ------------------------------------------------------------------ Fig. 4: bottom from charm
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
    cw, ch, cl, cg, rh = 5.75, 3.2, 1.6, 1.6, 1.7
    ctop = y_leg + 1.95
    fig = S.figure_cm(S.PRINT_W, ctop + ch + 0.1 + rh + 1.05)
    vals = [six_values("charm_frozen"), six_values("charm_ft")]
    axes = []
    for k in (0, 1):
        axes.append(_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, vals[k], bool(k), ("Frozen", "Fine-tuned")[k], "",
                               "random weights (a) or\ntrained from scratch (b)", labels=not k, log=True))
    lo, hi = (f(a.get_xlim()[i] for a in axes) for i, f in enumerate((min, max)))      # one range: the two tests side by side
    for a in axes:
        _log_ticks(a, lo, hi, steps=(1,), minor=True)
    fig.text((SIX_LEFT + w + gap / 2) / S.PRINT_W, 1 - (top + hp + 0.55) / (fig.get_figheight() / S.CM),
             "Charm rejection at 90% bottom efficiency", ha="center", va="top", fontsize=S.LABEL_PT5)
    _rows_heading(fig, SIX_LEFT, top - 0.62)
    curves = [six_curves("attentive"), six_curves("fine-tuned")]
    cax, crx, cvals = [], [], [10 ** 0.25]
    for k in (0, 1):
        ax, rx, v = _six_curve_panel(fig, cl + k * (cw + cg), ctop, cw, ch, rh, curves[k])
        S.title(ax, ("Frozen", "Fine-tuned")[k])
        S.labels(ax, ylabel=None if k else "Charm rejection")
        S.labels(rx, xlabel="Bottom efficiency", ylabel=None if k else "Ratio to\n188 classes")
        cax, crx, cvals = cax + [ax], crx + [rx], cvals + v
    R._y_range(cax)
    R._ratio_axis(crx, cvals, "log")
    for a in cax:
        a.set_ylim(bottom=0.5)
        a.yaxis.set_major_formatter(ticker.FuncFormatter(lambda t, _: S.pow10(t)))
    awaited = {n: GEN.AWAITED for n in SIX if any(c[n] is None for c in curves)}
    _grey_awaited(S.fig_legend(fig, _six_keys(awaited, markers=False, base="random weights (c) or trained from scratch (d)"),
                               top_cm=y_leg, ncol=2, handlelength=2.6, columnspacing=2.5))
    S.letter_panels(axes + cax)
    _start_at_188(fig)
    for a in cax + crx:
        a.axvline(0.9, **CURVE_REFERENCE, zorder=1.5)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 5: tasks beyond the labels
def draw_fig_unnamed(path: pathlib.Path) -> None:
    """Three tasks beyond the labels, from the mean of the frozen networks' particle tokens: (a) the opening angle of
    the two b quarks of X->bb in ten intervals, (b) the jet mass, (c) X->bs against QCD at 1% background."""
    unit, gap, top = 0.48, 0.4, 1.0
    w = (S.PRINT_W - SIX_LEFT - 2 * gap - 0.25) / 3
    fig = S.figure_cm(S.PRINT_W, top + unit * (SIX_Y[-1] + 1.2) + 1.45)
    kin = json.loads((C.P.DATA / "bb_angle/summary.json").read_text())["class"]["sets"]["kinematics"]["accuracy"]
    dashed = {"color": S.GREY_DARK, "linestyle": "--"}
    panels = (("angle", "Opening angle", "Accuracy (%)", ((PERCENT * float(np.mean(kin)), dashed),)),
              ("mass", "Jet mass", "Resolution (%)\n(lower is better)", ((soft_drop_resolution(), dashed),)),
              ("xbs", r"$X\to bs$", "Signal efficiency at 1%\nbackground efficiency (%)", ()))
    axes = [_six_panel(fig, SIX_LEFT + k * (w + gap), top, w, unit, six_values(key), False, title, xl, "frozen", labels=not k, lines=lines, span=MASS_SPAN)
            for k, (key, title, xl, lines) in enumerate(panels)]
    _rows_heading(fig, SIX_LEFT, top - 0.62)
    S.letter_panels(axes)
    S.save(fig, path)


# ------------------------------------------------------------------ Fig. 6: what in the labels matters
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
    for r, (test, name) in enumerate((("frozen", "Frozen"), ("ft", "Fine-tuned"))):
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
            _log_ticks(ax, min(ends) / pad, max(ends) * pad, steps=(1, 2, 5), minor=True)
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
MAIN = ("fig1_design", "fig_objectives", "fig_accuracy", "fig_charm", "fig_unnamed", "fig_labels")
# (file stem, its drawing, printed width in cm, figcheck's least panel width in cm), in the paper's order
FIGURES = (("fig1_design", draw_fig1, 15.0, 6.1), ("fig_objectives", draw_fig_objectives, 15.0, 6.1), ("fig_accuracy", draw_fig_accuracy, 15.0, 3.3),
           ("fig_charm", draw_fig_charm, 15.0, 5.0), ("fig_unnamed", draw_fig_unnamed, 15.0, 3.3), ("fig_labels", draw_fig_labels, 15.0, 4.5),
           ("figB1_validation", draw_figB1_validation, 15.0, 6.1),
           ("figC_labelcurves", draw_figC_labelcurves, 15.0, 6.1), ("figC_umap", draw_figC_umap, 15.0, 3.3),
           ("figC_umapmass", draw_figC_umapmass, 15.0, 4.8))
# the figure names for the text: \vfig{<stem>} with these labels (the writer's \label), in the paper's order
FIGURE_NAMES = {"fig1_design": "fig:design", "fig_objectives": "fig:objectives", "fig_accuracy": "fig:accuracy", "fig_charm": "fig:charm", "fig_unnamed": "fig:unnamed",
                "fig_labels": "fig:labels", "figB1_validation": "fig:validation",
                "figC_labelcurves": "fig:labelcurves", "figC_umap": "fig:umap", "figC_umapmass": "fig:umapmass"}
# figcheck's panel shapes where they differ from its default: the curve panels with their ratio panels
ASPECT_OF = {"fig_accuracy": (0.3, 1.3), "fig_charm": (0.3, 1.3), "fig_unnamed": (0.5, 1.3), "fig_labels": (0.5, 1.3), "figC_labelcurves": (0.5, 1.3)}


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

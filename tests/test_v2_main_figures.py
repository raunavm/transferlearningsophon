"""The figures of the paper (experiments/FIGS/figstyle/v2_main.py): their list and names, the rules that all of them follow (15 cm
wide, letters of at least 9 pt, one color and one marker for a model, open for frozen and filled for fine-tuned networks, one marker
at a position, mean +- SD over runs and no single runs), and that what each of the five main figures draws is the result it names.
Draws the figures from the committed data."""
import json
import os
import pathlib
import re
import sys

import matplotlib
import matplotlib.colors
import matplotlib.text
import matplotlib.ticker

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/FIGS/figstyle"), str(ROOT / "experiments/FIGS")]
import gen_third as GEN  # noqa: E402
import style_v5 as S  # noqa: E402
import v2_main as V  # noqa: E402

STEMS = ["fig_objectives", "fig_accuracy", "fig_charm", "fig_unnamed", "fig_labels",
         "fig1_design", "figB1_validation", "figC_labelcurves", "figC_umap", "figC_umapmass"]
LABELS = ["fig:objectives", "fig:accuracy", "fig:charm", "fig:unnamed", "fig:labels",
          "fig:design", "fig:validation", "fig:labelcurves", "fig:umap", "fig:umapmass"]
SIX_NAMES = ["188 classes", "188 classes + matching", "17 classes", "17 classes + matching", "self-supervised"]
# words of the code and of earlier drafts that no reader knows
INTERNAL = re.compile(r"partition|scheme|\(nested\)|reassign|checkpoint|one run|seed|\brun [123]\b|generator matching|Sophon|\bL1\d\d\b|R16|R42|(?<!\{)\bSD\b|mass regression", re.I)


@pytest.fixture(scope="module")
def figures():
    """{file stem: the figure as drawn}, caught at the save."""
    caught, save, env = {}, S.save, os.environ.pop(V.SIZES_PREVIEW_ENV, None)
    S.save = lambda fig, path: caught.__setitem__(pathlib.Path(path).stem, fig)
    try:
        with V.names():
            for stem, draw, _, _ in V.FIGURES:
                V.v2_style()
                draw(pathlib.Path(stem))
    finally:
        S.save = save
        if env is not None:
            os.environ[V.SIZES_PREVIEW_ENV] = env
    return caught


def _texts(fig) -> list:
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]


def _panels(fig) -> dict:
    """{letter: panel}."""
    return {m[1]: ax for ax in fig.axes if (m := re.match(r"\(([a-z])\)", ax.get_title()))}


def _marks(ax) -> list:
    """The one-point markers of _bar on ax (not its error bars' caps)."""
    return [ln for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None, "", "|", "_")]


def _drawn_texts(fig) -> list:
    """The texts the figure prints: visible, not empty, and tick labels only inside their axis's view."""
    fig.canvas.draw()
    out = []
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            out += [t for tk in axis.get_major_ticks() if lo - 1e-9 <= tk.get_loc() <= hi + 1e-9
                    for t in (tk.label1, tk.label2) if t.get_visible() and t.get_text().strip()]
    ticks = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for tk in axis.get_major_ticks()
             for t in (tk.label1, tk.label2)}
    return out + [t for t in fig.findobj(matplotlib.text.Text)
                  if id(t) not in ticks and t.get_visible() and t.get_text().strip()]


def _luminance(h: str) -> float:
    lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


# ------------------------------------------------------------------ the list and the rules
def test_the_figures_of_the_list_and_their_names():
    assert [stem for stem, *_ in V.FIGURES] == STEMS and list(V.MAIN) == STEMS[:5]
    assert list(V.FIGURE_NAMES) == STEMS and list(V.FIGURE_NAMES.values()) == LABELS
    tex = "\n".join(p.read_text() for p in sorted((ROOT / "paper/journal/v2").glob("*.tex")) if p.name != "floats.tex")
    used = re.findall(r"\\vfig\{(\w+)\}\{\\(Cap\w+)\}\{(fig:\w+)\}", tex)
    assert {(s, lab) for s, _, lab in used} == set(V.FIGURE_NAMES.items()) and len(used) == len(STEMS)
    assert all(rf"\newcommand{{\{cap}}}" in tex for _, cap, _ in used)


def test_every_figure_follows_the_journals_rules(figures):
    """15 cm wide, no taller than the page, every letter at least 9 pt and inside the figure, legends above or between the panels."""
    for stem in STEMS:
        fig = figures[stem]
        assert fig.get_figwidth() / S.CM == pytest.approx(S.PRINT_W) and getattr(fig, "exact_size", False), stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        r = fig.canvas.get_renderer()
        for t in _drawn_texts(fig):
            assert t.get_fontsize() >= V.MAIN_PT - 1e-6, (stem, t.get_text(), t.get_fontsize())
            b = t.get_window_extent(r)
            assert b.x0 >= -0.5 and b.y0 >= -0.5 and b.x1 <= fig.bbox.width + 0.5 and b.y1 <= fig.bbox.height + 0.5, (stem, t.get_text())
        assert not [ax for ax in fig.axes if ax.get_legend()], stem


def test_the_words_of_the_figures_are_those_of_the_text(figures):
    assert not {stem: hits for stem, fig in figures.items() if (hits := [t for t in _texts(fig) if INTERNAL.search(t)])}
    for stem in ("fig_accuracy", "fig_charm", "fig_unnamed"):
        assert set(SIX_NAMES) <= {" ".join(t.split()) for t in _texts(figures[stem])}, stem


def test_a_model_has_one_color_and_one_marker():
    with V.names():
        looks = {n: V._six_look(n) for n in V.SIX} | {n: (S.SERIES[n], V.LABEL_MARKERS.get(n, S.MARKERS[n])) for n in V.LABEL_ROWS}
        styles = [str(V.CURVE_LS[n]) for n in V.SIX]
    assert len({c for c, _ in looks.values()}) == len(looks) == len({m for _, m in looks.values()}) == 12
    assert len(set(styles)) == len(styles)
    assert [V._six_name(n, "frozen") for n in V.SIX] == [*SIX_NAMES, "untrained network"]


def test_the_colors_of_the_label_sets_run_from_dark_to_light():
    nested = [_luminance(V.V2_SERIES[k]) for k in ("L188", "L162", "R42_Q1", "R16_Q1")]
    assert nested == sorted(nested) and 1.05 / (nested[-1] + 0.05) >= 3.0       # the lightest at least 3 to 1 against white


def test_the_gallery_keeps_its_own_names():
    before = dict(S.LEGEND), dict(S.SERIES), dict(S.MARKERS)
    with V.names():
        assert S.LEGEND["RAND"] == "17 classes (random)" and S.TICK_PT5 == S.LEGEND_PT5 == V.MAIN_PT
    assert (S.LEGEND, S.SERIES, S.MARKERS) == before


def _category_ticks(ax):
    """(axis index 0 = x or 1 = y, tick positions) of ax's category axis (fixed ticks with fixed names), else None."""
    for i, axis in enumerate((ax.xaxis, ax.yaxis)):
        if isinstance(axis.get_major_formatter(), matplotlib.ticker.FixedFormatter):
            return i, np.asarray(axis.get_major_locator().locs, float)
    return None


def test_one_marker_at_a_position_and_no_single_runs(figures):
    seen = 0
    for stem in STEMS:
        for ax in figures[stem].axes:
            assert not [ln for ln in ax.lines if ln.get_gid() == "runs"], stem
            cat = _category_ticks(ax)
            if cat is None or not _marks(ax):
                continue
            i, ticks = cat
            at = [int(np.argmin(np.abs(ticks - float((ln.get_xdata(), ln.get_ydata())[i][0])))) for ln in _marks(ax)]
            assert len(at) == len(set(at)), (stem, ax.get_title(), sorted(at))
            seen += 1
    assert seen == 3 + 2 + 3 + 4        # the panels of points of figures 2, 3, 4 and 5


# ------------------------------------------------------------------ what the main figures draw
def _points(ax) -> dict:
    """{row name: (mean, filled)} of a panel of points."""
    names = dict(zip(ax.yaxis.get_major_locator().locs, ax.yaxis.get_major_formatter().seq))
    return {names[float(ln.get_ydata()[0])]: (float(ln.get_xdata()[0]), ln.get_markerfacecolor() != "white") for ln in _marks(ax)}


def _awaited_rows(ax) -> list:
    return sorted(t.get_position()[1] for t in ax.texts if t.get_text() == GEN.AWAITED)


def _six_check(ax, readout, filled, base):
    vals = V.six_values(readout)
    want = {V._six_name(n, base): (float(np.mean(v)), filled) for n, v in vals.items() if v is not None}
    got = _points(ax)
    assert set(got) == set(want), readout
    for k, (m, f) in want.items():
        assert got[k] == (pytest.approx(m), f), (readout, k)
    assert _awaited_rows(ax) == [y for y, n in zip(V.SIX_Y, V.SIX) if vals[n] is None], readout


def test_fig1_asks_five_questions_about_one_jet(figures):
    texts = [" ".join(t.split()) for t in _texts(figures["fig_objectives"])]
    assert {"188 classes", "17 classes", "matching", "self-supervised", "mass target", "Objective", "Question", "Answer for this jet"} <= set(texts)
    assert sum(t.endswith("?") for t in texts) == 5


def test_figs_2_to_4_draw_each_readout_or_say_awaited(figures):
    base = "untrained (a) or\ntrained from scratch (b, c)"
    p = _panels(figures["fig_accuracy"])
    for letter, readout in zip("abc", ("attn", "jc2", "jc1")):
        _six_check(p[letter], readout, letter != "a", base)
    p = _panels(figures["fig_charm"])
    for letter, readout in zip("ab", ("charm_frozen", "charm_ft")):
        _six_check(p[letter], readout, letter == "b", "untrained (a) or\ntrained from scratch (b)")
    p = _panels(figures["fig_unnamed"])
    for letter, readout in zip("abc", ("angle", "mass", "xbs")):
        _six_check(p[letter], readout, False, "frozen")


def test_an_awaited_model_has_a_gray_name_and_no_line(figures):
    """A model whose runs are not all there keeps its entry in the legend with the word, and no curve in its color is drawn."""
    for stem, late in (("fig_accuracy", {n for n in V.GEN_ARMS for t, k in (("JetClass-II", "jc2"), ("JetClass", "jc1")) if V.six_sizes(t, k)[n] is None}),
                       ("fig_charm", {n for n in V.GEN_ARMS if any(V.six_curves(r)[n] is None for r in ("attentive", "fine-tuned"))})):
        fig = figures[stem]
        words = {t.get_text(): t.get_color() for t in fig.legends[0].get_texts()}
        for n in V.GEN_ARMS:
            assert (words.get(f"{GEN.NAMES[n]} ({GEN.AWAITED})") == V.AWAITED_INK) == (n in late), (stem, n)
        with V.names():
            colors = {n: S.SERIES[n] for n in V.GEN_ARMS}
        for n in late:
            assert not [ln for ax in fig.axes for ln in ax.lines if len(ln.get_xdata()) > 1 and matplotlib.colors.same_color(ln.get_color(), colors[n])], (stem, n)


def test_the_curves_pass_through_the_points_of_figure_3(figures):
    """Figure 3: the curve of a model at 90% bottom efficiency is its point in the upper panel."""
    for readout, key in (("attentive", "charm_frozen"), ("fine-tuned", "charm_ft")):
        curves, points = V.six_curves(readout), V.six_values(key)
        for n in V.SIX:
            if curves[n] is not None:
                eps, rej = curves[n]
                k = int(np.argmin(np.abs(eps - 0.9)))
                assert eps[k] == pytest.approx(0.9) and sorted(rej[:, k]) == pytest.approx(sorted(points[n]), rel=0.02), (readout, n)


def test_fig5_the_label_sets(figures):
    vals = V.label_values()
    for letter, key in zip("abcd", (("frozen", "accuracy"), ("frozen", "charm"), ("ft", "accuracy"), ("ft", "charm"))):
        got = _points(_panels(figures["fig_labels"])[letter])
        assert got == {V.LABEL_NAMES[n]: (pytest.approx(float(np.mean(v))), key[0] == "ft") for n, v in vals[key].items()}, letter
    assert "17 classes, four-quark decays" in _texts(figures["fig_labels"])


# ------------------------------------------------------------------ the appendix figures
def test_figure_a1_groups_come_from_the_label_maps(figures):
    tree = V.fig1_tree()
    assert [col for col, _ in tree] == ["L188", "L162", "R42_Q1", "R16_Q1"]
    assert [[(a, b) for a, b, _ in g] for _, g in tree] == [
        [(i, i) for i in range(8)], [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 7)], [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7)], [(0, 2), (3, 4), (5, 7)]]
    texts = _texts(figures["fig1_design"])
    assert all(n in texts for _, groups in tree for _, _, n in groups)


def test_figure_c1_shows_every_label_set(figures):
    fig = figures["figC_labelcurves"]
    assert sorted(_panels(fig)) == list("abcd") and len(fig.legends) == 2
    names = [" ".join(t.get_text().split()) for leg in fig.legends for t in leg.get_texts()]
    with V.names():
        assert {S.LEGEND[n] for n in V.NETS} <= set(names) and {n for _, n, *_ in V.BOUND_SETS} <= set(names)


@pytest.mark.parametrize("stem, models", [("figC_umap", V.UMAP_MODELS), ("figC_umapmass", V.UMAP_MASS_MODELS)])
def test_the_maps_show_the_same_jets(figures, stem, models):
    fig = figures[stem]
    with V.names():
        assert [ax.get_title() for ax in fig.axes] == [f"({x}) {S.LEGEND[n]}" for x, (_, n) in zip("abcd", models)]
    assert len({V.umap_points(run)["rows_sha256"] for run, _ in V.UMAP_MODELS + V.UMAP_MASS_MODELS}) == 1
    for ax in fig.axes:
        gray, decays = ax.collections
        assert len(gray.get_offsets()) == 2000 and len(decays.get_offsets()) == 3 * 2000 and not len(ax.get_xticks())
        b = ax.get_position()
        assert b.width * fig.get_figwidth() == pytest.approx(b.height * fig.get_figheight())
    with V.names():
        assert [n for _, n in V.UMAP_MODELS] == ["L188", "L162", "R42_Q1", "R16_Q1"] and [n for _, n in V.UMAP_MASS_MODELS] == [
            "L162", "L162_MASS", "R16_Q1", "R16_Q1_MASS"]


# ------------------------------------------------------------------ the numbers of labeled jets, the files
def _complete_sizes(tmp_path, monkeypatch, drop: int = 0):
    """Every row settled and every cell of sizes_row_cells() read (a synthetic read-out), less the last drop cells."""
    B = V.M._rate_builder()
    for t_ in ("jc2b", "jc1"):
        for n in B.SIZES_NEW[t_]:
            monkeypatch.setitem(B.SIZES_ROW_RATE, (t_, n), "1e-3")        # the builder is cached: restored for the next test
            monkeypatch.setitem(B.SIZES_ROW_RATE_SCRATCH, (t_, n), "1e-3")
    monkeypatch.setattr(V.M, "_rate_builder", lambda: B)
    cells = B.sizes_row_cells(with_search=True)
    docs = {}
    for k, c in enumerate(cells[:len(cells) - drop]):
        root, key = c["out"].removeprefix(V.FT_ROOT).split("/", 1)
        docs.setdefault(root, {})[key] = {"accuracy": 0.5 + 1e-4 * k}
    for name, root in (("sizes_metrics.json", "sizes"), ("sizes_search_metrics.json", "sizes_search")):
        (tmp_path / name).write_text(json.dumps({"root": f"/data/results/ft_v2/{root}", "missing": [], "cells": docs.get(root, {})}))
    monkeypatch.setattr(V, "SIZES_METRICS", tmp_path / "sizes_metrics.json")
    monkeypatch.setattr(V, "SIZES_SEARCH_METRICS", tmp_path / "sizes_search_metrics.json")
    return B, cells


def test_the_sizes_come_from_a_complete_readout(tmp_path, monkeypatch):
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    B, cells = _complete_sizes(tmp_path, monkeypatch)
    for task, t_ in V.FT_TASKS.items():
        by_net, final = V.ft_size_runs(task)
        assert final and sorted(by_net["L188"]) == sorted({*B.SIZES_KEPT, *B.SIZES_NEW[t_]})
        for n in B.SIZES_NEW[t_]:
            assert all(len(by_net[net][n]) == 3 for net in (*V.SIZE_SETS, "SCRATCH"))
        c = next(c for c in cells if c["task"] == t_ and c["init"] == "r16q1-s2")
        assert by_net["R16_Q1"][c["n"]]["mtx-r16q1-s2"] == pytest.approx(100 * (0.5 + 1e-4 * cells.index(c)))


def test_a_missing_size_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    _complete_sizes(tmp_path, monkeypatch, drop=1)
    with pytest.raises(SystemExit, match="FATAL.*incomplete"):
        V.ft_size_runs("JetClass")


def test_the_body_font_is_embedded_as_truetype():
    """matplotlib embeds every Type 42 font as TrueType, so the body font must have TrueType outlines (glyf), not CFF."""
    from fontTools.ttLib import TTFont
    from matplotlib import font_manager
    V.v2_style()
    for style, weight in (("normal", "normal"), ("italic", "normal"), ("normal", "bold")):
        path = font_manager.findfont(font_manager.FontProperties(family=S.BODY_FONT, style=style, weight=weight), fallback_to_default=False)
        f = TTFont(path)
        assert "glyf" in f and "CFF " not in f and f["name"].getDebugName(1) == S.BODY_FONT, (style, weight, path)
    assert matplotlib.rcParams["pdf.fonttype"] == 42


def test_the_symbols_can_be_copied_from_the_pdf(tmp_path):
    import fitz
    import matplotlib.pyplot as plt
    import style_v3
    V.v2_style()
    fig = S.figure_cm(8.0, 2.0)
    fig.text(0.05, 0.5, r"$X\to b\bar b$ $\varepsilon_S$ $10^{-2}$ $\ell\nu$")
    style_v3.save(fig, tmp_path / "math")
    text = fitz.open(tmp_path / "math.pdf")[0].get_text()
    assert all(c in text for c in ("→", "ε", "−", "ℓ", "ν")) and "!" not in text, text
    plt.close("all")

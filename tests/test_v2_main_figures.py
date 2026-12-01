"""The paper's main and appendix figures (experiments/FIGS/figstyle/v2_main.py; PI 2026-11-30, ledger 36, part C: the
figures of 8f73f2d1 restored with the listed fixes; ledger 37, its error bars and part 3): the list, the names, the five main figures' rules (15 cm, text at
least 8 pt, no legend block above the panels, colour the label set), each figure's fixes, the appendix figures, and the
render mode that draws them. Draws the figures from the committed data."""
import csv
import importlib.util
import pathlib
import re
import sys

import matplotlib
import matplotlib.patches
import matplotlib.colors
import matplotlib.text

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/FIGS/figstyle"), str(ROOT / "experiments/FIGS")]
import style_v5 as S  # noqa: E402
import v2_main as V  # noqa: E402

# names of the old paper and of the code that no label of the rewrite may show (RW-1, RW-5)
INTERNAL = re.compile(r"partition|random network|checkpoint|direct discriminant|transfer head|"
                      r"\bL1\d\d\b|R16|R42|\+ mass$|\bSD\b|\$R_\{30\}\$")
STEMS = ["fig1_design", "fig2_accuracy", "fig3_classes", "fig5_resonance", "fig4_training_size", "fig_separation",
         "figA_pairs", "figA5"]


@pytest.fixture(scope="module")
def figures():
    """{file stem: the figure as drawn}, caught at the save."""
    caught, save = {}, S.save
    S.save = lambda fig, path: caught.__setitem__(pathlib.Path(path).stem, fig)
    try:
        with V.names():
            for stem, draw, _, _ in V.FIGURES:
                V.v2_style()
                draw(pathlib.Path(stem))
    finally:
        S.save = save
    return caught


def _texts(fig) -> list:
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]


def _panels(fig) -> list:
    return [ax for ax in fig.axes if re.match(r"\([a-z]\) ", ax.get_title())]


def _direct(ax) -> list:
    return [t for t in ax.texts if t.get_gid() == V.DIRECT]


def _lower_share(fig) -> list:
    """Each lower panel's height over its panel's, upper and lower parts together."""
    out = []
    for rx in [a for a in fig.axes if a.get_label() == V.RATIO_LABEL]:
        up = [a for a in fig.axes if a is not rx and a.get_shared_x_axes().joined(a, rx)][0]
        h, rh = up.get_position().height, rx.get_position().height
        out.append(rh / (h + rh))
    return out


def test_the_figures_of_the_list_and_their_names():
    assert [stem for stem, *_ in V.FIGURES] == STEMS and list(V.MAIN) == STEMS[:5]
    assert list(V.FIGURE_NAMES) == STEMS and len(set(V.FIGURE_NAMES.values())) == len(STEMS)
    assert V.FIGURE_NAMES["figA_pairs"] == "fig:pairs"


def test_the_names_are_the_rewrites_and_the_gallery_keeps_its_own():
    before = dict(S.LEGEND)
    marker = S.MARKERS["RAND"]
    with V.names():
        assert S.LEGEND["RAND"] == "17 classes, random grouping" and S.LEGEND["SCRATCH"] == "trained from scratch"
        assert S.MARKERS["RAND"] == V.RAND_MARKER == "P"
    assert S.LEGEND == before and S.MARKERS["RAND"] == marker


def test_no_label_is_an_internal_name_and_no_main_figure_shows_the_flavor_boundaries(figures):
    assert set(figures) == set(STEMS)
    bad = {stem: hits for stem, fig in figures.items() if (hits := [t for t in _texts(fig) if INTERNAL.search(t)])}
    assert not bad
    assert not [s_ for s_ in V.MAIN if s_ in figures and any("boundary" in t for t in _texts(figures[s_]))]


def test_the_main_figures_rules(figures):
    """Ledger 36: 15 cm wide at 1:1, every text at least 8 pt, at most one legend and none above the panels."""
    for stem in [s_ for s_ in V.MAIN if s_ in figures]:
        fig = figures[stem]
        assert round(fig.get_figwidth() / S.CM, 3) == 15.0, stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        small = {round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_fontsize() < 8.0 - 1e-6}
        assert not small, (stem, small)
        assert not fig.legends, stem
        # ledger 37, part 3: Fig. 3 one legend in (b) and one in (c)
        assert sum(ax.get_legend() is not None for ax in fig.axes) <= (2 if stem == "fig3_classes" else 1), stem
    for stem in STEMS[5:]:
        assert stem in figures
        assert figures[stem].get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem


def test_fig1_is_the_pis_figure_with_its_rows_named_by_label_set(figures):
    import fig1_design as F
    texts = {t.get_text(): t for t in figures["fig1_design"].axes[0].texts}
    assert "Fine" not in texts and "Coarse" not in texts
    assert texts["188 classes"].get_color() == F.C[188] and texts["17 classes"].get_color() == F.C[17]
    assert {"(a) Label sets", "(b) Pretraining and use", "Frozen features", "Fine-tuning"} <= set(texts)
    assert not [t for t in texts if len(t.split()) > 5]               # no sentences inside the figure


def test_fig2_points_5pt_capped_bars_over_them_and_the_x_labels(figures):
    fig = figures["fig2_accuracy"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    for ax, (key, n, ds, _) in zip(panels, V.ACC_PANELS):
        vals = V.accuracy_values(key, n, ds)
        parts = [ax] + [o for o in fig.axes if o.get_label() == "<break>" and o.get_shared_x_axes().joined(ax, o)]
        points = [ln for p_ in parts for ln in p_.lines if ln.get_marker() == "o" and len(ln.get_xdata()) == 1]
        assert points and all(ln.get_markersize() == 5.0 for ln in points)
        for mode, filled in (("ft", True), ("probe", False)):
            got = sorted(round(float(ln.get_ydata()[0]), 9) for ln in points
                         if (ln.get_markerfacecolor() != "white") == filled)
            assert got == sorted(round(V.mean_sd(v)[0], 9) for v in vals[mode].values())
        # ledger 37, 1.2: the bars (with caps) above the markers
        for p_ in parts:
            bars = [c for c in p_.collections if type(c).__name__ == "LineCollection"]
            assert bars and min(c.get_zorder() for c in bars) > max(ln.get_zorder() for ln in points)
            caps = [ln for ln in p_.lines if ln.get_marker() in ("_", "|") and ln.get_markersize() > 0]
            assert caps
        assert not [ln for p_ in parts for ln in p_.lines
                    if ln.get_transform() == p_.transData and len(ln.get_xdata()) > 1]
        low = parts[-1]
        assert low.xaxis.label.get_horizontalalignment() == "center" and low.xaxis.label.get_position()[0] == 0.5
        assert [t.get_text() for t in low.get_xticklabels()][-1] == "17 random"
    gaps = np.diff(V.ACC_X)
    assert gaps[-1] > max(gaps[:-1])
    leg = panels[0].get_legend()
    assert [t.get_text() for t in leg.get_texts()] == ["fine-tuned", "linear probe", "trained from scratch"]


def test_fig_a1_one_random_point_mean_and_sd_in_s_and_accuracy(figures):
    fig = figures["fig_separation"]
    ax = [a for a in fig.axes if a.lines][0]
    pts = sorted((round(float(ln.get_xdata()[0]), 6), round(float(ln.get_ydata()[0]), 6)) for ln in ax.lines
                 if len(ln.get_xdata()) == 1)
    want = []
    for key, (s_, acc) in V.separation_points().items():
        x = V.mean_sd(s_)[0] if np.ndim(s_) else s_
        want.append((round(x, 6), round(V.mean_sd(acc)[0], 6)))
    assert pts == sorted(want) and len(pts) == len(V.SEP_ORDER) == 8
    s_rand, _ = V.separation_points()["RAND"]
    assert len(s_rand) == 5
    assert not fig.legends and ax.get_legend() is not None
    marks = {ln.get_markeredgecolor(): ln.get_marker() for ln in ax.lines if len(ln.get_xdata()) == 1}
    assert marks[S.SERIES["RAND"]] == V.RAND_MARKER and list(marks.values()).count(V.RAND_MARKER) == 1
    assert min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()) >= 8.0


def test_fig3_recall_and_the_pairs_in_rej90(figures):
    fig = figures["fig3_classes"]
    a, b, c = _panels(fig)
    assert c.get_title() == "(c) Pairs of classes"
    for ax in (a, b):
        assert all(ln.get_alpha() in (None, 1.0) for ln in ax.lines if len(ln.get_xdata()) == 1)     # none faded
    import gallery_perclass as PC
    assert set(" ".join(t.get_text().split()) for t in b.get_legend().get_texts()) <= set(PC.MERGE_LABEL.values())
    assert a.get_legend() is None
    with V.names():
        assert [t.get_text() for t in c.get_legend().get_texts()] == [S.LEGEND[n] for n in V.NETS]
    assert c.get_xscale() == "log" and c.get_xlabel() == "Rejection at 90% signal efficiency"
    ticks = [t for t in c.get_xticks() if c.get_xlim()[0] <= t <= c.get_xlim()[1]]
    assert ticks and all(abs(np.log10(t) - round(np.log10(t))) < 1e-9 for t in ticks)        # decades only
    assert list(c.yaxis.get_major_formatter().seq) == [V._pair_title(k) for k in V.PAIRS_C]
    marks = [ln for ln in c.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None)]
    vals = V.pair_rej90()
    assert sorted(round(float(ln.get_xdata()[0]), 6) for ln in marks) == sorted(
        round(V.mean_sd(r)[0], 6) for k in vals for r in vals[k].values())
    assert not [t for t in c.texts if isinstance(t, matplotlib.text.Annotation)]           # no arrows
    rand = [ln for ln in marks if ln.get_markeredgecolor() == S.SERIES["RAND"]]
    assert len(rand) == len(V.PAIRS_C) and {ln.get_marker() for ln in rand} == {V.RAND_MARKER}
    assert {ln.get_marker() for ln in marks if ln not in rand}.isdisjoint({V.RAND_MARKER})
    assert not [ln for ln in c.lines if ln.get_gid() == "leader"]
    assert sum(len(r) for k in vals for r in vals[k].values()) == 17 * len(V.PAIRS_C)
    assert all(len(vals[k]["RAND"]) == 5 for k in vals)
    assert min(n for k, d in V.pair_bkg_pass().items() for n in d.values()) >= V.MIN_BKG
    notes = {t.get_text() for t in _direct(c)}
    assert {"one class at 17", "from 43 on", "from 162 on", "partly at 43, one class at 17"} == notes


def test_fig4_resonance_four_curves_and_bands_and_a_lower_panel_of_40_percent(figures):
    fig = figures["fig5_resonance"]
    panels = _panels(fig)
    assert len(panels) == 2
    for ax in panels:
        curves = [ln for ln in ax.lines if ln.get_transform() == ax.transData and len(ln.get_xdata()) > 2]
        assert len(curves) == 4 and len(ax.collections) == 4
        assert ax.get_ylabel() == S.X_EPS
        assert any(np.allclose(ln.get_xdata(), 1e-2) for ln in ax.lines if ln.get_transform() == ax.get_xaxis_transform())
    for rx in [a for a in fig.axes if a.get_label() == V.RATIO_LABEL]:
        assert len(rx.collections) == 4
    assert [t.get_text() for t in panels[0].get_legend().get_texts()] == [S.LEGEND[n] for n in V.XBX_NETS]
    assert np.allclose(_lower_share(fig), 0.4)


def test_fig5_lower_panels_scratch_dashed_and_one_legend(figures):
    fig = figures["fig4_training_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    assert len(lowers) == 2 and all(ax.get_ylabel() == "Difference to\n188 classes (points)" for ax in lowers)
    assert np.allclose(_lower_share(fig), 0.4)
    with V.names():
        assert [t.get_text() for t in panels[0].get_legend().get_texts()] == [S.LEGEND[n] for n in V.SIZE_NETS]
    assert panels[1].get_legend() is None and not fig.texts
    for ax in panels:
        scratch = [ln for ln in ax.lines if ln.get_color() == S.GREY_DARK and len(ln.get_xdata()) > 1]
        assert scratch and all(ln.get_linestyle() == "--" for ln in scratch)
        assert not _direct(ax) and not [ln for ln in ax.lines if ln.get_gid() == "leader"]
        assert 1e6 < ax.get_xlim()[1] <= 1.5e6
    # the lower panels: each label set's mean less the 188-class mean, with that label set's SD only
    key, ds, met, _ = V.SIZE_PANELS[0]
    ref = V.G._tuned("L188")(key, ds, met)[0]
    mine = V.G._tuned("R16_Q1")(key, ds, met)[0]
    ns = sorted(set(ref) & set(mine))
    diff = [V.PERCENT * (V.mean_sd(mine[n])[0] - V.mean_sd(ref[n])[0]) for n in ns]
    line = [ln for ln in lowers[0].lines if ln.get_color() == S.SERIES["R16_Q1"] and len(ln.get_xdata()) > 1][0]
    assert np.allclose(line.get_ydata(), diff)
    band = [c for c in lowers[0].collections if np.allclose(c.get_facecolor()[0][:3],
                                                            matplotlib.colors.to_rgb(S.SERIES["R16_Q1"]))][0]
    ys = band.get_paths()[0].vertices[:, 1]
    sd = [V.PERCENT * V.mean_sd(mine[n])[1] for n in ns]
    assert np.isclose(ys.max() - ys.min(), max(d + s for d, s in zip(diff, sd)) - min(d - s for d, s in zip(diff, sd)))


def test_the_appendix_pair_figure_and_the_validation_figure(figures):
    fig = figures["figA_pairs"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({'abcdef'[i]}) {V.R.PAIR_TITLE[k]}" for i, k in enumerate(V.A_PAIRS)]
    ref = S.SERIES["L188"].lower()
    for ax in panels:
        start = min(float(np.min(ln.get_xdata())) for ln in ax.lines if ln.get_color().lower() == ref)
        assert all(float(np.min(ln.get_xdata())) >= start - 1e-9 for ln in ax.lines if len(ln.get_xdata()) > 1)
    with V.names():
        assert [t.get_text() for leg in fig.legends for t in leg.get_texts()] == [S.LEGEND[n] for n in V.NETS]
    a5 = [ax for ax in figures["figA5"].axes if ax.lines][0]
    assert not [ln for ln in a5.lines if ln.get_marker() == "|"]                        # ledger 37, 1.7
    labels = [t.get_text() for t in a5.get_legend().get_texts()]
    with V.names():
        assert labels == [S.LEGEND[r] for r in V.SUMMARY_ROWS] + [f"last {V.LAST} epochs"]
    assert not figures["figA5"].legends
    assert min(t.get_fontsize() for t in figures["figA5"].findobj(matplotlib.text.Text) if t.get_text().strip()) >= 8.0


def test_the_render_mode_draws_them_all():
    spec = importlib.util.spec_from_file_location("build_render_job_v2figs_t", ROOT / "scripts/build_render_job.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    job = B.SPEC.format(short="abc1234", commit="abc1234" * 5, image=B.IMAGE, pins=B.PINS, tectonic=B.TECTONIC, line=90,
                        **B.V2FIGS)
    assert "name: render-v2figs-abc1234-raunav" in job and "backoffLimit: 0" in job
    assert "python3 experiments/FIGS/figstyle/v2_main.py --check" in job
    assert 'grep -q "^V2 FIGURES COMPLETE" ${OUT}/figures.txt || exit 3' in job
    assert "tectonic -X compile figures_sheet.tex" in job
    sheet = (ROOT / "paper/journal/v2/figures_sheet.tex").read_text()
    assert [m for m in re.findall(r"\\mainfig\{\d+cm\}\{(\w+)\}", sheet)] == [stem for stem, *_ in V.FIGURES]
    for caption in re.findall(r"\\mainfig\{\d+cm\}\{\w+\}\{(.*?)\}\n(?=\\mainfig|\\end)", sheet, re.S):
        assert len(caption.split()) <= 60, caption[:60]      # ledger 36

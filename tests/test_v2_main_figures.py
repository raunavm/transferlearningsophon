"""The paper's main and appendix figures (experiments/FIGS/figstyle/v2_main.py; PI 2026-11-30, ledger 36, part C: the
figures of 8f73f2d1 restored with the listed fixes): the list, the names, the five main figures' rules (15 cm, text at
least 8 pt, no legend block above the panels, colour the label set), each figure's fixes, the appendix figures, and the
render mode that draws them. Draws the figures from the committed data."""
import csv
import importlib.util
import pathlib
import re
import sys

import matplotlib
import matplotlib.patches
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
    with V.names():
        assert S.LEGEND["RAND"] == "17 classes, random grouping" and S.LEGEND["SCRATCH"] == "trained from scratch"
    assert S.LEGEND == before


def test_no_label_is_an_internal_name_and_no_main_figure_shows_the_flavor_boundaries(figures):
    assert set(figures) == set(STEMS)
    bad = {stem: hits for stem, fig in figures.items() if (hits := [t for t in _texts(fig) if INTERNAL.search(t)])}
    assert not bad
    assert not [s_ for s_ in V.MAIN if any("boundary" in t for t in _texts(figures[s_]))]


def test_the_main_figures_rules(figures):
    """Ledger 36: 15 cm wide at 1:1, every text at least 8 pt, at most one legend and none above the panels."""
    for stem in V.MAIN:
        fig = figures[stem]
        assert round(fig.get_figwidth() / S.CM, 3) == 15.0, stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        small = {round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_fontsize() < 8.0 - 1e-6}
        assert not small, (stem, small)
        assert not fig.legends, stem
        assert sum(ax.get_legend() is not None for ax in fig.axes) <= 1, stem
    for stem in STEMS[5:]:
        assert figures[stem].get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem


def test_fig1_is_the_pis_figure_with_its_rows_named_by_label_set(figures):
    import fig1_design as F
    texts = {t.get_text(): t for t in figures["fig1_design"].axes[0].texts}
    assert "Fine" not in texts and "Coarse" not in texts
    assert texts["188 classes"].get_color() == F.C[188] and texts["17 classes"].get_color() == F.C[17]
    assert {"(a) Label sets", "(b) Pretraining and use", "Frozen features", "Fine-tuning"} <= set(texts)
    assert not [t for t in texts if len(t.split()) > 5]               # no sentences inside the figure


def test_fig2_points_without_joining_lines_and_the_random_grouping_apart(figures):
    fig = figures["fig2_accuracy"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    for ax, (key, n, ds, _) in zip(panels, V.ACC_PANELS):
        vals = V.accuracy_values(key, n, ds)
        parts = [ax] + [o for o in fig.axes if o.get_label() == "<break>" and o.get_shared_x_axes().joined(ax, o)]
        points = [ln for p_ in parts for ln in p_.lines if ln.get_marker() == "o" and len(ln.get_xdata()) == 1]
        assert all(ln.get_markersize() == 7.0 for ln in points)
        for mode, filled in (("ft", True), ("probe", False)):
            got = sorted(round(float(ln.get_ydata()[0]), 9) for ln in points
                         if (ln.get_markerfacecolor() != "white") == filled)
            assert got == sorted(round(float(np.mean(v)), 9) for v in vals[mode].values())
        # no line joins two columns: every drawn line in data coordinates is a single point
        assert not [ln for p_ in parts for ln in p_.lines
                    if ln.get_transform() == p_.transData and len(ln.get_xdata()) > 1]
    gaps = np.diff(V.ACC_X)
    assert gaps[-1] > max(gaps[:-1])
    leg = panels[0].get_legend()
    assert [t.get_text() for t in leg.get_texts()] == ["fine-tuned", "linear probe", "trained from scratch"]


def test_separation_figure_draws_the_twelve_label_sets_of_the_build(figures):
    fig = figures["fig_separation"]
    ax = [a for a in fig.axes if a.lines][0]
    pts = sorted((round(float(ln.get_xdata()[0]), 6), round(float(ln.get_ydata()[0]), 6)) for ln in ax.lines
                 if len(ln.get_xdata()) == 1)
    assert pts == sorted((round(s, 6), round(a, 6)) for _, _, s, a, _ in V.separation_rows()) and len(pts) == 12


def test_fig3_recall_solid_with_the_merge_kinds_and_the_pairs_in_rej50(figures):
    fig = figures["fig3_classes"]
    a, b, c = _panels(fig)
    assert c.get_title() == "(c) Pairs of classes"
    for ax in (a, b):
        assert all(ln.get_alpha() in (None, 1.0) for ln in ax.lines if len(ln.get_xdata()) == 1)     # none faded
    import gallery_perclass as PC
    assert set(" ".join(t.get_text().split()) for t in b.get_legend().get_texts()) <= set(PC.MERGE_LABEL.values())
    assert a.get_legend() is None
    assert c.get_xscale() == "log" and c.get_xlabel() == "Rejection at 50% signal efficiency"
    assert list(c.yaxis.get_major_formatter().seq) == [V._pair_title(k) for k in V.PAIRS_C]
    # one filled marker a label set at its Rej50 (a bound at its floor, with an arrow); none open or half-filled
    marks = [ln for ln in c.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None)]
    assert all(ln.get_fillstyle() == "full" and ln.get_markerfacecolor() != "white" for ln in marks)
    rand = {ln.get_markeredgecolor() for ln in marks if ln.get_marker() in (S.MARKERS["RAND_MERGED"], S.MARKERS["RAND"])}
    assert rand == {S.SERIES["RAND"]}                                       # one colour for the random groupings
    rows = {}
    with V.PAIRS_CSV.open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if int(r["n_runs"]):
                bound = int(r["rej50_n_below_min"]) > 0
                rows[r["pair"], r["label_set"]] = float(r["rej50_floor"] if bound else r["rej50_mean"]), bound
    assert sorted(round(float(ln.get_xdata()[0]), 6) for ln in marks) == sorted(round(v, 6) for v, _ in rows.values())
    arrows = [p_ for p_ in c.texts if isinstance(p_, matplotlib.text.Annotation)]
    assert len(arrows) == sum(bound for _, bound in rows.values())
    notes = {t.get_text() for t in _direct(c) if t.get_color() == V.GREY_NOTE}
    assert {"one class at 17", "from 43 on", "from 162 on", "partly at 43, one class at 17"} == notes
    top = {t.get_text() for t in _direct(c) if t.get_color() != V.GREY_NOTE}
    assert top == {"188", "162", "43", "17", "random, merged", "random, apart"}
    assert not [t for t in _texts(fig) if "(" in t and re.search(r"\(\d", t)]     # no brackets with values


def test_fig4_resonance_four_curves_and_a_lower_panel_of_40_percent(figures):
    fig = figures["fig5_resonance"]
    panels = _panels(fig)
    assert len(panels) == 2
    for ax in panels:
        curves = [ln for ln in ax.lines if ln.get_transform() == ax.transData and len(ln.get_xdata()) > 2]
        assert len(curves) == 4
        assert ax.get_ylabel() == S.X_EPS
        assert any(np.allclose(ln.get_xdata(), 1e-2) for ln in ax.lines if ln.get_transform() == ax.get_xaxis_transform())
    assert [t.get_text() for t in panels[0].get_legend().get_texts()] == [S.LEGEND[n] for n in V.XBX_NETS]
    assert np.allclose(_lower_share(fig), 0.4)


def test_fig5_lower_panels_scratch_dashed_and_the_lines_named_at_their_end(figures):
    fig = figures["fig4_training_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    assert len(lowers) == 2 and all(ax.get_ylabel() == "Difference to\n188 classes (points)" for ax in lowers)
    assert np.allclose(_lower_share(fig), 0.4)
    for ax in panels:
        scratch = [ln for ln in ax.lines if ln.get_color() == S.GREY_DARK and len(ln.get_xdata()) > 1
                   and ln.get_linestyle() != "None" and ln.get_gid() != "leader"]
        assert scratch and all(ln.get_linestyle() == "--" for ln in scratch)
        names = [t.get_text() for t in _direct(ax)]
        assert sorted(names) == sorted(V.SIZE_END.values())
        assert all(t.get_position()[0] > max(ln.get_xdata()[-1] for ln in ax.lines if len(ln.get_xdata()) > 1)
                   for t in _direct(ax))


def test_the_appendix_pair_figure_and_the_validation_epochs(figures):
    fig = figures["figA_pairs"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({'abcdef'[i]}) {V.R.PAIR_TITLE[k]}" for i, k in enumerate(V.A_PAIRS)]
    ref = S.SERIES["L188"].lower()
    for ax in panels:
        start = min(float(np.min(ln.get_xdata())) for ln in ax.lines if ln.get_color().lower() == ref)
        assert all(float(np.min(ln.get_xdata())) >= start - 1e-9 for ln in ax.lines if len(ln.get_xdata()) > 1)
    a5 = [ax for ax in figures["figA5"].axes if ax.lines][0]
    chosen = V.chosen_epochs()
    ticks = [ln for ln in a5.lines if ln.get_marker() == "|"]
    runs = V.M._pooled(V.C.RUNS)
    assert sorted(int(ln.get_xdata()[0]) for ln in ticks) == sorted(chosen[m] + 1 for r in V.SUMMARY_ROWS for m in runs[r])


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

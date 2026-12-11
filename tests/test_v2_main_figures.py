"""The paper's main and appendix figures (experiments/FIGS/figstyle/v2_main.py; PI 2026-11-30, ledger 36, part C: the
figures of 8f73f2d1 restored with the listed fixes; ledger 37, its error bars; ledger 38, section C of
docs/REVIEW_38_final_fb0166f.md): the list, the names, the five main figures' rules (15 cm, text at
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
STEMS = ["fig1_design", "fig2_accuracy", "fig3_classes", "fig5_resonance", "fig4_training_size", "figA_pairs",
         "figA5"]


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


def _paper_series() -> dict:
    """The colours the paper's figures are drawn in (V.names()), not the results book's."""
    with V.names():
        return dict(S.SERIES)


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
    assert "fig_separation" not in V.FIGURE_NAMES                         # ledger 38, A8.1: Fig. A1 removed


def test_the_names_are_the_rewrites_and_the_gallery_keeps_its_own():
    before, series, markers = dict(S.LEGEND), dict(S.SERIES), dict(S.MARKERS)
    with V.names():
        assert S.LEGEND["RAND"] == "17 classes, random grouping" and S.LEGEND["SCRATCH"] == "trained from scratch"
        assert S.MARKERS["RAND"] == V.RAND_MARKER == "D"                  # user 2026-12-11: a diamond, not a plus
        assert all(S.MARKERS[k] == "o" for k in ("L188", "L162", "R42_Q1", "R16_Q1"))
        assert {k: S.SERIES[k] for k in V.V2_SERIES} == V.V2_SERIES       # user 2026-12-11, Option A
        assert S.SERIES["L162_MASS"] == S.tint(V.V2_SERIES["L162"])
    assert S.LEGEND == before and S.SERIES == series and S.MARKERS == markers   # the results book keeps its own


def test_the_label_set_colours_run_dark_to_light():
    """User 2026-12-11 (Option A): 188, 162, 43, 17 classes in order of lightness, the random groupings apart."""
    def lum(h):
        lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in
               (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    nested = [lum(V.V2_SERIES[k]) for k in ("L188", "L162", "R42_Q1", "R16_Q1")]
    assert nested == sorted(nested) and len(set(V.V2_SERIES.values())) == 5


def test_no_label_is_an_internal_name_and_no_main_figure_shows_the_flavor_boundaries(figures):
    assert set(figures) == set(STEMS)
    bad = {stem: hits for stem, fig in figures.items() if (hits := [t for t in _texts(fig) if INTERNAL.search(t)])}
    assert not bad
    assert not [s_ for s_ in V.MAIN if any("boundary" in t for t in _texts(figures[s_]))]


def test_the_main_figures_rules(figures):
    """15 cm wide at 1:1, every text at least 8 pt, legends inside the panels."""
    for stem in V.MAIN:
        fig = figures[stem]
        assert round(fig.get_figwidth() / S.CM, 3) == 15.0, stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        small = {round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_fontsize() < 8.0 - 1e-6}
        assert not small, (stem, small)
        assert not fig.legends or stem == "fig4_training_size", stem     # Fig. 5: one block above (coordinator)
    for stem in STEMS[5:]:
        assert figures[stem].get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        assert not figures[stem].legends, stem                              # ledger 38: Fig. C1's legend in a panel


def test_fig1_a_schematic_with_the_label_sets_as_blocks(figures):
    """User 2026-12-11: a schematic with little text. (c) one cell a class, all 188; each nested set's groups contiguous
    blocks (188, 162, 43, 17 of them), the random grouping's 17 groups scattered; QCD one block from 162 classes on."""
    fig = figures["fig1_design"]
    texts = _texts(fig)
    order, rows, fams = V.fig1_strip()
    assert len(order) == len(set(order)) == 188
    assert [r[0] for r in rows] == [name for _, name in V.FIG1_ROWS]
    for (name, key, runs), want in zip(rows, (188, 162, 43, 17, None)):
        assert [k for k, _, _ in runs] == list(np.cumsum([0] + [n for _, n, _ in runs[:-1]]))   # the runs tile
        assert sum(n for _, n, _ in runs) == 188
        if want:                                                       # nested: one block a group
            assert len(runs) == want, name
        else:                                                          # random: 17 groups, scattered
            assert len({c for *_, c in runs}) == 17 and len(runs) > 100
        assert runs[-1][2] == V.FIG1_GROUP_COLOURS[-1]                 # QCD last, grey
        assert runs[-1][1] == (1 if name == "188" else 27)
    assert [(n, k) for n, _, k in fams] == [("2 prongs", 15), ("3 prongs", 64), ("4 prongs", 82), ("QCD", 27)]
    assert {"(a) Pretraining", "(b) Use on a new task", "Particle\nTransformer", "linear probe", "fine-tuning",
            "new layers"} <= set(texts)
    assert all(name in texts for _, name in V.FIG1_ROWS)
    assert sum(len(t.split()) for t in texts) <= 50, texts              # a schematic: few words
    assert round(fig.get_figheight() / S.CM, 1) <= 7.0


def test_fig2_accuracy_of_each_label_set(figures):
    """User 2026-12-11: plain accuracy at 10^6 jets, one marker a label set at its tick (no offsets, no connectors), mean
    and SD over runs; each dataset's two panels share their range and every panel spans the same number of points."""
    fig = figures["fig2_accuracy"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({l}) {t}, {m}" for l, (m, t) in zip(
        "abcd", [(m, t) for _, m, _ in V.ACC_ROWS for t in V.ACC_TASKS])]
    runs = V.size_runs()
    colours = _paper_series()
    spans = set()
    for k, ax in enumerate(panels):
        (mode, name, filled), task = V.ACC_ROWS[k // 2], V.ACC_TASKS[k % 2]
        means = [ln for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() in ("o", "D")]
        assert len(means) == len(V.ACC_SETS)                              # one marker a label set, no runs
        assert all((ln.get_markerfacecolor() != "white") == filled for ln in means)
        got = {float(ln.get_xdata()[0]): (float(ln.get_ydata()[0]), ln.get_markeredgecolor(), ln.get_marker())
               for ln in means}
        assert sorted(got) == sorted(V.ACC_X)                             # every marker on its own tick
        for x, net in zip(V.ACC_X, V.ACC_SETS):
            y, colour, marker = got[x]
            assert np.isclose(y, np.mean(list(runs[(task, name, V.ACC_N, net)].values())), atol=1e-9), (task, mode, net)
            assert colour == colours[net] and marker == ("D" if net == "RAND" else "o")
        lo, hi = ax.get_ylim()
        spans.add(round(hi - lo, 9))
        assert (lo, hi) == V.accuracy_ylims()[task]
        for x, net in zip(V.ACC_X, V.ACC_SETS):                          # every bar inside the frame
            m, s_ = V.mean_sd(list(runs[(task, name, V.ACC_N, net)].values()))
            assert lo < m - s_ and m + s_ < hi
        scratch = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
        sc = list(runs[(task, "fine-tuned", V.ACC_N, "SCRATCH")].values())      # one network, in both rows
        assert len(scratch) == 1 and np.isclose(scratch[0].get_ydata()[0], np.mean(sc))
        assert [t.get_text() for t in ax.get_xticklabels()] == list(V.ACC_TICKS)
        assert ax.get_xlabel() == V.ACC_XLABEL                            # every panel labels its x axis (user)
        assert bool(ax.get_ylabel()) == (k % 2 == 0)
    assert len(spans) == 1                                                # one span for every panel
    assert V.accuracy_ylims()["JetClass-II"] == panels[2].get_ylim() and \
        V.accuracy_ylims()["JetClass"] == panels[3].get_ylim()
    assert "Change from 188 classes (points)" not in _texts(fig)
    legends = [ax.get_legend() for ax in panels]                         # one legend, inside (b)
    assert [k for k, lg in enumerate(legends) if lg] == [V.ACC_LEGEND_PANEL]
    assert [t.get_text() for t in legends[V.ACC_LEGEND_PANEL].get_texts()] == ["linear probe", "fine-tuned",
                                                                               "trained from scratch"]


def test_no_figure_draws_single_runs(figures):
    """PI 2026-12-10: mean +- SD over runs and nothing else; no run dots in any figure."""
    import inspect
    assert "runs_size" not in inspect.signature(V._bar).parameters
    for stem, fig in figures.items():
        assert not [ln for ax in fig.axes for ln in ax.lines if ln.get_gid() == "runs"], stem


def test_fig3ab_merge_types_counts_and_mean_change_as_e1(figures):
    fig = figures["fig3_classes"]
    a, b, c = _panels(fig)
    import v2_rev38 as RV
    rec, kind = V.recall_runs()
    for ax, arm in ((a, "R42_Q1"), (b, "R16_Q1")):
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        summ = V.merge_summary(arm, rec, kind)
        assert labels == [f"{V.MERGE_LOOK[t][0]} ({n}): {m:+.1f}".replace("-", "$-$") for t, (n, m) in summ.items()]
        assert sum(n for n, _ in summ.values()) == 188
        assert ax.xaxis.label.get_position()[0] == 0.5 and ax.yaxis.label.get_position()[1] == 0.5
    summ = V.merge_summary("R42_Q1", rec, kind)
    assert summ["Lepton"][0] == 34 and round(summ["Lepton"][1], 1) == -16.5          # E1, ledger 38.1
    assert summ["Quark"][0] == 67 and summ["Both"][0] == 44
    # no merge type shares a colour or a shape with a label set (viewer round 1)
    assert not {v[1].lower() for v in V.MERGE_LOOK.values()} & {_paper_series()[k].lower() for k in V.NETS}
    with V.names():
        used = {S.MARKERS[k] for k in V.NETS} | {"X", "s", "o"}
    assert not {v[2] for v in V.MERGE_LOOK.values()} & used
    assert a.get_legend().get_title().get_text().endswith("(points)")


def test_fig3c_ratio_to_188_on_one_line_a_row(figures):
    fig = figures["fig3_classes"]
    c = _panels(fig)[2]
    assert c.get_xscale() == "log" and np.allclose(c.get_xlim(), V.PAIR_XLIM)
    assert any(np.allclose(ln.get_xdata(), 1.0) for ln in c.lines if ln.get_transform() == c.get_xaxis_transform())
    vals = V.pair_rej90()
    marks = [ln for ln in c.lines if len(ln.get_xdata()) == 1 and ln.get_gid() != "runs"
             and ln.get_marker() not in ("None", None)]
    assert len(marks) == len(V.PAIRS_C) * len(V.PAIR_SETS)
    # every label set its own lane, the same in every row (coordinator's look): no marker covers another
    for ln in marks:
        y = float(ln.get_ydata()[0])
        net = [n for n in V.PAIR_SETS if _paper_series()[n] == ln.get_markeredgecolor()][0]
        assert np.isclose(y - round(y), V.pair_lane(V.PAIR_SETS.index(net)))
    assert V.PAIR_LANE / 2.54 * 72 > V.PAIR_DOT                           # lanes farther apart than a marker
    for ln in marks:
        i = int(round(float(ln.get_ydata()[0])))
        net = [n for n in V.PAIR_SETS if _paper_series()[n] == ln.get_markeredgecolor()][0]
        assert np.isclose(float(ln.get_xdata()[0]), V.mean_sd(V.pair_ratio_runs(vals, V.PAIRS_C[i], net))[0])
    ref = [t.get_text() for t in _direct(c) if t.get_color() == _paper_series()["L188"]]
    import make_tables as MT
    want = []
    for k in V.PAIRS_C:            # Table C1's cell: the build's formatter on the same runs, the mean alone
        r = list(vals[k]["L188"].values())
        want.append(MT.fmt_pm(np.mean(r), np.std(r, ddof=1)).split("\\,$\\pm$")[0].replace("{,}", ","))
    assert ref[:len(V.PAIRS_C)] == want and ref[0] == "1,470"
    notes = [t.get_text() for t in _direct(c) if t.get_color() == V.GREY_NOTE]
    assert notes.count(V.QCD_NOTE) == 3 and "from 162 on" not in notes and "one class from 43 on" in notes
    with V.names():
        assert [t.get_text() for t in c.get_legend().get_texts()] == [S.LEGEND[n] for n in V.PAIR_SETS]
    assert min(n for d in V.pair_bkg_pass().values() for n in d.values()) >= V.MIN_BKG


def test_fig4_random_groupings_and_tall_ratio_panels(figures):
    fig = figures["fig5_resonance"]
    panels = _panels(fig)
    assert len(panels) == 2
    for ax in panels:
        curves = [ln for ln in ax.lines if ln.get_transform() == ax.transData and len(ln.get_xdata()) > 2]
        assert len(curves) == 5 and len(ax.collections) == 5
    ratios = [a for a in fig.axes if a.get_label() == V.RATIO_LABEL]
    assert len(ratios) == 2 and all(len(rx.collections) == 5 for rx in ratios)
    assert all(s_ >= 0.5 - 1e-9 for s_ in _lower_share(fig))                    # ledger 38: at least half
    with V.names():
        assert [" ".join(t.get_text().split()) for t in panels[0].get_legend().get_texts()] == [
            S.LEGEND[n] for n in V.XBX_NETS]


def test_fig5_probes_and_paired_lower_panels(figures):
    fig = figures["fig4_training_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    assert len(lowers) == 2 and np.allclose(_lower_share(fig), 0.4)
    for ax, rx, (task, _) in zip(panels, lowers, V.SIZE_TASKS):
        dashed = [ln for ln in ax.lines if ln.get_linestyle() == "--" and len(ln.get_xdata()) > 1]
        assert any(ln.get_markerfacecolor() == "white" for ln in dashed)               # the probes, open and dashed
        assert 1e6 < ax.get_xlim()[1] <= 1.5e6
        # the lower panel of 17 classes, fine-tuned: per-seed differences to 188 classes, mean
        line = [ln for ln in rx.lines if ln.get_color() == _paper_series()["R16_Q1"] and ln.get_linestyle() == "-"][0]
        diffs = V.size_diff_series(task, "fine-tuned", "R16_Q1")
        assert np.allclose(line.get_ydata(), [np.mean(diffs[n]) for n in sorted(diffs)])
    # fine-tuned JetClass-II at 10^4 and 10^5 does not exist for the random groupings: one point
    assert sorted(V.size_series("JetClass-II", "fine-tuned", "RAND")) == [1_000_000]
    with V.names():
        labels = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
        assert labels[:5] == [S.LEGEND[n] for n in V.SIZE_SETS]
        # viewer round 2: three columns, the label sets in the first two and the line styles together in the third
        assert labels[5:] == ["", "fine-tuned", "linear probe", S.LEGEND["SCRATCH"]] and fig.legends[0]._ncols == 3
    assert len(fig.legends) == 1 and all(ax.get_legend() is None for ax in panels) and not fig.texts
    # (a)'s y range is the data's (no room kept for a legend)
    lo = min(float(np.min(ln.get_ydata())) for ln in panels[0].lines if len(ln.get_xdata()) > 1)
    assert panels[0].get_ylim()[0] > lo - 0.2 * (panels[0].get_ylim()[1] - lo)


def test_the_appendix_figures(figures):
    fig = figures["figA_pairs"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({'abcdef'[i]}) {V.R.PAIR_TITLE[k]}" for i, k in enumerate(V.A_PAIRS)]
    ref = _paper_series()["L188"].lower()
    for ax in panels:
        start = min(float(np.min(ln.get_xdata())) for ln in ax.lines if ln.get_color().lower() == ref)
        assert all(float(np.min(ln.get_xdata())) >= start - 1e-9 for ln in ax.lines if len(ln.get_xdata()) > 1)
    assert not fig.legends and panels[V.C1_LEGEND_PANEL].get_legend() is not None
    a5 = [ax for ax in figures["figA5"].axes if ax.lines][0]
    assert not [ln for ln in a5.lines if ln.get_marker() == "|"]
    labels = [t.get_text() for t in a5.get_legend().get_texts()]
    with V.names():
        assert labels == [S.LEGEND[r] for r in V.SUMMARY_ROWS] + [f"last {V.LAST} epochs"]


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

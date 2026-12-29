"""The paper's main and appendix figures (experiments/FIGS/figstyle/v2_main.py; PI 2026-11-30, ledger 36, part C: the
figures of 8f73f2d1 restored with the listed fixes; ledger 37, its error bars; ledger 38, section C of
docs/REVIEW_38_final_fb0166f.md): the list, the names, the five main figures' rules (15 cm, text at
least 8 pt, no legend block above the panels, colour the label set), each figure's fixes, the appendix figures, and the
render mode that draws them (coordinator 2026-12-11: five main figures and nine appendix figures). Draws the
figures from the committed data."""
import csv
import importlib.util
import json
import os
import pathlib
import re
import sys

import matplotlib
import matplotlib.patches
import matplotlib.colors
import matplotlib.text
import matplotlib.ticker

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
# coordinator 2026-12-11: the five main figures (DECISIONS RW-3) in reading order, then the appendix's
STEMS = ["fig1_design", "fig2_rankings", "fig3_boundary", "fig4_finetune", "fig5_transfer",   # HANDOFF RWDFIGS
         "figB1_validation", "figE4_probe_scaling", "figC_boundary_attentive", "figC1_pairs", "fig4_umap",      # RWGFIGS: what the paper needs;
         "fig7_resonance", "figE3_mass_size", "figE5_umap_mass"]     # 29 Dec: the resonance curves in, mass resolution (table E2) out
RELEASE = ["figC3_confusion", "figE2_massdiff",          # HANDOFF RWFIGS: to the data release, still drawn
           "figC8_benchmarks_size",                     # -ca 15 Dec (user RW-C 2c)
           "fig2_accuracy_pair", "fig2_accuracy", "figE1_mass", "fig9_size", "fig8_jetclass",    # RWD2FIGS
           "figC2_flavor",                                                                      # RWEFIGS (now Fig. 3b)
           "fig3_merges", "fig5_bbcc"]     # RWGFIGS 5 (C1 pairs, E4, E1 back in the paper, user 18 Dec)
LABELS = ["fig:design", "fig:rankings", "fig:boundary", "fig:finetune", "fig:transfer",
          "fig:validation", "fig:probescaling", "fig:attentiveboundary", "fig:otherpairs", "fig:umap", "fig:resonancecurves", "fig:masssize",
          "fig:umapmass"]
N_MAIN = 5


@pytest.fixture(scope="module")
def figures():
    """{file stem: the figure as drawn}, caught at the save; the size figures final from the committed read-outs, so
    without MLST_SIZES_PREVIEW (HANDOFF FINALFIGS; test_the_size_figures_stop_outside_a_draft checks the stop)."""
    caught, save, env = {}, S.save, os.environ.pop(V.SIZES_PREVIEW_ENV, None)
    S.save = lambda fig, path: caught.__setitem__(pathlib.Path(path).stem, fig)
    try:
        with V.names():
            for stem, draw, _, _ in V.FIGURES + V.RELEASE:
                V.v2_style()
                draw(pathlib.Path(stem))
    finally:
        S.save = save
        if env is not None:
            os.environ[V.SIZES_PREVIEW_ENV] = env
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
    assert [stem for stem, *_ in V.FIGURES] == STEMS and list(V.MAIN) == STEMS[:N_MAIN]
    assert list(V.FIGURE_NAMES) == STEMS and list(V.FIGURE_NAMES.values()) == LABELS
    assert [stem for stem, *_ in V.RELEASE] == RELEASE and not set(RELEASE) & set(V.FIGURE_NAMES)
    assert not {"fig3_classes", "figA_pairs", "figA5", "fig4_training_size", "fig5_resonance"} & set(V.FIGURE_NAMES)


def test_the_names_are_the_rewrites_and_the_gallery_keeps_its_own():
    before, series, markers = dict(S.LEGEND), dict(S.SERIES), dict(S.MARKERS)
    with V.names():
        assert S.LEGEND["RAND"] == "17 classes (random)" and S.LEGEND["SCRATCH"] == "trained from scratch"
        assert S.MARKERS["RAND"] == V.RAND_MARKER == "D"                  # user 2026-12-11: a diamond, not a plus
        assert [S.MARKERS[k] for k in ("L188", "L162", "R42_Q1", "R16_Q1")] == ["o", "s", "^", "v"]    # RW-D
        assert S.TICK_PT5 == S.LEGEND_PT5 == V.MAIN_PT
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
    assert set(figures) == set(STEMS + RELEASE)
    bad = {stem: hits for stem, fig in figures.items() if (hits := [t for t in _texts(fig) if INTERNAL.search(t)])}
    assert not bad
    # RW-D: the flavor-boundary groupings are Fig. 3; no other main figure shows them
    own = {name for _, name, _, _ in V.BOUND_SETS}
    assert [s_ for s_ in V.MAIN if own & set(_texts(figures[s_]))] == ["fig3_boundary"]


def test_the_figures_rules(figures):
    """Every figure 15 cm wide at 1:1, no taller than the page, every text at least 8 pt; its legend one block above
    the panels, none inside a panel (coordinator 2026-12-11); Fig. 1 needs none."""
    for stem in STEMS:
        fig = figures[stem]
        assert round(fig.get_figwidth() / S.CM, 3) == 15.0, stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        small = {round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_fontsize() < 8.0 - 1e-6}
        assert not small, (stem, small)
        assert not [ax for ax in fig.axes if ax.get_legend()], stem
        # RWD2FIGS: Figs. 4 and 5 also key their panel (c)'s open/filled markers above it
        assert len(fig.legends) == {"fig1_design": 0, "fig3_boundary": 2}.get(stem, 1), stem       # 29 Dec: a legend a row
        if fig.legends and stem != "fig5_transfer":                 # its key stands over the recall panels
            box = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
            top = max(ax.get_position().y1 for ax in fig.axes) * fig.bbox.height
            assert box.y0 >= top - 1.0 and box.x0 >= 0 and box.x1 <= fig.bbox.width + 1.0, stem


def test_fig1_the_label_sets_as_a_tree_over_real_jets(figures):
    """User 2026-12-11: one panel like Hong et al.'s Fig. 1. Eight real jets with their 188-class names; below them a row
    a label set, its groups read from the label map: QCD merged at 162, lepton flavour at 43, the quark flavours at 17."""
    fig = figures["fig1_design"]
    texts = _texts(fig)
    tree = V.fig1_tree()
    assert [col for col, _ in tree] == ["L188", "L162", "R42_Q1", "R16_Q1"]
    assert [[(a, b) for a, b, _ in g] for _, g in tree] == [
        [(i, i) for i in range(8)],
        [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 7)],
        [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7)],
        [(0, 2), (3, 4), (5, 7)]]
    rows = {r["class_name"]: r for r in csv.DictReader(V.LABEL_MAP.open())}
    for jet, absorbed in (("bb", ("bc", "bq")), ("cc", ("cs", "cq")), ("qq", ("ss", "sq", "gg"))):
        same = {c for c, r in rows.items() if r["R42_Q1"] == rows[f"label_X_{jet}"]["R42_Q1"] and c.count("_") == 2}
        assert same == {f"label_X_{c}" for c in (jet,) + absorbed}       # the 43-class names list the whole group
    jets = json.loads(V.FIG1_JETS_JSON.read_text())
    for key, cls, _ in V.FIG1_JETS:
        j = jets[key]
        assert rows[cls]["jet_label"] and len(j["x"]) == len(j["y"]) == len(j["pt"]) > 0
        assert len(j["products"]) == {"QCD_bb": 2, "QCD_c": 1, "QCD_light": 0}.get(key, 2)
    for _, groups in tree:
        assert all(n in texts for _, _, n in groups)
    assert {"188 classes", "162 classes", "43 classes", "17 classes"} <= set(texts)
    assert sum(len(t.split()) for t in texts) <= 80, texts
    # RWGFIGS 1 (user RW-G): no notes beside the links, every link thin grey, the row names black
    ax = fig.axes[0]
    assert not [t for t in ax.texts if t.get_gid() == V.DIRECT]
    assert not [t for t in texts if "merged" in t or "with" in t]
    assert {(matplotlib.colors.to_hex(ln.get_color()), ln.get_linewidth()) for ln in ax.lines} == {
        (V.FIG1_LINK, V.FIG1_LW)} and V.FIG1_LW <= 0.8              # user RW-G: thin and grey
    assert "Label set" in texts
    assert all(matplotlib.colors.to_hex(t.get_color()) == "#000000" for t in ax.texts if t.get_text().endswith("classes"))
    assert round(fig.get_figheight() / S.CM, 1) <= 7.0         # user 18 Dec: (a) only, (b) dropped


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
        means = _marks(ax)                                    # RW-D: each set its own shape
        assert len(means) == len(V.ACC_SETS)                              # one marker a label set, no runs
        assert all((ln.get_markerfacecolor() != "white") == filled for ln in means)
        got = {float(ln.get_xdata()[0]): (float(ln.get_ydata()[0]), ln.get_markeredgecolor(), ln.get_marker())
               for ln in means}
        assert sorted(got) == sorted(V.ACC_X)                             # every marker on its own tick
        for x, net in zip(V.ACC_X, V.ACC_SETS):
            y, colour, marker = got[x]
            assert np.isclose(y, np.mean(list(runs[(task, name, V.ACC_N, net)].values())), atol=1e-9), (task, mode, net)
            assert colour == colours[net] and marker == V.V2_MARKERS[net]       # RW-D: each set its own shape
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
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["linear probe", "fine-tuned",
                                                                   "trained from scratch", "17 classes (random)"]
    assert fig.legends[0].legend_handles[3].get_marker() == "D"          # blind read 1, A33: the diamond explained
    assert fig.legends[0].legend_handles[3].get_fillstyle() == "left"    # blind read 2, A26: neither open nor filled


def test_fig2_pair_probe_open_and_fine_tuned_filled_in_two_panels(figures):
    """HANDOFF RWFIGS (1): (a) JetClass-II, (b) JetClass; at each label set's tick the linear probe (open) left and the
    fine-tuned model (filled) right by PAIR_DODGE, the mean of the runs; the 2x2's y-ranges; the scratch line; every
    pair of markers in a panel apart by more than a marker's width at print size."""
    fig = figures["fig2_accuracy_pair"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({l}) {t}" for l, t in zip("ab", V.ACC_TASKS)]
    runs = V.size_runs()
    for ax, task in zip(panels, V.ACC_TASKS):
        assert ax.get_ylim() == V.accuracy_ylims()[task]
        means = _marks(ax)                                    # RW-D: each set its own shape
        assert len(means) == 2 * len(V.ACC_SETS)
        got = {round(float(ln.get_xdata()[0]), 9): ln for ln in means}
        for x, net in zip(V.ACC_X, V.ACC_SETS):
            for (mode, name, filled), dx in zip(V.ACC_ROWS, (-V.PAIR_DODGE, V.PAIR_DODGE)):
                ln = got[round(x + dx, 9)]
                assert (ln.get_markerfacecolor() != "white") == filled
                assert np.isclose(ln.get_ydata()[0], np.mean(list(runs[(task, name, V.ACC_N, net)].values())))
        pts = ax.transData.transform([(ln.get_xdata()[0], ln.get_ydata()[0]) for ln in means]) / fig.dpi * 72
        d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
        assert d[~np.eye(len(pts), dtype=bool)].min() > V.ACC_DOT + V.ACC_MEW        # pt: no two markers overlap
        scratch = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
        assert len(scratch) == 1 and np.isclose(
            scratch[0].get_ydata()[0], np.mean(list(runs[(task, "fine-tuned", V.ACC_N, "SCRATCH")].values())))
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["linear probe", "fine-tuned", "trained from scratch"]


def test_no_figure_draws_single_runs(figures):
    """PI 2026-12-10, user RW-E (a): mean +- SD over runs and nothing else; no run marks in any figure, no exception."""
    import inspect
    assert "runs_size" not in inspect.signature(V._bar).parameters
    assert not hasattr(V, "RUNS") and not hasattr(V, "RUN_DY")
    for stem, fig in figures.items():
        assert not [ln for ax in fig.axes for ln in ax.lines if ln.get_gid() == "runs"], stem


def test_fig3_recall_change_by_kind_of_merge(figures):
    """Coordinator 2026-12-11: per kind of merge, the per-seed mean recall change from the 188-class run, mean +- SD
    over seeds, at 43 and 17 classes (E1, table eone); a line at zero."""
    fig = figures["fig3_merges"]
    panels = _panels(fig)
    with V.names():
        assert [ax.get_title() for ax in panels] == [f"({l}) pretrained on {S.LEGEND[a]}" for l, a in
                                                     zip("ab", V.MERGE_ARMS)]
    rec, kind = V.recall_runs()
    counts = {a: {k: sum(kind(a, c) == k for c in range(188)) for k, _ in V.MERGE_KINDS} for a in V.MERGE_ARMS}
    assert all(sum(c.values()) == 188 for c in counts.values())
    assert counts["R42_Q1"]["Lepton"] == 34 and counts["R42_Q1"]["Quark"] == 67 and counts["R42_Q1"]["Both"] == 44
    for ax, arm in zip(panels, V.MERGE_ARMS):
        runs = V.merge_change_runs(arm, rec, kind)
        marks = sorted((float(ln.get_xdata()[0]), float(ln.get_ydata()[0])) for ln in ax.lines
                       if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None))
        want = sorted((float(x), V.mean_sd(runs[k])[0]) for x, (k, _) in enumerate(V.MERGE_KINDS) if k in runs)
        assert np.allclose(marks, want)
        assert any(np.allclose(ln.get_ydata(), 0.0) for ln in ax.lines if len(ln.get_xdata()) == 2)
    assert round(V.mean_sd(V.merge_change_runs("R42_Q1", rec, kind)["Lepton"])[0], 1) == -16.5     # E1, ledger 38.1


def _umap_checks(fig, models: tuple) -> None:
    """The panels' titles name the models in order; in each, QCD grey under X->bb, X->cc and X->qq in their colours,
    2,000 jets each; no ticks."""
    with V.names():
        assert [ax.get_title() for ax in _panels(fig)] == [f"({l}) {S.LEGEND[n]}" for l, (_, n) in
                                                           zip("abcd", models)]
    for ax in _panels(fig):
        assert len(ax.collections) == 2 and not len(ax.get_xticks()) and not len(ax.get_yticks())
        assert sum(len(c.get_offsets()) for c in ax.collections) == 4 * 2000
        grey, decays = ax.collections        # HANDOFF FIGFIX: QCD alone grey, X->qq in its own colour
        assert len(grey.get_offsets()) == 2000 and matplotlib.colors.same_color(grey.get_facecolor()[0], V.UMAP_GREY)
        drawn = {matplotlib.colors.to_hex(c) for c in decays.get_facecolor()}
        assert drawn == {matplotlib.colors.to_hex(V.G.GROUP_COLOUR[g]) for g in ("bb", "cc", "qq")}
        assert all(c.get_rasterized() for c in ax.collections)


def test_fig4_umap_four_models_in_a_row(figures):
    """HANDOFF RWCUMAP (user RW-C, 16 Dec): the four nested sets, (a) 188 to (d) 17 classes, square panels in one row."""
    fig = figures["fig4_umap"]
    _umap_checks(fig, V.UMAP_MODELS)
    assert [n for _, n in V.UMAP_MODELS] == ["L188", "L162", "R42_Q1", "R16_Q1"]
    boxes = [ax.get_position() for ax in _panels(fig)]
    assert all(b.y0 == pytest.approx(boxes[0].y0) for b in boxes) and all(p.x1 < q.x0 for p, q in zip(boxes, boxes[1:]))
    assert all(b.width * fig.get_figwidth() == pytest.approx(b.height * fig.get_figheight()) for b in boxes)


def test_figE5_umap_without_and_with_the_mass_regression(figures):
    """HANDOFF RWCUMAP: 162 classes without (a) and with (b) the mass regression above, 17 classes (c, d) below, the
    same jets in all six UMAP files of the two figures (rows_sha256)."""
    fig = figures["figE5_umap_mass"]
    _umap_checks(fig, V.UMAP_MASS_MODELS)
    assert [n for _, n in V.UMAP_MASS_MODELS] == ["L162", "L162_MASS", "R16_Q1", "R16_Q1_MASS"]
    a, b, c, d = [ax.get_position() for ax in _panels(fig)]
    assert a.y0 == pytest.approx(b.y0) and c.y0 == pytest.approx(d.y0) and c.y1 < a.y0
    assert a.x0 == pytest.approx(c.x0) and a.x1 < b.x0
    stems = {stem for stem, _ in V.UMAP_MODELS + V.UMAP_MASS_MODELS}
    assert len(stems) == 6 and len({V.umap_points(stem)["rows_sha256"] for stem in stems}) == 1


def test_fig5_bbcc_the_qcd_panel_only(figures):
    """RWEFIGS 3 (user RW-E): only the rejection of light QCD jets against the efficiency for QCD jets with a bottom
    quark, one curve panel over its ratio panel (X->bb vs cc is Fig. 3(a)); the nested sets and the random groupings."""
    fig = figures["fig5_bbcc"]
    assert len(fig.axes) == 2
    q, rx = fig.axes
    assert q.get_ylabel() == "Rejection of light QCD" and "QCD with $b$" in rx.get_xlabel()
    assert rx.get_shared_x_axes().joined(rx, q) and q.get_yscale() == "log"
    for panel in (q, rx):                         # RWEFIGS follow-up: each set's SD band in both panels
        assert len([c for c in panel.collections if len(c.get_paths())]) == len(V.NETS)
    with V.names():
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [S.LEGEND[n] for n in V.NETS]


def test_the_curves_are_told_apart_by_line_style(figures):
    """User 2026-12-12 (coordinator): no markers on the efficiency curves; each label set its line style (CURVE_LS) and
    colour, in the curve panels, the ratio panels and the legend, no two sets alike; Fig. 4's 1% line thin, grey, solid;
    only Fig. 3's keys carry markers, the shapes of its panel (c)."""
    from matplotlib.lines import _get_dash_pattern
    dash = {n: _get_dash_pattern(ls) for n, ls in V.CURVE_LS.items()}
    assert len(set(map(str, dash.values()))) == len(dash)
    paper = _paper_series()
    of = {paper[n].lower(): n for n in V.CURVE_LS}                                # the v2 palette (V.names)
    for stem in ("fig3_boundary", "figC_boundary_attentive", "fig5_bbcc", "fig7_resonance", "figC1_pairs", "figC2_flavor"):
        fig, seen = figures[stem], 0
        for ax in fig.axes:
            for ln in ax.lines:
                net = of.get(str(ln.get_color()).lower())
                if net is None or len(ln.get_xdata()) <= 2:
                    continue
                assert ln.get_marker() in ("None", None, ""), stem
                assert ln._unscaled_dash_pattern == dash[net], (stem, net)
                seen += 1
        assert seen, stem
        keys = [h for leg in fig.legends for h in leg.legend_handles if h.get_label().strip()]
        for h in keys:
            net = of[str(h.get_color()).lower()]
            assert h._unscaled_dash_pattern == dash[net], (stem, net)
            assert h.get_marker() in ("None", None, ""), (stem, net)          # RWD2FIGS: no scatter keys
    refs = [ln for ax in figures["fig7_resonance"].axes for ln in ax.lines if list(ln.get_xdata()) == [1e-2, 1e-2]]
    assert refs and all(ln.get_color() == V.CURVE_REFERENCE["color"] and ln.get_linestyle() == "-" for ln in refs)


def test_figC1_the_other_pairs_in_one_figure(figures):
    """HANDOFF RWFIGS (3): old C3 and C4 merged, (a) bbqq vs ccqq, (b) bc vs bq, cs, (c) QCD bb vs cc, each a curve
    panel over its ratio panel as Fig. 3(a, b); HANDOFF RWCFIGS (user RW-C 5): the three in one row, left to right,
    the y label on (a) only."""
    fig = figures["figC1_pairs"]
    panels = _panels(fig)
    assert [ax.get_title()[:4] for ax in panels] == ["(a) ", "(b) ", "(c) "]
    assert [ax.get_title()[4:] for ax in panels] == [V.CURVE_LOOK[k][0] for k in (*V.C1_PAIRS, V.QCD_BBCC)]
    assert all(ax.get_yscale() == "log" and ax.lines for ax in panels)
    assert len([a for a in fig.axes if a not in panels and a.lines]) == 3          # a ratio panel under each
    (a, b, c) = [ax.get_position() for ax in panels]
    assert a.y0 == pytest.approx(b.y0) == pytest.approx(c.y0) and a.x1 < b.x0 and b.x1 < c.x0
    assert [ax.get_ylabel() for ax in panels] == [V.PAIR_YLABEL, "", ""]
    fig.canvas.draw()
    for ax in [a for a in fig.axes if a not in panels and a.lines]:               # the x labels clear of one another
        box = [t.get_window_extent() for t in ax.get_xticklabels() if t.get_text() and t.get_visible()]
        assert all(p.x1 + 0.4 * p.width < q.x0 for p, q in zip(box, box[1:]))
    with V.names():
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [S.LEGEND[n] for n in V.NETS]


def test_fig8_jetclass_classes(figures):
    fig = figures["fig8_jetclass"]
    ax = [a for a in fig.axes if a.lines][0]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [n for _, n, _ in V.JC1_RECALL]
    for fname, _, filled in V.JC1_RECALL:
        change = V.jc1_recall_change(fname)
        marks = [ln for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None)
                 and (ln.get_markerfacecolor() != "white") == filled]
        assert np.allclose(sorted(float(ln.get_xdata()[0]) for ln in marks), sorted(V.mean_sd(r)[0] for r in change))


def test_fig7_random_groupings_and_tall_ratio_panels(figures):
    fig = figures["fig7_resonance"]
    panels = _panels(fig)
    assert len(panels) == 2
    for ax in panels:
        curves = [ln for ln in ax.lines if ln.get_transform() == ax.transData and len(ln.get_xdata()) > 2]
        assert len(curves) == 5 and len(ax.collections) == 5
    ratios = [a for a in fig.axes if a.get_label() == V.RATIO_LABEL]
    assert len(ratios) == 2 and all(len(rx.collections) == 5 for rx in ratios)
    assert all(s_ >= 0.5 - 1e-9 for s_ in _lower_share(fig))                    # ledger 38: at least half
    with V.names():
        assert [" ".join(t.get_text().split()) for t in fig.legends[0].get_texts()] == [
            S.LEGEND[n] for n in V.XBX_NETS]


def test_fig9_fine_tuned_and_paired_lower_panels(figures, monkeypatch):
    """Coordinator 2026-12-11: fine-tuned only, the nested sets and trained from scratch, no probes and no random
    grouping; the lower panels the per-seed differences to 188 classes, with true minus signs. HANDOFF SIZEFIGS: every
    size of ft_size_runs; HANDOFF FINALFIGS: final from the committed read-outs, not stamped."""
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    fig = figures["fig9_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II", "(b) JetClass"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    assert len(lowers) == 2 and np.allclose(_lower_share(fig), 0.4)
    colours = _paper_series()
    for ax, rx, (task, _) in zip(panels, lowers, V.SIZE_TASKS):
        assert not [ln for ln in ax.lines if ln.get_markerfacecolor() == "white"]            # no probes
        assert not [ln for ln in ax.lines if ln.get_color() == colours["RAND"]]
        assert 1e6 < ax.get_xlim()[1] <= 1.5e6
        line = [ln for ln in rx.lines if ln.get_color() == colours["R16_Q1"] and len(ln.get_xdata()) > 1][0]
        by_net, final = V.ft_size_runs(task)
        diffs = V.paired_diffs(by_net, "R16_Q1")
        assert np.allclose(line.get_ydata(), [np.mean(diffs[n]) for n in sorted(diffs)])
        assert final
        assert sorted(by_net["L188"]) == sorted(by_net["R16_Q1"]) == sorted(by_net["SCRATCH"])
        # RWGFIGS 3 (rule i): a line in the set's style with its SD band at each size, no markers, no dodge
        assert np.allclose(line.get_xdata(), sorted(diffs)) and line.get_linestyle() == "-"      # as the upper curve
        one = [n for n in V._size_nets() if len(by_net[n]) == 1]      # a set read at one size: its marker and bar
        assert len(_marks(rx)) == len(one)
        assert len([c for c in rx.collections if isinstance(c, matplotlib.collections.PolyCollection)]) == \
            len(V._size_nets()) - 1 - len(one)
        assert ax.yaxis.labelpad == pytest.approx(rx.yaxis.labelpad + V.SIZE_YPAD)    # the style's pad + 1 pt
        fmt = rx.yaxis.get_major_formatter()
        assert not [t for t in (fmt(v, None) for v in rx.get_yticks()) if "-" in t]
    with V.names():
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert labels == [S.LEGEND[n] for n in V._size_nets()] + [S.LEGEND["SCRATCH"]]
    assert [t.get_text() for t in fig.texts] == []                                       # no DRAFT stamp


def test_figC8_top_and_quark_gluon_against_size(figures):
    """Coordinator 2026-12-12: fine-tuned top and quark-gluon accuracy as tab:size reads it (mlst_results._ft and
    summary_scratch, through G._ft_value and G._scratch_value), 10^3 to 10^5 only (the full sets are in the table);
    Fig. 5's x range; lower panels paired by seed, as tall as the upper, each band with its limits drawn."""
    fig = figures["figC8_benchmarks_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) Top tagging", "(b) Quark\u2013gluon discrimination"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    assert len(lowers) == 2 and np.allclose(_lower_share(fig), 0.5)
    colours = _paper_series()
    runs = V.M._pooled(V.C.RUNS)
    for ax, rx, (key, _) in zip(panels, lowers, V.BENCH_TASKS):
        assert not [ln for ln in ax.lines if ln.get_color() == colours["RAND"]]
        assert not [ln for ln in ax.lines if ln.get_markerfacecolor() == "white"] and not ax.texts
        line = [ln for ln in ax.lines if ln.get_color() == colours["R16_Q1"] and ln.get_marker() not in ("None", None)][0]
        ns = [int(n) for n in line.get_xdata()]
        assert ns == [1000, 10000, 100000] and max(ns) < V.M.FULL_N[key]
        assert np.allclose(ax.get_xlim(), (ns[0] / V.G.SIZE_PAD, ns[-1] * V.SIZE_X_END))
        assert np.allclose(line.get_ydata(), [np.mean([100 * V.G._ft_value(key, n, key, "accuracy")(m)
                                                       for m in runs["R16_Q1"]]) for n in ns])
        scratch = [ln for ln in ax.lines if ln.get_marker() == "X"][0]
        assert np.allclose(scratch.get_ydata(), [np.mean([100 * v for v in V.G._scratch_value(key, n, key, "accuracy")])
                                                 for n in ns])
        assert len([t for t in ax.get_yticks() if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]) >= 4
        # blind read 1, A35: markers with SD bars dodged in x, joined by their means; no bands below
        assert not rx.collections or all(type(c).__name__ == "LineCollection" for c in rx.collections)
        xs = [n * V.size_dodge(rx) for n in ns]                                          # 17 classes: one step right
        assert ax.yaxis.labelpad == pytest.approx(rx.yaxis.labelpad + V.SIZE_YPAD)  # blind read 2, A28
        top = [v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]][-1]
        assert ax.yaxis.get_major_formatter()(top, None) == "" or \
            (top - ax.get_ylim()[0]) / np.ptp(ax.get_ylim()) < 0.93     # no tick label beside the y label's end
        low = [ln for ln in rx.lines if ln.get_color() == colours["R16_Q1"] and len(ln.get_xdata()) == len(ns)][0]
        assert np.allclose(low.get_xdata(), xs)
        assert np.allclose(low.get_ydata(), [V.mean_sd(V.bench_diff(key, n, "R16_Q1"))[0] for n in ns])
        dots = sorted(float(ln.get_xdata()[0]) for ln in rx.lines if len(ln.get_xdata()) == 1)
        assert len(dots) == 3 * len(ns) and len(set(np.round(dots, 3))) == len(dots)      # no two sets at one x
        fmt = rx.yaxis.get_major_formatter()
        assert not [t for t in (fmt(v, None) for v in rx.get_yticks()) if "-" in t]
        assert np.allclose(np.diff(rx.get_yticks()), V.BENCH_LOWER_STEP) and fmt(-0.25, None) == "\N{MINUS SIGN}0.25"
    with V.names():
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert labels == [S.LEGEND[n] for n in V.SIZE_SETS] + [S.LEGEND["SCRATCH"]]


def test_the_appendix_figures(figures):
    ref = _paper_series()["L188"].lower()
    for stem in ("figC1_pairs", "fig5_bbcc"):                 # every curve from where 188 classes starts
        for ax in [a for a in figures[stem].axes if a.get_title() and a.get_yscale() == "log" and a.lines]:
            refs = [ln for ln in ax.lines if ln.get_color().lower() == ref and len(ln.get_xdata()) > 1]
            if refs:
                start = min(float(np.min(ln.get_xdata())) for ln in refs)
                assert all(float(np.min(ln.get_xdata())) >= start - 1e-9 for ln in ax.lines if len(ln.get_xdata()) > 1)
    b1 = [ax for ax in figures["figB1_validation"].axes if ax.lines][0]
    assert not [ln for ln in b1.lines if ln.get_marker() == "|"]
    labels = [t.get_text() for t in figures["figB1_validation"].legends[0].get_texts()]
    styles = {t.get_text(): h.get_linestyle() for t, h in zip(figures["figB1_validation"].legends[0].get_texts(),
                                                            figures["figB1_validation"].legends[0].legend_handles)}
    with V.names():
        assert {r: styles[S.LEGEND[r]] for r in ("L162_MASS", "R16_Q1_MASS", "R16_Q1")} == {      # A36: dashed
            "L162_MASS": "--", "R16_Q1_MASS": "--", "R16_Q1": "-"}
    with V.names():                       # RWD2FIGS: every pretraining run, the flavor-boundary ones too
        assert labels == [*(S.LEGEND[r] for r in V.SUMMARY_ROWS), f"last {V.LAST} epochs", *(S.LEGEND[n] for n, *_ in V.BOUND_SETS)]
    e1 = [ax for ax in figures["figE1_mass"].axes if ax.lines][0]
    assert "(%)" in e1.get_ylabel()                                       # in percent, as the appendix's text
    soft = [ln for ln in e1.lines if ln.get_linestyle() == "--"]
    assert len(soft) == 1 and 10.0 < float(soft[0].get_ydata()[0]) < 50.0
    assert not [t for t in _texts(figures["figC3_confusion"]) if INTERNAL.search(t)]


def test_figE2_every_row_of_table4_as_a_relative_change(figures):
    """User 2026-12-13 (HANDOFF MASSDIFF; two panels, HANDOFF FIGFIX): (a) 162 and (b) 17 classes, one marker per row
    of the CSV at its rel_pct with a bar of rel_sd_pct, in the panel's colour, filled where resolved; rows in the CSV's
    (Table 4's) order under their task's heading, named left of (a) only; a zero line; the axis linear within +-1%
    (marked "linear") and logarithmic beyond, the same range in both panels."""
    recs = V.massdiff_rows()
    assert {r["label_set"] for r in recs} == set(V.MASSDIFF_SETS)
    assert len(recs) == 2 * len({(r["group"], r["row"]) for r in recs})            # both label sets in every row
    axes = [a for a in figures["figE2_massdiff"].axes if a.lines]
    assert [ax.get_title() for ax in axes] == [f"({l}) {name}" for l, name in zip("ab", V.MASSDIFF_SETS)]
    assert axes[0].get_xlim() == axes[1].get_xlim() and axes[0].get_ylim() == axes[1].get_ylim()
    colours = _paper_series()
    ys = {}
    for ax, (name, net) in zip(axes, V.MASSDIFF_SETS.items()):
        assert ax.get_xscale() == "symlog" and ax.xaxis.get_transform().linthresh == V.MASSDIFF_LIN
        mine = [r for r in recs if r["label_set"] == name]
        marks = [ln for ln in ax.lines if ln.get_marker() not in ("None", None, "")]
        assert len(marks) == len(mine)
        for ln, r in zip(marks, mine):
            assert matplotlib.colors.same_color(ln.get_markeredgecolor(), colours[net])
            assert float(ln.get_xdata()[0]) == pytest.approx(float(r["rel_pct"]))
            assert (ln.get_markerfacecolor() != "white") == (r["resolved"] == "True")
        bars = [c for c in ax.collections if type(c).__name__ == "LineCollection"]
        assert len(bars) == len(mine)
        for c, r in zip(bars, mine):
            (x0, _), (x1, _) = c.get_segments()[0]
            assert (x1 - x0) / 2 == pytest.approx(float(r["rel_sd_pct"]))
            assert (x1 + x0) / 2 == pytest.approx(float(r["rel_pct"]))
        ys[name] = [float(ln.get_ydata()[0]) for ln in marks]
        assert all(a < b for a, b in zip(ys[name], ys[name][1:]))                 # Table 4's order
        assert "linear" in [t.get_text() for t in ax.texts]
        assert [ln for ln in ax.lines if list(ln.get_xdata()) == [0.0, 0.0]]                      # the zero line
    assert ys["162 classes"] == ys["17 classes"]                                   # one row, one y, both panels

    texts = [t.get_text() for t in axes[0].texts if t.get_text() != "linear"]
    groups = list(dict.fromkeys(r["group"] for r in recs))
    assert [t for t in texts if t in groups] == groups and len(texts) == len(groups) + len(recs) // 2
    assert [t.get_text() for t in axes[1].texts] == ["linear"]                     # row names on (a) only
    assert not [t for t in texts if "\\FtSizeESix" in t or "(\\%)" in t]


def test_figE2_every_marker_and_bar_inside_and_ticks_apart(figures):
    """HANDOFF FIGFIX: every marker's edge and every bar end at least 2 pt inside its panel; the x tick labels of both
    panels do not touch and lie inside the figure; every bar one width."""
    fig = figures["figE2_massdiff"]
    fig.canvas.draw()
    pt = fig.dpi / 72.0
    boxes = []
    for ax in [a for a in fig.axes if a.lines]:
        x0, x1 = ax.get_window_extent().x0, ax.get_window_extent().x1
        for ln in ax.lines:
            if ln.get_marker() in ("None", None, ""):
                continue
            xd = ax.transData.transform((float(ln.get_xdata()[0]), float(ln.get_ydata()[0])))[0]
            r = ln.get_markersize() / 2 * pt
            assert x0 + 2 * pt <= xd - r and xd + r <= x1 - 2 * pt
        bars = [c for c in ax.collections if type(c).__name__ == "LineCollection"]
        assert {float(w) for c in bars for w in c.get_linewidths()} == {V.BAR}
        for c in bars:
            (a, y), (b, _) = c.get_segments()[0]
            da, db = ax.transData.transform([(a, y), (b, y)])[:, 0]
            assert x0 + 2 * pt <= da and db <= x1 - 2 * pt
        boxes += [t.get_window_extent() for t in ax.get_xticklabels() if t.get_text()]
    boxes.sort(key=lambda b: b.x0)
    assert len(boxes) >= 10 and all(p.x1 < q.x0 for p, q in zip(boxes, boxes[1:]))
    assert 0 <= boxes[0].x0 and boxes[-1].x1 <= fig.bbox.x1


def test_figE2_stops_on_a_stale_copy(tmp_path, monkeypatch):
    """The build's fresh CSV and the committed copy must agree cell for cell (the comment line aside)."""
    lines = V.MASSDIFF_COPY.read_text().splitlines()
    built = tmp_path / "massdiff_rel.csv"
    monkeypatch.setattr(V, "MASSDIFF_BUILT", built)
    built.write_text("\n".join(["# another comment"] + lines[1:]) + "\n")
    assert V.massdiff_rows()                                            # the comment line may differ
    built.write_text("\n".join(lines[:-1] + [lines[-1].replace("True", "False") if "True" in lines[-1]
                                             else lines[-1].replace("False", "True")]) + "\n")
    monkeypatch.setattr(V.XD, "new", lambda data: False)
    with pytest.raises(SystemExit, match="stale"):
        V.massdiff_rows()
    monkeypatch.setattr(V.XD, "new", lambda data: True)                 # the present resonance study: the build's rows
    assert V.massdiff_rows()[-1]["resolved"] != lines[-1].rsplit(",", 1)[1]


def test_figE4_linear_probes_against_size(figures):
    """HANDOFF SIZEFIGS: four tasks, the nested sets' probes (open) at every size of probe_scaling, the full sets of top
    and q/g last; the lower panels the differences to 188 classes paired by seed, open."""
    fig = figures["figE4_probe_scaling"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == [f"({c}) {name}" for c, (_, name) in zip("abcd", V.PROBE_TASKS)]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    colours = _paper_series()
    for ax, rx, (task, _) in zip(panels, lowers, V.PROBE_TASKS):
        by_net = V.probe_scaling_runs(task)
        ns = sorted(by_net["L188"])
        assert ns[0] == 100 and ns[-1] == {"jc2bal": 10**6, "jc1": 10**6, "top": 1_200_000, "qg": 1_600_000}[task]
        for net in V.SIZE_SETS:
            line = [ln for ln in ax.lines if ln.get_color() == colours[net] and len(ln.get_xdata()) == len(ns)][0]
            assert line.get_markerfacecolor() == "white"
            assert np.allclose(line.get_ydata(), [np.mean(list(by_net[net][n].values())) for n in ns])
        low = [ln for ln in rx.lines if ln.get_color() == colours["R16_Q1"] and len(ln.get_xdata()) == len(ns)][0]
        diffs = V.paired_diffs(by_net, "R16_Q1")
        assert np.allclose(low.get_ydata(), [np.mean(diffs[n]) for n in ns])
        assert not _marks(rx)                       # RWGFIGS 3 (rule i): lines with SD bands, no markers
    assert [t.get_text() for t in fig.texts] == ["Linear probe on the frozen network, trained on labeled jets of"]


def test_figE3_with_and_without_the_mass_regression(figures, monkeypatch):
    """HANDOFF SIZEFIGS: 162 and 17 classes, solid without and dashed with the mass regression, fine-tuned above and
    the linear probe below. HANDOFF FINALFIGS: final, the runs with the regression at every fine-tuned size.
    HANDOFF E3LOWER: each lower panel as Table E2, the mean of the two runs with less the mean of the three without,
    a bar of the build's combined SD (run variances plus the binomial term), filled iff |delta| > 3 sigma; at 10^6
    Table E2's delta and sigma (its paired bootstrap), so E3 and E2 agree there."""
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    assert not figures["figE3_mass_size"].texts                                          # no DRAFT stamp
    fig = figures["figE3_mass_size"]
    panels = _panels(fig)
    assert [ax.get_title() for ax in panels] == ["(a) JetClass-II, fine-tuned", "(b) JetClass, fine-tuned",
                                                 "(c) JetClass-II, linear probe", "(d) JetClass, linear probe"]
    lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
    colours = _paper_series()
    filled = {}
    e2 = {(r["key"], r["label_set"]): r for r in V.massdiff_rows()}
    for i, (ax, rx) in enumerate(zip(panels, lowers)):
        task = V.SIZE_TASKS[i % 2][0]
        if i < 2:
            by_net, n_test = V.ft_size_runs(task)[0], {"JetClass-II": 903_922, "JetClass": 2_000_000}[task]
        else:
            by_net = V.probe_scaling_runs(V.PROBE_OF[task], ("L162", "R16_Q1", *V.E3_MASS))
            n_test = V.probe_test_jets(V.PROBE_OF[task])
        for net in ("L162", "R16_Q1"):
            ns = sorted(by_net[net])
            assert sorted(by_net[f"{net}_MASS"]) == ns                          # every size, 3x10^3 included
            assert all(len(by_net[f"{net}_MASS"][n]) == 2 and len(by_net[net][n]) == 3 for n in ns)
            dashed = [ln for ln in ax.lines if ln.get_color() == colours[net] and ln.get_linestyle() == "--"
                      and len(ln.get_xdata()) == len(ns)][0]
            assert np.allclose(dashed.get_ydata(), [np.mean(list(by_net[f"{net}_MASS"][n].values())) for n in ns])
            # RWFFIGS 4 (rule i): open = linear probe (rows c, d), filled = fine-tuned (a, b)
            assert (dashed.get_markerfacecolor() != "white") == (i < 2)
            want = {}
            for n in ns:                                            # recomputed here, not with v2_sizes
                sides = []
                for runs in (by_net[f"{net}_MASS"][n], by_net[net][n]):
                    a = np.array(list(runs.values()))
                    q = a.mean() / 100
                    sides.append((a.mean(), a.var(ddof=1) + 1e4 * q * (1 - q) / n_test))
                want[n] = (sides[0][0] - sides[1][0], float(np.sqrt(sides[0][1] + sides[1][1])))
            row = e2[(V.E3_E2_KEY[(V.E3_ROWS[i // 2], task)], {"L162": "162 classes", "R16_Q1": "17 classes"}[net])]
            assert want[V.E3_E2_N][0] == pytest.approx(float(row["delta"]), abs=1e-3)
            want[V.E3_E2_N] = (float(row["delta"]), float(row["sigma"]))          # 10^6 = Table E2's delta, sigma
            # RWGFIGS (rule i): a solid line of delta in the set's colour with a band of sigma; no markers, no dodge
            assert not _marks(rx)
            line = [ln for ln in rx.lines if len(ln.get_xdata()) == len(ns)
                    and matplotlib.colors.same_color(ln.get_color(), colours[net])][0]
            assert line.get_linestyle() == "-" and np.allclose(line.get_xdata(), ns)
            assert np.allclose(line.get_ydata(), [want[n][0] for n in ns])
            band = [c for c in rx.collections if type(c).__name__ in ("PolyCollection", "FillBetweenPolyCollection")
                    and matplotlib.colors.same_color(c.get_facecolor()[0][:3], colours[net])][0]
            ys = band.get_paths()[0].vertices[:, 1]
            assert ys.min() == pytest.approx(min(want[n][0] - want[n][1] for n in ns))
            assert ys.max() == pytest.approx(max(want[n][0] + want[n][1] for n in ns))
            filled[(i, net)] = [n for n in ns if abs(want[n][0]) > 3 * want[n][1]]       # more than 3 SD, not drawn
            if (i, net) in ((0, "R16_Q1"), (1, "R16_Q1")):       # the writing session's numbers (HANDOFF E3LOWER)
                pins = {0: {100_000: (-0.804, 0.149), 300_000: (-0.759, 0.180)},
                        1: {100_000: (-0.195, 0.062), 300_000: (-0.178, 0.051)}}[i]
                for n, (d, sg) in pins.items():
                    assert want[n][0] == pytest.approx(d, abs=5e-4) and want[n][1] == pytest.approx(sg, abs=5e-4)
    assert filled == {(0, "L162"): [], (0, "R16_Q1"): [100_000, 300_000, 1_000_000], (1, "L162"): [],
                      (1, "R16_Q1"): [100_000, 300_000, 1_000_000], (2, "L162"): [300, 1000], (2, "R16_Q1"): [],
                      (3, "L162"): [], (3, "R16_Q1"): []}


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
        (tmp_path / name).write_text(json.dumps({"root": f"/data/results/ft_v2/{root}", "missing": [],
                                                 "cells": docs.get(root, {})}))
    monkeypatch.setattr(V, "SIZES_METRICS", tmp_path / "sizes_metrics.json")
    monkeypatch.setattr(V, "SIZES_SEARCH_METRICS", tmp_path / "sizes_search_metrics.json")
    return B, cells


def test_the_size_figures_are_final_from_a_complete_readout(tmp_path, monkeypatch):
    """Every row's cells read: final, no preview needed, each cell's accuracy at its size, seeds 1-3 (two with the mass
    regression) at every new size."""
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    B, cells = _complete_sizes(tmp_path, monkeypatch)
    for task, t_ in V.FT_TASKS.items():
        by_net, final = V.ft_size_runs(task)
        assert final
        assert sorted(by_net["L188"]) == sorted({*B.SIZES_KEPT, *B.SIZES_NEW[t_]})
        for n in B.SIZES_NEW[t_]:
            assert {net: len(by_net[net][n]) for net in (*V.SIZE_SETS, "SCRATCH", *V.E3_MASS)} == {
                **{net: 3 for net in (*V.SIZE_SETS, "SCRATCH")}, **{net: 2 for net in V.E3_MASS}}
        c = next(c for c in cells if c["task"] == t_ and c["init"] == "r16q1-s2")
        assert by_net["R16_Q1"][c["n"]]["mtx-r16q1-s2"] == pytest.approx(100 * (0.5 + 1e-4 * cells.index(c)))


def test_the_size_figures_stop_outside_a_draft(tmp_path, monkeypatch):
    """A cell not read, or no settled rows: FATAL without MLST_SIZES_PREVIEW=1 (nothing is dropped silently); with it,
    a draft (not final)."""
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV, raising=False)
    _complete_sizes(tmp_path, monkeypatch, drop=1)
    with pytest.raises(SystemExit, match="FATAL.*incomplete"):
        V.ft_size_runs("JetClass")
    monkeypatch.setenv(V.SIZES_PREVIEW_ENV, "1")
    assert V.ft_size_runs("JetClass")[1] is False
    monkeypatch.delenv(V.SIZES_PREVIEW_ENV)
    with pytest.raises(SystemExit, match="FATAL.*run"):
        V._single_ok([1.0])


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


def test_appendix_figures_print_at_scale_1_in_the_main_figures_sizes(figures):
    """HANDOFF RWCFIGS (user RW-C 5): every appendix figure drawn at the text width, 15 cm (the tex prints it at scale
    1), its text in the sizes of the main figures (RWD2FIGS, user RW-D2: 9 pt, as the five main figures)."""
    sizes = {V.MAIN_PT}
    for stem in STEMS[N_MAIN:]:
        fig = figures[stem]
        assert fig.get_figwidth() / S.CM == pytest.approx(S.PRINT_W) and getattr(fig, "exact_size", False), stem
        got = {round(t.get_fontsize(), 2) for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()}
        assert got <= sizes, (stem, got - sizes)


def test_size_figures_lower_markers_apart_and_inside(figures):
    """HANDOFF RWCFIGS (user RW-C 5): in the lower panels of Figs. 5, E2 and the released C8 the markers at one training size are
    SIZE_DODGE_CM apart in print (so their bars do not overlap); in those and Fig. C6 every marker lies inside its
    panel (C6's 10^6 and full-set points, 0.1 cm apart, are two sizes)."""
    for stem in ("figC8_benchmarks_size",):        # RWGFIGS: Figs. 4/9, C5 and E3 have no markers below
        fig = figures[stem]
        fig.canvas.draw()
        cm = fig.dpi * S.CM                                                          # pixels per cm
        lowers = [ax for ax in fig.axes if ax.get_label() == V.RATIO_LABEL]
        assert lowers, stem
        for rx in lowers:
            box = rx.get_window_extent()
            dots = [ln for ln in rx.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None, "")]
            xs = sorted(rx.transData.transform((float(ln.get_xdata()[0]), 0.0))[0] for ln in dots)
            r = max(ln.get_markersize() for ln in dots) / 2 * fig.dpi / 72
            assert box.x0 < xs[0] - r and xs[-1] + r < box.x1, stem
            steps = [b - a for a, b in zip(xs, xs[1:]) if b - a < 0.3 * cm]           # neighbours at one size
            assert steps and min(steps) >= 0.99 * V.SIZE_DODGE_CM * cm, (stem, min(steps) / cm)


# ------------------------------------------------------------------ HANDOFF RWDFIGS (user RW-D): the five main figures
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


def test_rwd_main_figures_journal_rules(figures):
    """RW-D (MLST): the five figures in the list's head; every paper figure (RWD2FIGS: the appendix's too) 15 cm
    exactly, no taller than the page, every letter at least 9 pt and inside the page; each label set its own marker
    shape (symbols as well as colour)."""
    assert list(V.MAIN) == ["fig1_design", "fig2_rankings", "fig3_boundary", "fig4_finetune", "fig5_transfer"]
    assert len(set(V.CURVE_MARKERS[n] for n in V.NETS)) == len(V.NETS)
    for stem in STEMS:
        fig = figures[stem]
        assert fig.get_figwidth() / S.CM == pytest.approx(S.PRINT_W) and getattr(fig, "exact_size", False), stem
        assert fig.get_figheight() / S.CM <= V.PAPER_MAX_H_CM, stem
        r = fig.canvas.get_renderer()
        for t in _drawn_texts(fig):
            assert t.get_fontsize() >= V.MAIN_PT - 1e-6, (stem, t.get_text(), t.get_fontsize())
            b = t.get_window_extent(r)
            assert b.x0 >= -0.5 and b.y0 >= -0.5 and b.x1 <= fig.bbox.width + 0.5 and b.y1 <= fig.bbox.height + 0.5, (
                stem, t.get_text())


def _marks(ax) -> list:
    """The one-point markers of _bar on ax (not its error bars' caps, markers "|" and "_")."""
    return [ln for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() not in ("None", None, "", "|", "_")]


def _close(m: float, target: float, last: float) -> bool:
    """m rounds to target printed to the digit last (a table's last digit)."""
    return abs(m - target) <= last / 2 + 1e-9


def test_fig2_grid_reproduces_table2_and_the_rejection_table(figures):
    """User 2026-12-21, 2c: three rows (linear probe, attentive probe, fine-tuned) x three columns: (a, d, g) accuracy
    on the 188 JetClass-II classes = Tables 2 and C3, (b, e, h) X->bb vs cc and (c, f, i) QCD with b vs light,
    background rejection at 90% signal efficiency on the large samples = the table tab:bigrejection, on log scales; the
    probes open, fine-tuned filled with trained from scratch dashed;
    each marker at its set's mean, rows as before, x shared within a column, one legend (trained from scratch)."""
    vals = V.rank_values()
    want = {("Lp", None): {"L188": 43.48, "L162": 43.28, "R42_Q1": 36.09, "R16_Q1": 33.41, "RAND": 42.15},
            ("Ft", None): {"L188": 43.3, "L162": 43.2, "R42_Q1": 42.3, "R16_Q1": 41.0, "RAND": 42.3, "SCRATCH": 37.3},
            ("Attn", None): {"L188": 42.7, "L162": 42.7, "R42_Q1": 41.2, "R16_Q1": 39.8, "RAND": 42.1},
            ("Attn", V.BBCC): {"L188": 1054, "L162": 1051, "R42_Q1": 829, "R16_Q1": 243, "RAND": 581},
            ("Attn", V.QCD_B): {"L188": 609, "R16_Q1": 273},
            ("Lp", V.BBCC): {"L188": 1244, "R16_Q1": 77, "RAND": 497},
            ("Ft", V.BBCC): {"L188": 1299, "R16_Q1": 357, "SCRATCH": 135},
            ("Lp", V.QCD_B): {"L188": 710, "RAND": 262},
            ("Ft", V.QCD_B): {"L188": 677, "RAND": 400, "SCRATCH": 309}}
    for key, sets in want.items():
        for net, m in sets.items():
            d = 1 if key[1] else 0.01 if key == ("Lp", None) else 0.1
            assert _close(V.mean_sd(vals[key][net])[0], m, d), (key, net, V.mean_sd(vals[key][net]))
    assert [len(vals[("Lp", None)][n]) for n in V.NETS] == [3, 3, 3, 3, 5]
    fig = figures["fig2_rankings"]
    grid = [[a for a in fig.axes if a.get_title().startswith(f"({k})")][0] for k in "abcdefghi"]
    for i, ax in enumerate(grid):
        mode, filled = (("Lp", False), ("Attn", False), ("Ft", True))[i // 3]
        key = V.RANK_COLS[i % 3][0]
        marks = _marks(ax)
        got = sorted((float(ln.get_ydata()[0]), float(ln.get_xdata()[0])) for ln in marks)
        nets = V.NETS + ((V.SS.SSL,) if mode != "Lp" else ())        # its class token is not trained
        assert [y for y, _ in got] == [*V.RANK_Y, V.RANK_SSL_Y][:len(nets)]
        assert [x for _, x in got] == pytest.approx([V.mean_sd(vals[(mode, key)][n])[0] for n in nets])
        assert all((ln.get_markerfacecolor() not in ("white", "w")) == filled for ln in marks)
        assert ax.get_xlim() == grid[i % 3].get_xlim() and ax.get_xscale() == ("log" if key else "linear")
        assert len([t for t in ax.get_xticks() if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]) >= 2
        scratch = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
        assert len(scratch) == (1 if filled else 0)
        if filled:
            assert scratch[0].get_xdata()[0] == pytest.approx(V.mean_sd(vals[(mode, key)]["SCRATCH"])[0])
    assert [t.get_text() for t in grid[0].get_yticklabels()] == [V.RANK_ROWS[n] for n in V.NETS]
    texts = _texts(fig)
    assert [a.get_title()[4:] for a in grid] == [name for _, name, _ in V.EFF_MODES for _ in range(3)]      # each names its test
    assert texts.count("Background rejection at 90% signal efficiency\nhigher is better, logarithmic scale") == 1
    assert "Accuracy (%)\nhigher is better" in texts and all(heading in texts for _, heading, _ in V.RANK_COLS)
    with V.names():
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [S.LEGEND["SCRATCH"] + " (g\N{EN DASH}i)"]
    assert texts.count(V.ROWS_HEADING) == 1


def test_fig2_stops_when_the_build_prints_other_rejections(monkeypatch):
    import v2_readouts as RO
    key = "VBigFtBbCoarse"
    good = RO.big_pairs(V.C.P.DATA)[key]
    monkeypatch.setattr(V, "built_macros", lambda: {key: good})
    V.big_rejections()
    monkeypatch.setattr(V, "built_macros", lambda: {key: good.replace("357", "358")})
    with pytest.raises(SystemExit, match="Fig. 2 Ft bb_vs_cc R16_Q1"):
        V.big_rejections()
    monkeypatch.setattr(V, "built_macros", dict)
    monkeypatch.setattr(RO, "big_table", lambda *a: "")
    with pytest.raises(SystemExit, match="Fig. 2"):
        V.big_rejections()


def test_fig3_takes_only_the_curves_of_the_rejection_table(tmp_path, monkeypatch):
    """The curves of large_linear are the 188-class scores of figure 2 on the same samples: a folder without DONE, or curves
    whose rejection at 90% is another one (here the small test set's), stop the drawing."""
    monkeypatch.setattr(V.C.P, "DATA", tmp_path)
    d = tmp_path / "curves_v2/large_linear"
    d.mkdir(parents=True)
    with pytest.raises(SystemExit, match="no DONE"):
        V.big_curves("linear")
    src = ROOT / "experiments/FIGS/data/v2"
    for f in (src / "curves_v2/pairs188_probe_rwc").glob("mtx-*.json"):
        doc = json.loads(f.read_text())
        doc["curves"][V.BBCC]["cut"] = {"eps_s": 0.5}       # as on a large sample, enough background jets pass at 90%
        (d / f.name).write_text(json.dumps(doc))
    (d / "DONE").touch()
    (tmp_path / "large_pairs").mkdir()
    doc = json.loads((src / "large_pairs/rejection.json").read_text())
    names = dict(zip(V.NETS + V.BOUND_NETS, ("188", "162", "43", "17", "random", "flavf0", "flavf1r", "flavf1")))
    docs = V.M._load(d)
    for net, name in names.items():
        rej = [float(np.interp(0.9, *V.M.V4.roc_series(docs[m], V.BBCC))) for m in V.R._models(docs, net, V.BBCC)]
        doc[V.BBCC]["linear"]["0.9"]["sets"][name] = {"runs": len(rej), "rejection": rej}
    rejection = tmp_path / "large_pairs/rejection.json"
    rejection.write_text(json.dumps(doc))
    assert V.big_curves("linear").keys() == docs.keys()
    doc[V.BBCC]["linear"]["0.9"]["sets"]["flavf1"]["rejection"][0] *= 1.1
    rejection.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="FLAV_F1"):
        V.big_curves("linear")


@pytest.mark.parametrize("stem", ["fig3_boundary", "figC_boundary_attentive"])
def test_fig3_boundary_curves(figures, stem):
    """User 29 Dec: rejection of X->cc against X->bb efficiency; Fig. 3: (a, c) the linear probe, (b, d) fine-tuned, the
    nested label sets and the random groupings above, the flavor-boundary groupings below, each the mean of its runs
    (pair_curves) with an SD band in the curve and the ratio panel, and there 188 and 17 classes thin, their means only; the
    appendix's figure both families for the attentive probe; one y range; one legend a row; no run marks."""
    fig = figures[stem]
    panels = _panels(fig)
    ratios = [[r for r in fig.axes if r is not ax and r.get_shared_x_axes().joined(r, ax)][0] for ax in panels]
    assert len({ax.get_ylim() for ax in panels}) == len({ax.get_ylim() for ax in ratios}) == 1
    lin, ft, attn = (V.big_curves(r) for r in ("linear", "fine-tuned", "attentive"))
    flav = V.BOUND_NETS + V.BOUND_REFS
    want = [(lin, V.NETS), (ft, V.NETS), (lin, flav), (ft, flav)] if stem == "fig3_boundary" else [(attn, V.NETS), (attn, flav)]
    if stem == "fig3_boundary":
        assert [ax.get_title() for ax in panels] == ["(a) Linear probe", "(b) Fine-tuned", "(c) Linear probe", "(d) Fine-tuned"]
        assert {V.NESTED_TITLE, V.BOUND_TITLE} <= set(_texts(fig))
    assert len(panels) == len(want)
    paper = _paper_series()
    for ax, rx, (docs, nets) in zip(panels, ratios, want):
        for net in nets:
            eps, rej = V.pair_curves(docs, net, V.BBCC)
            lines = [ln for ln in ax.lines if str(ln.get_color()).lower() == paper[net].lower()]
            assert len(lines) == 1, net
            x, y = lines[0].get_xdata(), lines[0].get_ydata()
            k = np.searchsorted(np.round(eps, 9), np.round(x, 9))
            assert np.allclose(y, rej.mean(axis=0)[k]), net
            thin = net in V.BOUND_REFS and nets == flav
            assert lines[0].get_linewidth() == pytest.approx(V.REF_LW if thin else V.PAPER_LW_CURVE), net
        for panel in (ax, rx):                   # -ca (page read of f3a8dd9): a band in the curve panel too, as Fig. 5
            bands = [c for c in panel.collections if c.get_array() is None and len(c.get_paths())]
            assert len(bands) == len(nets) - (len(V.BOUND_REFS) if nets == flav else 0)
    with V.names():
        name = lambda nets, refs: [S.LEGEND[n] + (" (reference)" if n in refs else "") for n in nets]      # noqa: E731
        assert [[t.get_text() for t in leg.get_texts() if t.get_text().strip()] for leg in fig.legends] == (
            [name(V.NETS, ()), name(flav, V.BOUND_REFS)] if stem == "fig3_boundary" else [name(V.NETS + V.BOUND_NETS, ())])
    assert "one run" not in _texts(fig)
    # RWHFIGS (user RW-H): a thin guide at 90% signal efficiency through every panel
    for panel in (*panels, *ratios):
        assert [ln for ln in panel.lines if list(ln.get_xdata()) == [0.9, 0.9]
                and ln.get_color() == V.CURVE_REFERENCE["color"] and ln.get_linewidth() == V.CURVE_REFERENCE["linewidth"]]


def test_rwe_one_vocabulary_in_every_paper_figure(figures):
    """User RW-E (b): no paper figure says scheme, partition, "(nested)", reassignment, one run, seed or run 1/2
    ("nested label sets" is the paper's term)."""
    bad = re.compile(r"scheme|partition|\(nested\)|reassign|one run|seed|\brun [12]\b", re.I)
    assert not {stem: hits for stem in STEMS if (hits := [t for t in _texts(figures[stem]) if bad.search(t)])}


def test_figE1_names(figures):
    """RWEFIGS 6: x label, the six ticks in the paper's names, "mass regression output"."""
    fig = figures["figE1_mass"]
    ax = [a for a in fig.axes if a.lines][0]
    assert "Pretraining label set" in _texts(fig)
    assert [t.get_text().replace("\n", " ") for t in ax.get_xticklabels()] == [
        "188 classes", "162 classes", "43 classes", "17 classes", "162 classes + mass target",
        "17 classes + mass target"]
    assert [t.get_text() for t in fig.legends[0].get_texts()][1] == "mass regression output"
    # RWFFIGS 3 (rule i): (a) the MLP probe, open, all six; (b) the mass regression output, filled, the two with one
    a, b = _panels(fig)
    assert a.get_ylim() == b.get_ylim() and "MLP probe" in a.get_title() and "Mass regression" in b.get_title()
    assert len(_marks(a)) == 6 and all(ln.get_markerfacecolor() in ("white", "w") for ln in _marks(a))
    assert len(_marks(b)) == 2 and not [ln for ln in _marks(b) if ln.get_markerfacecolor() in ("white", "w")]
    assert [t.get_text().replace("\n", " ") for t in b.get_xticklabels()] == [
        "162 classes + mass target", "17 classes + mass target"]
    assert len([ln for ax in (a, b) for ln in ax.lines if ln.get_linestyle() == "--"]) == 2      # soft-drop in both


def test_fig4_size_panels_only(figures):
    """RWGFIGS 3: Fig. 4 is (a, b) alone (the heavy-flavor rows are Fig. 2's), the lower panels lines with SD bands."""
    fig = figures["fig4_finetune"]
    assert [ax.get_title() for ax in _panels(fig)] == [
        "(a) JetClass-II, 188 classes", "(b) JetClass, 10 classes"]
    assert V.FIG4_HEADING in _texts(fig) and fig.legends[0].get_title().get_text() == V.ROWS_HEADING
    assert _texts(fig).count("Number of labeled jets") == 2
    lowers = [a for a in fig.axes if a.get_label() == V.RATIO_LABEL]
    for rx, (task, _) in zip(lowers, V.SIZE_TASKS):          # a set read at one size alone: its marker and bar
        assert len(_marks(rx)) == len([n for n in V._size_nets() if len(V.ft_size_runs(task)[0][n]) == 1])
    assert len(lowers) == 2
    assert all(rx.get_ylabel().startswith("Model minus") for rx in lowers)
    with V.names():                         # the lower curves carry their set's shape, as the upper ones
        assert all({ln.get_marker() for ln in rx.lines if len(ln.get_xdata()) > 2} == {S.MARKERS[n] for n in V.SIZE_SETS[1:]}
                   for rx in lowers)
    assert len(fig.axes) == 4


def test_fig5_efficiencies_and_recall(figures):
    """User 29 Dec: (a, b) the resonance efficiencies of the classifier on the class token, (c, d) of the linear probe on the
    mean particle token, all open (frozen networks), one marker a pretraining at the mean of its runs, the token in every
    title; below, the ten JetClass classes' paired recall change with the same rows and x, (e) linear probe (open), (f)
    fine-tuned (filled), their key above them."""
    fig = figures["fig5_transfer"]
    at = {a.get_title()[:3]: a for a in _panels(fig)}
    assert list(at) == [f"({k})" for k in "abcdef"]
    vals = V.resonance_values()
    for ax, (tok, token), sig in zip(at.values(), [t for t in V.RES_TESTS for _ in "ab"], ("xbb", "xbs") * 2):
        nets = V.NETS + ((V.SS.SSL,) if "mean" in token else ())
        assert ax.get_title().endswith(f", {token}") and set(vals[tok, sig]) == set(nets)
        got = sorted((float(ln.get_ydata()[0]), float(ln.get_xdata()[0])) for ln in _marks(ax))
        assert [y for y, _ in got] == [*V.RANK_Y, V.RANK_SSL_Y][:len(nets)]
        assert [x for _, x in got] == pytest.approx([V.mean_sd(vals[tok, sig][n])[0] for n in nets])
        assert all(ln.get_markerfacecolor() in ("white", "w") for ln in _marks(ax))
    assert [len({at[f"({k})"].get_xlim() for k in row}) for row in ("ab", "cd")] == [1, 1]     # one range a test
    cx, dx = at["(e)"], at["(f)"]
    assert [t.get_text() for t in cx.get_yticklabels()] == [S.JC1_TEX[c] for c in S.JC1_CLASSES]
    assert cx.get_xlim() == dx.get_xlim() and cx.get_ylim() == dx.get_ylim()
    for ax, (fname, _, filled) in zip((cx, dx), V.JC1_RECALL):
        marks = _marks(ax)
        assert len(marks) == len(S.JC1_CLASSES)
        assert all((ln.get_markerfacecolor() not in ("white", "w")) == filled for ln in marks)
        assert sorted(float(ln.get_xdata()[0]) for ln in marks) == pytest.approx(
            sorted(V.mean_sd(r)[0] for r in V.jc1_recall_change(fname)))
    assert {V.RES_XLABEL, V.RECALL_XLABEL, V.RECALL_HEADING, V.ROWS_HEADING} <= set(_texts(fig))
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "188 classes (reference)", "17 classes, linear probe", "17 classes, fine-tuned"]
    assert [ln.get_markerfacecolor() == "white" for ln in fig.legends[0].get_lines()[1:]] == [True, False]     # as in (e), (f)


def _category_ticks(ax):
    """(axis index 0 = x or 1 = y, tick positions) of ax's category axis (fixed ticks with fixed names), else None."""
    for i, axis in enumerate((ax.xaxis, ax.yaxis)):
        if isinstance(axis.get_major_formatter(), matplotlib.ticker.FixedFormatter):
            return i, np.asarray(axis.get_major_locator().locs, float)
    return None


def test_rule_i_one_marker_per_position(figures):
    """User RW-F (i): in every paper figure, no two markers share one row or one category position, by offset or
    otherwise: each marker is assigned to its nearest category tick, and no tick gets two. (Training-size and
    efficiency axes are continuous, not categories; -ca has their reading.)"""
    seen = 0
    for stem in STEMS:
        for ax in figures[stem].axes:
            cat = _category_ticks(ax)
            if cat is None or not _marks(ax):
                continue
            i, ticks = cat
            at = [int(np.argmin(np.abs(ticks - float((ln.get_xdata(), ln.get_ydata())[i][0])))) for ln in _marks(ax)]
            assert len(at) == len(set(at)), (stem, ax.get_title(), sorted(at))
            seen += 1
    assert seen >= 8        # Fig. 2 (6), Fig. 5 (2)


def test_rule_i_would_catch_an_offset_pair():
    """The rule-i check fails on two markers dodged around one category, as Fig. 5(c) drew them before RW-F."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0, 1]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["a", "b"]))
    ax.plot([1.0], [0.0 - 0.17], marker="o")
    ax.plot([2.0], [0.0 + 0.17], marker="o")
    i, ticks = _category_ticks(ax)
    at = [int(np.argmin(np.abs(ticks - float(ln.get_ydata()[0])))) for ln in _marks(ax)]
    assert i == 1 and len(at) != len(set(at))
    plt.close(fig)


def test_the_body_font_is_embedded_as_true_truetype():
    """RWDFIGS (-ca, 16 Dec: poppler's "Mismatch between font type and embedded font file"): matplotlib embeds every
    Type 42 font as TrueType (FontFile2), so the body font must have TrueType outlines (glyf), not CFF; no Type 3."""
    from fontTools.ttLib import TTFont
    from matplotlib import font_manager
    V.v2_style()
    for style, weight in (("normal", "normal"), ("italic", "normal"), ("normal", "bold")):
        path = font_manager.findfont(font_manager.FontProperties(family=S.BODY_FONT, style=style, weight=weight),
                                     fallback_to_default=False)
        f = TTFont(path)
        assert "glyf" in f and "CFF " not in f and f["name"].getDebugName(1) == S.BODY_FONT, (style, weight, path)
    assert matplotlib.rcParams["pdf.fonttype"] == 42


def test_rwd2_greyscale_names_and_math_text(tmp_path, figures):
    """RWD2FIGS (user RW-D2): 17 classes at least 3:1 against white, still the lightest nested set; the flavor-boundary
    groupings named and coloured as Fig. 3 in every figure; the 1% guide darker; the maths glyphs extract as the
    characters they draw (style_v3.math_tounicode), not their TeX font positions ("!" for an arrow)."""
    def lum(h):
        lin = [(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in
               (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    assert 1.05 / (lum(V.V2_SERIES["R16_Q1"]) + 0.05) >= 3.0
    with V.names():
        assert S.LEGEND["FLAV_F1R"] == "four-quark decays split at random"
        assert {n: S.SERIES[n] for n, *_ in V.BOUND_SETS} == {n: c for n, _, c, _ in V.BOUND_SETS}
    assert "four-quark decays split at random" in _texts(figures["fig3_boundary"])
    assert V.CURVE_REFERENCE["linewidth"] >= 0.8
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

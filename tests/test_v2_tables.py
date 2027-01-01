"""Tables 1-3 of the rewritten paper (experiments/FIGS/mlst_v2_tables.py; PI 2026-11-24, LEDGER RW-4, RW-9)."""
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import mlst_v2_tables as V  # noqa: E402

MAPS = V.class_maps(ROOT)


@pytest.mark.parametrize("pm, want", [(r"0.4348\,$\pm$\,0.0004", "0.4348(4)"), (r"0.4328\,$\pm$\,0.0010", "0.4328(10)"),
                                      (r"72.8\,$\pm$\,2.4", "72.8(2.4)"), (r"1{,}800\,$\pm$\,60", "1{,}800(60)"),
                                      ("0.4340", "0.4340"), ("$>$0.9999", "$>$0.9999")])
def test_paren(pm, want):
    assert V.paren(pm) == want


def test_marks_of_the_nested_label_sets():
    """Each coarser label set merges what the finer one merges and more; the coarsest keeps prong number and type."""
    n = len(V.DISTINCTIONS)
    assert V.marks(MAPS, "L188") == [True] * n
    assert V.marks(MAPS, "L162") == [False] + [True] * (n - 1)
    assert V.marks(MAPS, "R42_Q1") == [False] * (n - 2) + [True, True]
    assert V.marks(MAPS, "R16_Q1") == [False] * (n - 1) + [True]


def test_classes_and_the_class_of_xbb():
    assert [V.counts(MAPS[a]) for a in V.NESTED] == [(161, 27), (161, 1), (42, 1), (16, 1)]
    assert V.bb_class(MAPS["L162"]) == r"$X\to b\bar b$ alone"
    assert V.bb_class(MAPS["R42_Q1"]) == r"decays to $b\bar b$, $bc$ or $bq$"
    assert V.bb_class(MAPS["R16_Q1"]) == "every decay to two quarks or gluons"


def test_the_models_table_has_one_row_per_objective():
    """Table 1: the nested label sets, the random groupings, the groupings of the four-quark decays, the models with matching, the
    self-supervised model and those with the mass target, each with what its labels tell apart, read from the label maps, and the
    number of runs; a wrong count stops the build."""
    runs = {**{a: ["a", "b", "c"] for a in V.NESTED}, **{m: ["a", "b"] for m, _ in V.MASS},
            **{c: ["a"] for c in MAPS if c.startswith("RAND2_p")}, **{c: ["a", "b"] for c in V.FLAV}}
    tex = V.table_models(MAPS, runs, ssl=3)
    assert tex.count(r"\begin{table}") == 1 and "sideways" not in tex and "landscape" not in tex
    rows = {c[0].removeprefix(r"\quad ").strip(): c[1:] for ln in tex.splitlines() if ln.startswith((r"\quad", "Total"))
            for c in [re.split(r"\s*&\s*", ln.removesuffix(r" \\"))]}
    y, n, most = r"\checkmark", "--", r"91\%"      # 20 of the 22 pairs that differ in e and mu
    full, coarse = ["188", y, y, y, y], ["17", n, n, n, n]
    assert rows == {
        "188 classes": [*full, "3"], "162 classes": ["162", y, y, y, n, "3"], "43 classes": ["43", n, y, y, n, "3"], "17 classes": [*coarse, "3"],
        "17 classes (random)": ["17", r"72\%", r"40\%", r"44\%", n, r"5\,$\times$\,1"],
        "four-quark decays in one label": ["17", most, n, n, n, "2"], "four-quark decays split at random": ["17", most, n, n, n, "2"],
        "four-quark decays split by $b$ quarks": ["17", most, n, y, n, "2"],
        "188 classes + matching": [*full, "3"], "17 classes + matching": [*coarse, "3"],
        "self-supervised": ["none", "", "", "", "", "3"],
        "162 classes + mass regression": ["162", y, y, y, n, "2"], "17 classes + mass regression": [*coarse, "2"],
        "Total": [""] * 5 + ["36"]}
    with pytest.raises(SystemExit):
        V.table_models(MAPS, {**runs, "L188": ["a", "b"]})


def test_a_bound_in_a_percent_column_is_scaled():
    """A spread printed as a bound (below 0.001 of a fraction) is in percent too (draft 8f085fe, Table E1)."""
    assert V.pct(r"0.843\,$\pm$\,$<$0.001") == r"84.3\,$\pm$\,$<$0.1"


def test_table_cell_reads_one_cell_or_stops():
    tex = "\n".join([r"\begin{tabular}{lcc}", r"\toprule", r"\multicolumn{3}{l}{top tagging} \\", r"ours & 1 & 2{,}799\,$\pm$\,56 \\",
                     r"\multicolumn{3}{l}{quark/gluon tagging} \\", r"ours & 3 & 84.3\,$\pm$\,0.1 \\", r"\end{tabular}"])
    assert V.table_cell(tex, 0, "top tagging", "ours", 2) == r"2{,}799\,$\pm$\,56"
    assert V.table_cell(tex, 0, "quark/gluon tagging", "ours", 2, False) == "84.3"
    with pytest.raises(SystemExit):
        V.table_cell(tex, 0, None, "ours", 2)


def test_class_map_has_every_class_once_with_its_coarser_classes():
    """Table A1 (2026-11-25): 188 rows, unique names, each 162/43/17 number the map's, every row printed."""
    rows = V.classmap_rows(MAPS)
    assert len(rows) == 188 and len({r[1] for r in rows}) == 188 and sorted(r[0] for r in rows) == list(range(1, 189))
    by_number = {int(MAPS["L188"][k]) + 1: k for k in MAPS["L188"]}
    for n188, name, n162, n43, n17 in rows:
        k = by_number[n188]
        assert (n162, n43, n17) == tuple(int(MAPS[a][k]) + 1 for a in ("L162", "R42_Q1", "R16_Q1"))
        assert name == V.class_name(k)
    tex = V.table_classmap(MAPS)          # RW-C 4: one row per 43-class class, members listed, QCD in one row
    body = tex[tex.index(r"\endlastfoot"):]
    assert body.count(r"\\") == len({r[3] for r in rows})
    assert all(r[1].replace(r"$X\to ", "$") in body for r in rows if not r[1].startswith("QCD"))
    assert r"all \LitJetClassTwoNQcdClasses{} QCD classes" in body and "QCD $" not in body
    assert V.class_name("X_bb") == r"$X\to bb$" and V.class_name("QCD_bb") == "QCD $bb$"
    assert V.class_name("X_YY_bbcc") == r"$X\to YY\to bbcc$"


def test_strip_bold_keeps_the_cell():
    assert V.strip_bold(r"a & {\fontseries{b}\selectfont 1{,}800\,$\pm$\,60} & b") == r"a & 1{,}800\,$\pm$\,60 & b"


def test_value_table_pending_one_place_per_column_no_bold():
    """GO-6 (PI 2026-11-24): mean +- SD, one number of decimals per column, the SD to the same decimals, no bold."""
    vals = {"p": [0.4348, 0.4351, 0.4344], "q": [0.331, 0.312, 0.350], "r": [0.4215, 0.4230, 0.4200], "s": [None, 0.1],
            "o": [0.4340]}
    cols = [("x", lambda a: vals[a])]
    body, missing = V.value_table(cols, [("P", "p", 3), ("Q", "q", 3), ("R", "r", 3), None, ("S", "s", 2), ("O", "o", 1)],
                                  V.PENDING)
    assert missing == [("S", "x")] and body[3] == r"\midrule" and body[4] == r"S & pending \\"
    assert not any(r"\textbf" in b for b in body)
    assert body[0] == r"P & 0.4348\,$\pm$\,0.0004 \\" and body[1] == r"Q & 0.3310\,$\pm$\,0.0190 \\"
    assert body[5] == r"O & 0.4340 \\"


def test_a_spread_that_rounds_to_zero_prints_as_zero_at_the_columns_decimals():
    """User 2026-12-15 (RW-C 4, withdrawing the '<' bound of RW-T 1): fixed decimals per column; a spread that rounds to
    zero there prints as zero at those decimals (84.32 +- 0.00); runs that agree exactly print the common value."""
    vals = {"p": [0.787, 0.800, 0.813], "p2": [0.687, 0.700, 0.713], "p3": [0.587, 0.600, 0.613],
            "q": [0.8430, 0.8433, 0.8436], "z": [0.9, 0.90002, 0.90004], "r": [0.8425, 0.8425]}
    rows = [("P", "p", 3), ("P2", "p2", 3), ("P3", "p3", 3), ("Q", "q", 3), ("Z", "z", 3), ("R", "r", 2)]
    body, missing = V.value_table([("x", lambda a: vals[a])], rows, V.PENDING)
    assert not missing
    assert body[0] == r"P & 0.800\,$\pm$\,0.013 \\" and body[3] == r"Q & 0.843\,$\pm$\,0.000 \\"
    assert body[4] == r"Z & 0.900\,$\pm$\,0.000 \\" and r"\pm" not in body[5]
    body, _ = V.value_table([("x", lambda a: vals[a])], rows[:3], V.PENDING)     # the other cells keep the column's
    assert body[0] == r"P & 0.800\,$\pm$\,0.013 \\"


def test_accuracy_in_percent_one_place_per_column():
    """PI 2026-11-25 (LEDGER 32.3): accuracy columns in percent, scaled before the decimals are chosen; a reused table's
    accuracy column moves its decimal point exactly, and a new block's header resets the column."""
    vals = {"p": [0.4348, 0.4351, 0.4344], "q": [0.331, 0.312, 0.350]}
    body, _ = V.value_table([("JetClass-II accuracy", lambda a: vals[a])], [("P", "p", 3), ("Q", "q", 3)], V.PENDING)
    assert body[0] == r"P & 43.48\,$\pm$\,0.04 \\" and body[1] == r"Q & 33.10\,$\pm$\,1.90 \\"
    assert V.pct(r"0.71658\,$\pm$\,0.00022") == r"71.658\,$\pm$\,0.022" and V.pct("0.940") == "94.0"
    tab = "\n".join([r"\toprule", r" & parameters & accuracy \\", r"\midrule", r"ParT & 2.14\,M & 0.836 \\",
                      r"\toprule", r" & AUC & Rej \\", r"\midrule", r"ParT & 0.9858 & 0.5 \\"])
    out = V.percent_columns(tab)
    assert r"accuracy (\%)" in out and r"ParT & 2.14\,M & 83.6 \\" in out and r"ParT & 0.9858 & 0.5 \\" in out


def test_our_rows_follow_the_published_precision():
    """PI 2026-11-25 (LEDGER 33.4): our rows at the published rows' decimals; JetClass AUC one-versus-one."""
    tab = "\n".join([r"\toprule", r" & AUC & Rej \\", r"\midrule", r"\multicolumn{3}{@{}l}{JetClass} \\",
                      r"ParT & 0.9834 & -- \\", r"fine-tuned from 188 classes (this work) & 0.981234\,$\pm$\,0.000012 & -- \\",
                      r"\multicolumn{3}{@{}l}{top tagging} \\", r"ParT & 0.9858 & 413\,$\pm$\,16 \\",
                      r"trained from scratch (this work) & 0.98524\,$\pm$\,0.00008 & 358.4\,$\pm$\,11.2 \\"])
    ovo = {"188 classes": {"auc_ovo": 0.98590661, "auc_ovo_sd": 1.2e-05}, "trained from scratch": {"auc_ovo": 0.9822, "auc_ovo_sd": 0.0003}}
    out = V.published_precision(tab, ovo)     # the one-versus-one value replaces the printed one (a heading with {@{}l})
    assert r"(this work) & 0.9859\,$\pm$\,0.0000 & --" in out    # RW-C 4: a spread below the column's unit prints as zero
    assert r"(this work) & 0.9852\,$\pm$\,0.0001 & 358\,$\pm$\,11" in out


def test_table4_resolution_in_percent_one_decimal_response_three():
    """PI 2026-11-26 (LEDGER 34.4): resolution in percent with one decimal, response with three, from the unrounded
    values (a printed 0.0055 cannot be rounded to three decimals); a spread that rounds to zero is printed to its first
    significant digit in that cell alone (user 2026-12-12)."""
    tex = "\n".join([r"\begin{tabular}{lcc}", r"\toprule", r" & resolution & median response \\", r"\midrule",
                     r"\multicolumn{3}{l}{\textit{MLP probe on the frozen features}} \\",
                     r"\Kfull{} classes & 0.21806\,$\pm$\,0.00189 & 0.9919\,$\pm$\,0.0021 \\",
                     r"\Kres{} classes + mass regression & 0.15726\,$\pm$\,0.00003 & 0.9992\,$\pm$\,0.0055 \\",
                     r"soft-drop mass & 0.24485\,$\pm$\,0.00062 & 0.9294\,$\pm$\,0.0004 \\", r"\bottomrule"])
    vals = {("mlp", r"\Kfull{} classes"): (0.218061, 0.001891, 0.99191, 0.00209),
            ("mlp", r"\Kres{} classes + mass regression"): (0.157263, 0.000031, 0.999204, 0.005549),
            ("sd", "soft-drop mass"): (0.244851, None, 0.929402, None)}   # LEDGER 37 1.8: one evaluation, no spread
    out = V.mass_columns(tex, vals).split("\n")
    assert out[2] == r" & resolution (\%) & median response \\"
    assert out[4].startswith(r"\multicolumn")
    # user 2026-12-12: the 0.003 spread rounds to zero at one decimal, so that cell alone is printed to its first digit
    assert out[5] == r"\Kfull{} classes & 21.8\,$\pm$\,0.2 & 0.992\,$\pm$\,0.002 \\"
    assert out[6] == r"\Kres{} classes + mass regression & 15.7\,$\pm$\,0.0 & 0.999\,$\pm$\,0.006 \\"   # RW-C 4
    assert out[7] == r"soft-drop mass & 24.5 & 0.929 \\"
    with pytest.raises(SystemExit):
        V.mass_columns(tex, {})


def test_generated_tables_float_to_the_top():
    """PI 2026-11-26 (LEDGER 34.4): tables float to the top of a page."""
    for f in ("mlst_v2_tables", "app_tables"):
        assert "[htbp]" not in (ROOT / f"experiments/FIGS/{f}.py").read_text()


def test_a_power_of_ten_macro_keeps_the_space_after_it():
    """User 2026-12-11: "10^6 jets" printed as "106jets"; every macro holding a power of ten ends in \\xspace, other
    macros are untouched, and every document that inputs the macro files loads xspace."""
    tex = "\n".join([r"\newcommand{\FtSizeESix}{\ensuremath{10^{6}}}", r"\newcommand{\VMlpLr}{$10^{-3}$}  % lr {x}",
                     r"\newcommand{\VLr}{\ensuremath{5\times10^{-4}}}", r"\newcommand{\VAcc}{43.48}",
                     r"\newcommand{\VDone}{\ensuremath{10^{5}}\xspace}"])
    out = V.space_after_powers(tex).split("\n")
    assert out[0] == r"\newcommand{\FtSizeESix}{\ensuremath{10^{6}}\xspace}"
    assert out[1] == r"\newcommand{\VMlpLr}{$10^{-3}$\xspace}  % lr {x}"
    assert out[2] == r"\newcommand{\VLr}{\ensuremath{5\times10^{-4}}\xspace}"
    assert out[3] == r"\newcommand{\VAcc}{43.48}" and out[4] == r"\newcommand{\VDone}{\ensuremath{10^{5}}\xspace}"
    assert re.search(r"^\\usepackage\{xspace\}", (ROOT / "paper/journal/v2/checkpoint.tex").read_text(), re.M)


@pytest.mark.parametrize("mean, sd, places, want", [(84.31817, 0.00029, 3, r"84.318\,$\pm$\,0.000"),
                                                    (84.329, 0.020, 3, r"84.329\,$\pm$\,0.020"),
                                                    (15.731, 0.0042, 2, r"15.73\,$\pm$\,0.00"),
                                                    (0.5, 0.0, 2, "0.50")])
def test_a_spread_that_rounds_to_zero_prints_as_zero(mean, sd, places, want):
    """User 2026-12-15 (RW-C 4): a cell whose SD rounds to zero at its column's decimals prints zero at those decimals;
    runs that agree exactly print the value alone."""
    assert V.pm_digits(mean, sd, places) == want


def test_a_split_table_continues_under_one_number():
    """User 2026-12-12: Table D1's last row ran under the page number; its second tabular is a float of its own."""
    tab = "\\begin{tabular}{l}\nROW \\\\\n\\end{tabular}"
    tex = V.reuse({"k": tab.replace("ROW", "first") + "\n" + tab.replace("ROW", "second")}, "k", "Cap.", "tab:x", split=True)
    assert tex.count(r"\begin{table}") == 2 and tex.count(r"\ContinuedFloat") == 1 and tex.count(r"\label{tab:x}") == 1
    assert tex.index("first") < tex.index(r"\ContinuedFloat") < tex.index("second")


def test_table4_differences_are_measured_and_a_significant_one_never_stops_the_build():
    """User 2026-12-12 (B2): every Table 4 difference with a stored test is in the build's table of tests, each model
    pretrained with the mass regression against the same label set; until the 4.7 text states it, a row is measured,
    and neither a significant one nor one within the spread stops the build or counts as an AUC pass."""
    import mlst_results as R
    rows = [(h, a, b) for c, h, a, b, w in V.claims(R, {}) if w == "measure" and c.startswith("Table 4")]
    assert len(rows) == 16 and {(a, b) for _, a, b in rows} == set(V.MASS)    # 16: + Rej90 (user 2026-12-13, 1c)
    spec = {(h, a, b) for h, rs in R.TESTS for a, b, _ in rs}
    assert all(r in spec for r in rows), [r for r in rows if r not in spec]
    tested = {r: (1.0, 0.1, 0.1, 0.1, 0.2) if i % 2 else (0.1, 0.1, 0.1, 0.1, 0.2) for i, r in enumerate(rows)}
    lines, bad = V.check_claims(R, tested)
    assert not [x for x in bad if "Table 4" in x]
    assert sum("wants measure" in x and x.endswith("  significant") for x in lines) == 8


def test_the_inputs_table_has_the_layout_of_the_particle_transformer_paper():
    """RW-C 4: Table B1 is the input and its meaning in three groups, then a mark for JetClass-II, top tagging and quark-gluon,
    built from the reused table's marks; an input it does not know stops the build."""
    rows = [f"{v} & $\\bullet$ & -- \\\\" for _c, v, _d in V.INPUT_ROWS]
    tex = V.table_inputs("\n".join([r"input & top & quark/gluon \\"] + rows))
    assert r"Feature & Definition & JetClass-II & tagging & gluon \\" in tex
    assert tex.index("Kinematics") < tex.index("Particle type") < tex.index("Track displacement")
    assert r"& \checkmark & \checkmark & -- \\" in tex
    with pytest.raises(SystemExit):
        V.table_inputs("\n".join([r"input & top & quark/gluon \\"] + rows[1:]))


def test_the_published_table_has_one_block_per_benchmark():
    """RW-C 4: Table D1 merges each benchmark's two tabulars into one block (parameters, accuracy, AUC, Rej50, Rej30);
    the training-set column leaves."""
    def tab(head, rows):
        return "\n".join([r"\begin{tabular*}{\linewidth}{lccc}", r"\toprule", head, r"\midrule",
                          r"\multicolumn{4}{@{}l}{x} \\", *rows, r"\bottomrule", r"\end{tabular*}"])
    a = tab(r" & parameters & training jets & accuracy (\%) \\", [r"ParT & 2.14\,M & 1.2\,M & 94.0 \\"])
    b = tab(r" & AUC & Rej$_{50\%}$ & Rej$_{30\%}$ \\", [r"ParT & 0.9858 & 413 & 1{,}602 \\", r"EFP & 0.98 & -- & 384 \\"])
    out = V.published_blocks("\n".join([a, b, a, b]))
    assert r"ParT & 2.14\,M & 94.0 & 0.9858 & 413 & 1{,}602 \\" in out
    assert r"EFP & -- & -- & 0.98 & -- & 384 \\" in out and "training jets" not in out
    assert out.count(r"\textit{Top quark tagging}") == 1 and out.count(r"\textit{Quark--gluon discrimination}") == 1
    # RW-E a (user 2026-12-16): a single-run row never reaches the table
    kin = tab(r" & AUC & Rej$_{50\%}$ & Rej$_{30\%}$ \\", [r"188 classes, kinematic inputs only & 0.98 & 400 & 1{,}500 \\"])
    assert "kinematic inputs only" not in V.published_blocks("\n".join([a, kin, a, b]))
    # this work's rows under names that fit on one line
    own = tab(r" & AUC & Rej$_{50\%}$ & Rej$_{30\%}$ \\", [n + r" & 0.98 & 400 & 1{,}500 \\" for n in V.THIS_WORK])
    got = V.published_blocks("\n".join([a, own, a, b]))
    assert "\nthis work & " in got and "\nthis work, fine-tuned & " in got and "(this work)" not in got

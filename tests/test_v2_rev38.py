"""experiments/FIGS/v2_rev38.py (ledger 38 evidence): seed pairing, training-size names, the pair confusion ratio of E3
and the E10 share on a toy label map."""
import importlib.util
import json
import math
import pathlib
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v2_rev38", ROOT / "experiments/FIGS/v2_rev38.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)



def _zero_diffs(rows):
    """Differences for aux_table (user 2026-12-15, RW-T 4: Table 3 prints a difference column per label set)."""
    return [(g, row, {n: (0.0, 1.0) for n, _w, _wo in V.AUX_PAIRS}, "K") for g, row, *_ in rows]

def test_runs_pair_by_seed_not_by_position():
    runs = {"a": ["mtx-a-s2", "mtx-a-s1"], "b": ["mtx-b-s1", "mtx-b-s2", "mtx-b-s3"], "c": ["mtx-c-s1"]}
    assert V._seeds(runs, "a", "b") == [("mtx-a-s2", "mtx-b-s2"), ("mtx-a-s1", "mtx-b-s1")]
    with pytest.raises(SystemExit):
        V._seeds(runs, "a", "c")
    with pytest.raises(SystemExit):
        V._seeds(runs, "b", "a")


def test_training_size_names_are_letters():
    assert V._nword(10_000) == "EFour" and V._nword(300_000) == "ThreeEFive"
    assert V._nword(1_200_000) == "OneTwoEFive"


def test_e3_ratio_and_e10_share_on_a_toy_map(tmp_path):
    names = [f"label_X_c{i}" for i in range(180)] + [f"label_QCD_k{i}" for i in range(8)]
    d = tmp_path / "configs/labelmaps"
    d.mkdir(parents=True)
    (d / "rung_label_maps.v1.csv").write_text("jet_label,class_name\n" + "".join(f"{i},{n}\n" for i, n in enumerate(names)))
    own = {n: n for n in names}
    groups = {"A": {**own, names[1]: names[0]}, "B": dict(own),
              "R16_Q1": {**own, names[1]: names[0], names[2]: names[0]}}
    R = types.SimpleNamespace(RAND=("A", "B"), _groups=lambda root: groups,
                              _orbits=lambda root: ({names[0]: "o", names[1]: "o"}, {}))
    a = np.eye(188) * 100
    a[0, 0] = a[1, 1] = 90
    a[0, 1] = a[1, 0] = 10
    (tmp_path / "e38").mkdir()
    (tmp_path / "e38/confusion_rand.json").write_text(json.dumps(
        {"models": {"ma": {"counts": a.tolist()}, "mb": {"counts": (np.eye(188) * 100).tolist()}}}))
    out, _ = V.e3(R, tmp_path, tmp_path, {"A": ["ma"], "B": ["mb"]})
    # only (0, 1) is merged in one grouping and apart in the other: c_A = 10.5 / 100, c_B = 0.5 / 100
    assert out["VEThreeAllN"] == "1" and out["VEThreeHeavyN"] == "1" and out["VEThreeSeenN"] == "1"
    assert out["VEThreeAllMedian"] == f"{math.log(21):.2f}" and out["VEThreeAllMedianRatio"] == "21.00"
    # the 17-class set merges (0,1), (0,2), (1,2): A keeps two of three apart, B all three
    assert out["VETenPairs"] == "3" and out["VETenSharePOne"] == "67" and out["VETenSharePTwo"] == "100"
    assert out["VETenShareMean"] == "83"


def test_a_value_that_rounds_to_zero_prints_without_a_sign():
    import sys
    sys.path.insert(0, str(ROOT / "experiments/FIGS"))
    import make_tables as MT
    assert MT.fmt_pm(-0.004, 2.1) == "0.0\\,$\\pm$\\,2.1" and MT._fixed(-0.04, 1) == "0.0"


def test_caption_facts_from_the_stored_outputs(tmp_path):
    """Mass-window counts must agree across every benchmark output; the validation accuracy is each run's best of its
    last ten epochs, averaged over runs (ledger 38, caption facts)."""
    for sig, n in (("xbb", 11), ("xbs", 12)):
        (tmp_path / "xbx" / sig).mkdir(parents=True)
        for m in ("a", "b"):
            (tmp_path / "xbx" / sig / f"{m}.json").write_text(json.dumps(
                {"signals": {sig: {"n_qcd_in_window": 2000, "n_sig_in_window": n}}}))
    (tmp_path / "compute").mkdir()
    for m, top in (("c1", 0.78), ("r1", 0.66), ("r2", 0.68)):
        eps = [{"val_acc": 0.1}] * 5 + [{"val_acc": top - 0.01}] * 9 + [{"val_acc": top}]
        (tmp_path / "compute" / f"{m}.json").write_text(json.dumps({"epochs": eps}))
    out, _ = V.captions(tmp_path, {"R16_Q1": ["c1"], "P1": ["r1"], "P2": ["r2"]}, ("P1", "P2"))
    assert out["VXbxNQcdWindow"] == "2{,}000" and out["VXbbNSigWindow"] == "11" and out["VXbsNSigWindow"] == "12"
    assert out["VValAccCoarsePct"] == "78" and out["VValAccRandPct"] == "67"
    (tmp_path / "xbx" / "xbb" / "c.json").write_text(json.dumps({"signals": {"xbb": {"n_qcd_in_window": 1999,
                                                                                    "n_sig_in_window": 11}}}))
    with pytest.raises(SystemExit):
        V.captions(tmp_path, {"R16_Q1": ["c1"], "P1": ["r1"], "P2": ["r2"]}, ("P1", "P2"))


def test_bottom_charm_pairs_and_shares():
    """Ledger 38 F round 1 (B5): pairs that differ only by b <-> c, and the share a label set keeps apart."""
    cls = ["X_bb", "X_cc", "X_bq", "X_cq", "X_bc", "X_qq", "X_YY_bbqq", "X_YY_ccqq", "X_YY_bccc", "X_YY_bbbc", "QCD_bb"]
    pairs = V.bc_pairs(cls)
    assert ("X_bb", "X_cc") in pairs and ("X_bq", "X_cq") in pairs and ("X_YY_bbqq", "X_YY_ccqq") in pairs
    assert ("X_YY_bccc", "X_YY_bbbc") in pairs and not any("QCD_bb" in p for p in pairs)
    assert not any(set(p) == {"X_bc", "X_qq"} for p in pairs)
    one = {c: c for c in cls}
    coarse = {c: "g" for c in cls}
    rand = {**one, "X_bb": "k", "X_cc": "k"}
    out, _ = V.bc_share({"L188": one, "R42_Q1": one, "R16_Q1": coarse, "RAND2_p1": rand, "RAND2_p2": one})
    n = len(pairs)
    assert out["VBcPairsN"] == str(n) and out["VBcShareMidPct"] == "100" and out["VBcShareCoarsePct"] == "0"
    assert out["VBcShareRandRangePct"] == f"{round(100 * (n - 1) / n)}--100"


def test_per_grouping_table_marks_each_cell():
    pairs = [p for p, _ in V.PAIR_TITLES]
    lines = ["# comment", "pair,label_set,run,status,rej90,n_bkg_pass"]
    lines += [f"{p},RAND2_p{k},mtx-r{k},{'merged' if k % 2 else 'apart'},{100 + k},50" for p in pairs for k in range(1, 6)]
    tex = V.rand_table("\n".join(lines))
    assert r"101\,m & 102\,a & 103\,m & 104\,a & 105\,m \\" in tex and r"\label{tab:randpairs}" in tex
    with pytest.raises(SystemExit):
        V.rand_table("\n".join(lines[:-1]))


def _aux_rows():
    vals = {"L162": {1: 43.0, 2: 44.0, 3: 45.0}, "L162_MASS": {1: 42.5, 2: 43.3},
            "R16_Q1": {1: 41.0, 2: 41.2, 3: 40.9}, "R16_Q1_MASS": {1: 40.4, 2: 40.6}}
    return [("JetClass-II", "fine-tuned accuracy, \\FtSizeESix{} jets (\\%)", vals, "src")]


def test_table4_prints_mean_and_sd_per_model_with_the_runs_of_each():
    """User 2026-12-12 (B2): models as columns; two runs are mean +- SD (ddof 1) too (PI 2026-12-10)."""
    tex = V.aux_table(_aux_rows(), _zero_diffs(_aux_rows()))
    assert r"\label{tab:auxmass}" in tex and r"\textit{JetClass-II}" in tex
    assert r"44.00\,$\pm$\,1.00" in tex and r"42.90\,$\pm$\,0.57" in tex and "42.5, 43.3" not in tex


def _fake_R():
    return types.SimpleNamespace(HEADING={"lp": "lp", "ft": "ft"}, _power=lambda x: "1e6", XBX_HEAD="head",
                                 SUMMARY_XBX=(("xbb", "bb"), ("xbs", "bs")))


FT_HEAD = "JetClass-II, accuracy, ft, 1e6 training jets, mass regression and from scratch"


def test_table_e2_is_the_difference_of_table4_means_with_the_tested_sigma():
    """User 2026-12-13 (review of ab0efa32, 1b; DECISIONS_LEDGER): with minus without, the difference of Table 4's column
    means, +- the combined SD of the build's test; the validation accuracy on the run spreads alone (1c)."""
    tested = {(FT_HEAD, "L162_MASS", "L162"): (-0.011, 0, 0, 0, 0.004),
              (FT_HEAD, "R16_Q1_MASS", "R16_Q1"): (-0.005333, 0, 0, 0, 0.0015)}
    val = {"L162": {1: 56.3, 2: 56.4, 3: 56.35}, "L162_MASS": {1: 55.8, 2: 56.1},
           "R16_Q1": {1: 78.52, 2: 78.53, 3: 78.49}, "R16_Q1_MASS": {1: 78.34, 2: 78.36}}
    rows = _aux_rows() + [("JetClass-II", "validation accuracy, own classes (\\%)", val, "src")]
    diffs = V.aux_diffs(_fake_R(), rows, tested)
    tex = V.aux_diff_table(diffs)
    assert r"\label{tab:massft}" in tex and r"$-$1.10\,$\pm$\,0.40" in tex and r"$-$0.53\,$\pm$\,0.15" in tex
    sd = lambda v: float(np.std(list(v.values()), ddof=1))      # noqa: E731
    d17 = diffs[1][2]["17 classes"]
    assert d17[1] == pytest.approx(math.hypot(sd(val["R16_Q1_MASS"]), sd(val["R16_Q1"])))
    assert V.aux_diff_macros(diffs)["VEtwoFtJcTwoRes"] == r"$-$1.10\,$\pm$\,0.40"
    for bad in ({**tested, (FT_HEAD, "L162_MASS", "L162"): (-0.02, 0, 0, 0, 0.004)},       # tested delta not Table 4's
                {(FT_HEAD, "R16_Q1_MASS", "R16_Q1"): tested[(FT_HEAD, "R16_Q1_MASS", "R16_Q1")]}):    # no test
        with pytest.raises(SystemExit):
            V.aux_diffs(_fake_R(), rows, bad)


def test_the_resolved_cells_are_the_ones_the_text_states():
    """User 2026-12-13 (1d-e): section 4.7 states exactly the resolved differences; the build stops otherwise."""
    diffs = [("g", "r", {"162 classes": (-6.0, 0.2), "17 classes": (-5.0, 0.2)}, "MassRes"),
             ("g", "r", {"162 classes": (-0.5, 0.3), "17 classes": (-0.5, 0.1)}, "FtJcTwo"),
             ("g", "r", {"162 classes": (-0.1, 0.1), "17 classes": (-0.1, 0.03)}, "FtJcOne"),
             ("g", "r", {"162 classes": (-0.4, 0.2), "17 classes": (-0.17, 0.03)}, "Val"),
             ("g", "r", {"162 classes": (-300, 157), "17 classes": (-6, 17)}, "RejNinety")]
    V.check_resolved(diffs)
    diffs[-1] = ("g", "r", {"162 classes": (-300, 90), "17 classes": (-6, 17)}, "RejNinety")
    with pytest.raises(SystemExit):
        V.check_resolved(diffs)


def test_table4_rej90_row_prints_as_table_c3():
    """User 2026-12-13 (item 2): the 162-class Rej90 as Table C3 prints it, 1,430 +- 90 (fmt_pm)."""
    vals = {"L162": {1: 1342.28, 2: 1515.15, 3: 1428.57}, "L162_MASS": {1: 1052.63, 2: 1204.82},
            "R16_Q1": {1: 102.25, 2: 107.01, 3: 113.44}, "R16_Q1_MASS": {1: 89.85, 2: 112.61}}
    tex = V.aux_table([("JetClass-II", "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, linear probe", vals, "src")], _zero_diffs([("JetClass-II", "$X\\to b\\bar b$ vs $X\\to c\\bar c$, Rej$_{90\\%}$, linear probe", vals, "src")]))
    assert r"1{,}430\,$\pm$\,90" in tex


def test_table4_prints_one_place_per_row_and_a_zero_spread_cell_to_its_spread():
    """User 2026-12-12: the source table's place for every cell of a row; a spread that rounds to zero there is printed,
    that cell alone, to its first significant digit (Table E1's 15.726 +- 0.003)."""
    vals = {"L162": {1: 21.89, 2: 21.57, 3: 21.74}, "L162_MASS": {1: 15.7287, 2: 15.7242},
            "R16_Q1": {1: 20.57, 2: 20.89, 3: 21.0}, "R16_Q1_MASS": {1: 15.6001, 2: 15.5678}}
    tex = V.aux_table([("JetClass-II", "mass resolution, MLP probe (\\%)", vals, "src")], _zero_diffs([("JetClass-II", "mass resolution, MLP probe (\\%)", vals, "src")]))
    assert r"21.7\,$\pm$\,0.2" in tex and r"15.7\,$\pm$\,$<$0.1" in tex and r"15.58\,$\pm$\,0.02" in tex
    with pytest.raises(SystemExit):
        V.aux_table([("JetClass-II", "a row without a place", vals, "src")], _zero_diffs([("JetClass-II", "a row without a place", vals, "src")]))


def test_one_decimal_and_point_differences():
    assert V.one_decimal(r"-2.68\,$\pm$\,0.18") == "-2.7" and V.one_decimal("0.43") == "0.4"
    vals = {"a": [0.4215, 0.4220], "b": [0.3609, 0.3611]}
    assert V.diff_pts(lambda col, arm: vals[arm], "acc", "a", "b") == "6.1"


def test_mlp_settings_are_read_from_the_probe_code():
    m = V.mlp_settings(ROOT)
    assert m["VMlpHidden"] == "256" and m["VMlpDropout"] == "0.1" and m["VMlpLr"] == "$10^{-3}$"
    assert m["VMlpWd"] == "$10^{-4}$" and m["VMlpBatch"] == "4{,}096" and m["VMlpStopPatience"] == "33"
    assert m["VMlpLrFactor"] == "0.1" and m["VMlpLrPatience"] == "10" and m["VMlpMinGainPct"] == "0.1"
    assert m["VMlpSeedsWord"] == "three"


def test_fig_e2_data_is_the_relative_change_positive_when_better():
    """User 2026-12-13 (decisions on the 01:40 report, 1): Fig. E2 draws each row of Table E2 as a relative change in
    percent of the value without the regression, positive = better (the mass resolution's sign flipped), bars the
    combined SD over the same value, resolved where |delta| > 3 sigma."""
    res = {"L162": {1: 21.8, 2: 21.6, 3: 21.7}, "L162_MASS": {1: 15.7, 2: 15.7},
           "R16_Q1": {1: 20.8, 2: 20.8, 3: 20.8}, "R16_Q1_MASS": {1: 15.6, 2: 15.6}}
    rows = [("JetClass-II", "mass resolution, MLP probe (\\%)", res, "src")] + _aux_rows()
    diffs = [("JetClass-II", "mass resolution, MLP probe (\\%)", {"162 classes": (-6.0, 0.2), "17 classes": (-5.2, 0.2)},
              "MassRes"),
             ("JetClass-II", "fine-tuned accuracy", {"162 classes": (-1.1, 0.4), "17 classes": (-0.5333, 0.15)}, "FtJcTwo")]
    import csv
    recs = list(csv.DictReader(V.aux_rel_csv(rows, diffs).splitlines()[1:]))
    assert len(recs) == 4 and [r["key"] for r in recs] == ["MassRes", "MassRes", "FtJcTwo", "FtJcTwo"]
    m = recs[0]
    assert m["sign"] == "-1" and float(m["rel_pct"]) == pytest.approx(100 * 6.0 / 21.7, rel=1e-4)
    assert float(m["rel_sd_pct"]) == pytest.approx(100 * 0.2 / 21.7, rel=1e-4) and m["resolved"] == "True"
    f = recs[2]
    assert f["mode"] == "fine-tuned" and float(f["rel_pct"]) == pytest.approx(-100 * 1.1 / 44.0, rel=1e-4)
    assert f["resolved"] == "False" and recs[3]["resolved"] == "True"

"""experiments/FIGS/v2_readouts.py: the read-outs side by side (figure 2, table C3, sections 4.1-4.3)."""
import copy
import json
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/FIGS"))
import mlst_results as R  # noqa: E402
import v2_readouts as VR  # noqa: E402

DATA = ROOT / "experiments/FIGS/data/v2"
RUNS = {a: [f"mtx-{b}-s{k}" for k in (1, 2, 3)] for a, b in (("L188", "l188"), ("L162", "l162"), ("R42_Q1", "r42q1"),
                                                             ("R16_Q1", "r16q1"))}
RUNS |= {a: [f"mtx-rand2p{k}-s{s}"] for (k, s), a in zip(((1, 1), (2, 2), (3, 1), (4, 2), (5, 2)), R.RAND)}
RUNS |= {a: [f"mtx-{b}-s{k}" for k in (1, 2)] for a, b in (("FLAV_F0", "flavf0"), ("FLAV_F1", "flavf1"), ("FLAV_F1R", "flavf1r"))}


@pytest.fixture(scope="module")
def built():
    return VR.macros(R, DATA, RUNS, {})


def val(out, key):
    return tuple(float(x) for x in out[key].split(r"\,$\pm$\,"))


def test_gap_pairs_by_seed_and_not_the_random_groupings():
    v = {"A": [3.0, 5.0, 7.0], "B": [1.0, 3.0, 5.0], "RAND": [1.0, 2.0, 3.0, 4.0, 5.0]}
    assert VR.gap(v, "A", "B") == (2.0, 0.0)                        # one shift in every seed: no spread
    m, sd = VR.gap(v, "RAND", "A")
    assert m == -2.0 and sd == pytest.approx(np.hypot(np.std(v["RAND"], ddof=1), 2.0))


def test_the_values_the_text_quotes(built):
    """Recomputed by hand from the per-run files (audit 21 Dec), not read back from the build."""
    out, _, _ = built
    for key, want in (("VReadGapLinFullCoarseRaw", 10.06), ("VReadGapAttnFullCoarseRaw", 2.88), ("VReadGapFtFullCoarseRaw", 2.27),
                      ("VReadGapLinLepFullCoarseRaw", 6.69), ("VReadGapLinRandMidRaw", 6.06), ("VReadGapLinLepRandMidRaw", 0.69),
                      ("VReadEffLinBbFullCoarseRaw", 9.43), ("VReadEffAttnBbFullCoarseRaw", 3.62), ("VReadEffFtBbFullCoarseRaw", 2.11)):
        assert val(out, key)[0] == pytest.approx(want, abs=0.006), key
    assert out["VReadClosedAccPct"] == "71" and out["VReadClosedBbPct"] == "62"
    if not VR.XD.new(DATA):         # the first resonance study's
        assert out["VXbsNearFull"] == "57.4" or out["VXbsNearFull"] == "57.5"
    assert out["VAttnHeads"] == "8" and out["VAttnParams"] == "90{,}684"


def test_rate_shift_is_the_change_of_the_gap_at_each_models_own_best_rate():
    # 3,000 jets: 188 classes best at the common 3e-3, 17 classes .26781 at 1e-2 against .26358; 10^6: +.115 points
    assert VR.rate_shift(DATA) == {"VFtRateShiftMax": "0.4", "VFtRateShiftFull": "0.1"}


def test_an_accuracy_that_is_not_the_read_outs_own_stops_the_build():
    mem = VR.members(R, RUNS)
    acc = VR.accuracies(DATA, mem)
    VR.check(acc, {"Lin": acc["Lin"][""]})
    with pytest.raises(SystemExit, match="from the scores"):
        VR.check(acc, {"Lin": {"L188": [x + 0.1 for x in acc["Lin"][""]["L188"]]}})


@pytest.mark.parametrize("key,value", [
    (("d", ("Attn", "", "FullCoarse")), (0.5, 0.3)),           # the attentive probe's loss no longer resolved
    (("d", ("Lin", "", "MidCoarse")), (9.0, 0.1)),             # another largest step of the linear probe
    (("d", ("Attn", "", "RandMid")), (-0.1, 0.1)),             # random groupings below 43 classes
    (("e", ("Ft", "Bb", "RandMid")), (0.1, 0.1))])             # ... and above them in bottom-charm
def test_a_clause_of_the_text_that_fails_stops_the_build(key, value):
    mem = VR.members(R, RUNS)
    acc, eff = VR.accuracies(DATA, mem), VR.efficiencies(DATA, mem)
    diffs = {(w, s, d): VR.gap(acc[w][s], a, b) for w in acc for _, s in VR.SCORES for a, b, d in VR.STEPS}
    effs = {(w, dict(VR.EFF_PAIRS)[p], d): VR.gap(v, a, b) for (w, p), v in eff.items() for a, b, d in VR.STEPS}
    VR.guard(diffs, effs)
    diffs, effs = copy.deepcopy(diffs), copy.deepcopy(effs)
    {"d": diffs, "e": effs}[key[0]][key[1]] = value
    with pytest.raises(SystemExit, match="do not hold"):
        VR.guard(diffs, effs)


def test_table_c3_has_every_column_in_every_row(built):
    rows = [ln for ln in built[2].splitlines() if ln.count("&") >= 3 and "multicolumn{2}" not in ln]
    assert all(ln.count("&") == 5 for ln in rows) and len(rows) == 1 + 5 + 1 + 2 + 5 + 2 + 5 + 2      # the last two: JetClass
    assert re.search(r"untrained network & 10\.17", built[2])


def test_the_mean_token_fits_are_shown_only_complete_and_of_their_run(tmp_path):
    mem = VR.members(R, RUNS)
    d = tmp_path / "meantoken/jc1"
    d.mkdir(parents=True)
    acc = {m: 0.70 + 0.001 * i for i, m in enumerate(m for ms in mem.values() for m in ms)}
    for m, x in acc.items():
        (d / f"{m}.json").write_text(json.dumps({"model": m, "readout": "pooled particle tokens",
                                                 "cells": {"best70": {"jc1": {"1000000": {"accuracy": x}}}}}))
    own = {w: {a: [77.0 + i for i in range(len(ms))] for a, ms in mem.items()} for w in ("Lin", "Ft")}
    jc = VR.jetclass(tmp_path, mem, own)
    assert jc["Pool"]["L188"] == pytest.approx([70.0, 70.1, 70.2])
    tex = VR.table(DATA, mem, VR.accuracies(DATA, mem), {(w, s, k): (1.0, 0.1) for w in ("Lin", "Pool", "Attn", "Ft") for _, s in VR.SCORES
                                                         for *_, k in VR.STEPS}, R, jc=jc)
    rows = tex.split(r"\textit{Ten classes of JetClass}")[1].splitlines()
    assert len([ln for ln in rows if ln.count("&") == 5]) == 5 + 2 and "70.10" in tex
    other = d / "mtx-l188-s1.json"
    other.write_text(other.read_text().replace("mtx-l188-s1", "mtx-l188-s2"))
    with pytest.raises(SystemExit, match="mean particle token of the run"):
        VR.jetclass(tmp_path, mem, own)
    other.unlink()
    assert VR.jetclass(tmp_path, mem, own) == {}


def test_jets_shared_between_samples(tmp_path):
    """The two shares of appendix A and B, and a downstream jet in a pretraining file or a lost control stops the build."""
    assert VR.split_overlaps(DATA) == {"VSplitTwinPct": "0.3", "VSplitTwinPairPct": "1.5", "VSplitTopPct": "1.2"}
    good = json.loads((DATA / "checks/split_jets.json").read_text())
    (tmp_path / "checks").mkdir()
    for name, key, n in (("qg/test", "D", 1), ("jc2_bal/val_fixed", "B", 1), ("jc2_bal/test", "G", 1),
                         ("CONTROL jc2(v1)/train_N1000_s1", "B", 999)):
        bad = copy.deepcopy(good)
        bad["sets"][name]["in_pretraining"][key] = n
        (tmp_path / "checks/split_jets.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            VR.split_overlaps(tmp_path)


def test_the_test_sample_spread_of_the_efficiencies(built, tmp_path):
    """Appendix B.5: figure 2's means, the printed spreads by hand, and a difference within the spread stops the build."""
    out = built[0]
    eff = VR.efficiencies(DATA, VR.members(R, RUNS))
    effs = {(w, dict(VR.EFF_PAIRS)[p], d): VR.gap(v, a, b) for (w, p), v in eff.items() for a, b, d in VR.STEPS}
    doc = json.loads((DATA / "checks/eff_test_spread.json").read_text())
    for w in VR.EFF_DIRS:
        d = doc[w]["bb_vs_cc"]["differences"]["L188-R16_Q1"]
        assert val(out, f"VReadEff{w}BbFullCoarseRaw")[0] == pytest.approx(d["mean"], abs=0.006)
        assert out[f"VEffTestDiff{w}"] == f"{d['sd_test']:.1f}"
    assert int(out["VEffTestNSide"].replace("{,}", "")) == doc["Lin"]["bb_vs_cc"]["n_signal"]
    (tmp_path / "checks").mkdir()
    for key, x in (("sd_test", 5.0), ("mean", 0.0)):
        bad = copy.deepcopy(doc)
        bad["Attn"]["bb_vs_cc"]["differences"]["L188-R16_Q1"][key] = x
        (tmp_path / "checks/eff_test_spread.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="figure 2|test sample's spread"):
            VR.test_spread(tmp_path, effs)


def test_frozen_feature_gpu_hours():
    """The hours of the job records (340, 28 for the mean token, 6.5 for the third flavor runs) and the attentive probes'
    own clocks (76.1 h, the self-supervised runs' included)."""
    s = sum(json.loads(p.read_text())["timing"]["total_s"] for p in (DATA / "attn").glob("*.json"))
    assert s / 3600 == pytest.approx(76.1, abs=0.1)
    if not VR.XD.new(DATA):
        assert VR.frozen_gpu_hours(DATA) == "450"


def test_the_hours_of_the_present_resonance_study_are_asked_for(monkeypatch):
    """With the present study in the paper its extraction replaces the first study's 13.4 hours (437 h without it), and an
    unmetered study prints a mark instead of a number."""
    monkeypatch.setattr(VR.XD, "new", lambda data: True)
    monkeypatch.setattr(VR, "XBX_GPU_HOURS", None)
    assert VR.frozen_gpu_hours(DATA).startswith(r"\pending{")
    monkeypatch.setattr(VR, "XBX_GPU_HOURS", 50.0)
    assert VR.frozen_gpu_hours(DATA) == "490"


def test_the_comparison_at_1000_jets(built):
    """Section 4.2: the values from the per-run files by hand, and a reversed clause stops the build."""
    out = built[0]
    runs = {a: [json.loads((DATA / f"small_pairs/{m}.json").read_text()) for m in ms]
            for a, ms in VR.members(R, RUNS).items()}
    for a, w in (("L188", "Full"), ("RAND", "Rand")):
        acc = [100 * d["output188"]["1000"]["accuracy"] for d in runs[a]]
        rej = [sum(d["binary"]["bb_vs_cc"]["1000"]["rejection90"]) / 5 for d in runs[a]]
        assert val(out, f"VSmallAcc{w}Raw") == pytest.approx((np.mean(acc), np.std(acc, ddof=1)), abs=1e-4)
        assert val(out, f"VSmallRej{w}Raw") == pytest.approx((np.mean(rej), np.std(rej, ddof=1)), abs=1e-4)
        # the 188-class probe refitted for its scores is the paper's probe
        assert all(abs(d["output188"]["1000"]["accuracy"] - d["output188"]["1000"]["stored_accuracy"]) < 2e-5 for d in runs[a])
    assert len(runs["RAND"]) == 5 and out["VSmallN"] == "1{,}000" and out["VSmallDrawsWord"] == "five"
    for q, a, x in (("accuracy", "RAND", 31.0), ("rejection", "RAND", 700.0)):
        v = VR.small_values(DATA, VR.members(R, RUNS))
        v[q][a] = [x + 0.1 * i for i in range(5)]
        with pytest.raises(SystemExit, match="at 1000 jets"):
            VR.small_sample(v)


def test_a_1000_jet_file_of_another_run_stops_the_build(tmp_path):
    mem = VR.members(R, RUNS)
    (tmp_path / "small_pairs").mkdir()
    for ms in mem.values():
        for m in ms:
            (tmp_path / f"small_pairs/{m}.json").write_text((DATA / f"small_pairs/{m}.json").read_text())
    assert VR.small_values(tmp_path, mem) == VR.small_values(DATA, mem)
    (tmp_path / "small_pairs/mtx-l188-s1.json").write_text((DATA / "small_pairs/mtx-l188-s2.json").read_text())
    with pytest.raises(SystemExit, match="another run"):
        VR.small_values(tmp_path, mem)


def test_the_lepton_pairs_of_the_discussion():
    """Counted by hand from the label maps (audit 22 Dec): 39 pairs, of which the five random groupings separate 32, 27, 32, 26, 30."""
    assert VR.lepton_pairs() == {"VLeptonPairs": "39", "VLeptonPairsRand": "29"}


def test_the_untrained_control_and_the_flavor_boundaries_after_fine_tuning(built):
    out = built[0]
    assert (out["VReadEffAttnBbInit"], out["VReadEffAttnBbCoarse"]) == ("37.8", "93.7")
    assert [out[f"VEffOneFtBb{w}"].split(r"\,")[0] for w in ("FlavZero", "FlavOneR", "FlavOne")] == ["94.9", "95.2", "96.0"]


def test_the_ranking_of_the_flavor_boundaries(tmp_path):
    """Section 4.2: the frozen readouts put the b-quark boundary significantly above the other two and nothing else is
    significant; a wider spread or a new significant difference stops the build, two runs a grouping are not ranked."""
    lines = VR.big_flavor(DATA)
    assert len(lines) == 9 and lines[0].startswith("FLAVOR Lin flavf1 - flavf1r: ")
    doc = json.loads((DATA / "large_pairs/rejection.json").read_text())
    (tmp_path / "large_pairs").mkdir()
    for readout, name, key, x in (("linear", "flavf1", "sd", 100.0), ("fine-tuned", "flavf1", "sd", 1.0), (None,) * 4):
        bad = copy.deepcopy(doc)
        if readout:
            bad["bb_vs_cc"][readout]["0.9"]["sets"][name][key] = x
        else:
            bad["bb_vs_cc"]["linear"]["0.9"]["sets"]["flavf0"]["runs"] = 2
        (tmp_path / "large_pairs/rejection.json").write_text(json.dumps(bad))
        if readout:
            with pytest.raises(SystemExit, match="section 4.2"):
                VR.big_flavor(tmp_path)
        else:
            assert VR.big_flavor(tmp_path) == []


def test_the_range_of_the_charm_acceptance(tmp_path):
    """Sections 3.4 and 4.1: the ratio from 80% to 99% bottom efficiency holds the one at 90%; a point where the
    difference is not significant stops the build."""
    got = {k: float(v) for k, v in VR.big_range(DATA).items()}
    at90 = float(VR.big_pairs(DATA)["VBigRatioFtBbFullCoarse"].split(r"\,")[0])
    assert 1 < got["VBigRangeLo"] < at90 < got["VBigRangeHi"]
    assert got["VBigPassFull"] == 150 and got["VBigPassFullEighty"] == 30
    (tmp_path / "curves_v2/large_ft").mkdir(parents=True)
    for stem in ("mtx-l188", "mtx-r16q1"):
        for k in (1, 2, 3):
            doc = json.loads((DATA / f"curves_v2/large_ft/{stem}-s{k}.json").read_text())
            if stem == "mtx-r16q1" and k == 1:
                doc["curves"]["bb_vs_cc"]["rejection"][doc["eps_grid"].index(0.95)] = 1e4
            (tmp_path / f"curves_v2/large_ft/{stem}-s{k}.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="section 4.1"):
        VR.big_range(tmp_path)


def test_the_charm_ratio_at_other_sizes_and_efficiencies(tmp_path):
    """One row per sample size at 90% efficiency and per efficiency on the largest sample; the largest sample's 90% row is
    table C2's ratio (the build stops otherwise)."""
    rows = [ln.removesuffix(r" \\").split(" & ") for ln in VR.ratio_table(DATA).splitlines() if r"\,$\pm$\," in ln]
    assert [(r[0], r[1]) for r in rows] == [("10{,}000", "90"), ("100{,}000", "90"), (r"\VProbeNTrain{}", "80"),
                                            *(("", e) for e in ("85", "90", "95", "99"))]
    assert rows[2][4].startswith("4.5") and [r[4] for r in rows if r[1] != "80"] == [r"5.1\,$\pm$\,0.7", r"4.7\,$\pm$\,0.5", r"3.6\,$\pm$\,0.6", r"3.6\,$\pm$\,0.3",
                                    r"3.4\,$\pm$\,0.2", r"2.2\,$\pm$\,0.1"]


def _big_rows(tex: str) -> dict:
    body = tex[tex.index(r"\midrule"):]
    return {ln.split(" & ")[0]: ln.removesuffix(r" \\").split(" & ")[1:] for ln in body.splitlines() if ln.endswith(r" \\") and " & " in ln}


SCRATCH_ROW, RATIO_ROW = "trained from scratch", r"\Kfull{} / \Kcoarse{} classes"


def test_the_table_of_the_rejections_on_the_large_samples(built, tmp_path):
    out, tex = built[0], VR.big_table(DATA)
    rows = _big_rows(tex)
    names = [r"\Kfull{} classes", r"\Kres{} classes", r"\Kmid{} classes", r"\Kcoarse{} classes", r"\Kcoarse{} classes (random)"]
    assert [n for n in rows if n in (*names, SCRATCH_ROW, RATIO_ROW)] == [*names, SCRATCH_ROW, RATIO_ROW]
    for a, name in zip(VR.BIG_SETS, names):
        for x, key in zip(rows[name], (f"VBig{w}{p}{a}" for p in ("Bb", "Qb") for w in VR.BIG)):
            shown = [float(v) for v in x.replace("{,}", "").split(r"\,$\pm$\,")]
            assert shown == [round(v) for v in val(out, key)], key
    assert [c == "--" for c in rows[SCRATCH_ROW]] == [True, True, False] * 2
    assert all(c.startswith(r"\VBigRatio") and c[1:] in out for c in rows[RATIO_ROW])
    cap = tex[tex.index(r"\caption{"):tex.index(r"\label{")]
    assert ":" not in cap.replace("app:", "") and ";" not in cap and r"\label{tab:bigrejection}" in tex and "elf-superv" not in tex
    # the untrained network and the flavor-boundary groupings: rows and macros as soon as they are scored
    (tmp_path / "large_pairs").mkdir()
    doc = json.loads((DATA / "large_pairs/rejection.json").read_text())
    (tmp_path / "large_pairs/jets.json").write_text((DATA / "large_pairs/jets.json").read_text())
    for pair in ("bb_vs_cc", "qcd_b_vs_light"):
        for r in ("linear", "attentive", "fine-tuned"):
            sets = doc[pair][r]["0.9"]["sets"]
            sets.update({k: {**sets["17"], "mean": 1234.4, "sd": 5.6} for k in ("flavf0", "flavf1r", "flavf1", "untrained")
                         if k != "untrained" or r != "fine-tuned"})
    (tmp_path / "large_pairs/rejection.json").write_text(json.dumps(doc))
    more, new = _big_rows(VR.big_table(tmp_path)), "1{,}234\\,$\\pm$\\,6"
    assert list(more) == [*names, *(rf"\quad {w}" for w in ("in one label", "split at random", "split by $b$ quarks")), "untrained network",
                          SCRATCH_ROW, RATIO_ROW]
    assert more["untrained network"] == [new, new, "--"] * 2 and more[r"\quad in one label"] == [new] * 6
    assert {"VBigAttnBbInit", "VBigFtQbFlavOne", "VBigLinBbFlavOneR", "VBigFtBbFlavZero"} <= set(VR.big_pairs(tmp_path))
    assert [out[f"VBigRatio{k}"] for k in ("LinBbFlavOneROne", "LinBbMidRand")] == ["2.6", "2.3"]                # section 4.2


def test_the_claims_on_the_large_samples_stop_the_build_when_they_fail(tmp_path):
    """Sections 4.1 and 4.2: each kind of statement, significant and not significant."""
    VR.big_claims(DATA)
    doc = json.loads((DATA / "large_pairs/rejection.json").read_text())
    (tmp_path / "large_pairs").mkdir()
    for pair, name, sd in (("qcd_b_vs_light", "162", 500.0), ("bb_vs_cc", "random", 1.0)):
        bad = copy.deepcopy(doc)
        bad[pair]["fine-tuned"]["0.9"]["sets"][name]["sd"] = sd
        (tmp_path / "large_pairs/rejection.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="do not hold"):
            VR.big_claims(tmp_path)

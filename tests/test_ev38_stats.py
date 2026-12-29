"""experiments/FIGS/ev38_stats.py (ledger 38: E4, E6, E7, E9, D)."""
import math
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import ev38_stats as E  # noqa: E402


def test_run_gap_keeps_all_random_groupings_that_share_a_seed():
    full = [0.42, 0.43, 0.44]
    random = [0.40, 0.38, 0.39, 0.42, 0.41]
    values = {f"mtx-l188-s{i}": v for i, v in enumerate(full, 1)}
    values.update({f"mtx-rand2p{i}-s{seed}": v
                   for i, (seed, v) in enumerate(zip([1, 2, 1, 2, 2], random), 1)})
    delta, sd = E.run_gap(values, "RAND")
    assert math.isclose(delta, statistics.fmean(full) - statistics.fmean(random))
    assert math.isclose(sd, math.hypot(statistics.stdev(full), statistics.stdev(random)))
    assert E.run_gap(dict(reversed(list(values.items()))), "RAND") == (delta, sd)


def test_e4_has_the_mlp_and_linear_probe_of_every_label_set():
    a = E.e4()
    for k in ("L188", "L162", "R42_Q1", "R16_Q1", "RAND", "FLAV_F0", "FLAV_F1", "FLAV_F1R"):
        assert k in a["mlp"] and k in a["linear"]
    assert a["mlp"]["RAND"][2] == 5 and a["mlp"]["L188"][2] == 3
    assert 0 < a["gaps"]["188-17"]["mlp_delta"] and 0 < a["gaps"]["188-random"]["linear_delta"]


def test_e6_counts_the_rejection_and_reads_the_bootstrap():
    e = E.e6()
    assert e["rej90_bb_cc"]["n_pass_188"] == [131, 144, 135]
    assert 0 < e["lp_jc2"]["boot_sd_median"] < e["lp_jc2"]["run_sd_max"]


def test_e7_rows_and_the_e9_groupings():
    rows, missing = E.e7_rows()
    assert {r[2] for r in rows} == set(E.SIZES) and any(r[3] == "SCRATCH" for r in rows)
    third = re.compile(r"linear probe JetClass \d+ mtx-flavf\w+-s3$")      # these runs have the probe on JetClass-II only
    assert all("fine-tuned JetClass-II" in m or third.match(m) for m in missing)
    assert len(E.e9()["xbb"]["per_grouping"]) == 5


def test_d_cost_counts_the_30_runs():
    d = E.d_cost()
    assert d["n_runs"] == 30 and 90 < d["mean"] < 180


def test_e1_readout_reproduces_the_linear_breakdown():
    r = E.e1_readout("Lin")
    n, mean, sd = r["Mid"]["Lepton"]
    assert n == 34 and abs(mean + 16.47) < 0.01 and 0 < sd
    assert r["Rand"]["Lepton"][1] > -2 and set(r) == {"Mid", "Coarse", "Rand"}


def test_e1_readout_of_the_mlp_keeps_the_lepton_only_loss():
    r = E.e1_readout("Mlp")
    n, mean, sd = r["Mid"]["Lepton"]
    assert n == 34 and abs(mean + 14.05) < 0.01 and min(v[1] for v in r["Mid"].values()) == mean


def test_m3_leaves_out_the_lepton_merged_classes():
    lin, mlp = E.m3("Lin"), E.m3("Mlp")
    assert lin["MidEx"]["n_classes"] == 110 and lin["CoarseEx"]["n_classes"] == 110
    assert lin["MidAll"]["n_jets"] == 903922 and abs(mlp["MidEx"]["Cnt"][0] + 2.11) < 0.01
    assert lin["MidEx"]["Eq"][0] > lin["MidAll"]["Eq"][0] and mlp["CoarseEx"]["Cnt"][0] > mlp["CoarseAll"]["Cnt"][0]


def test_m8_restricts_e3_to_confused_pairs():
    r = E.m8()
    assert r["n_pairs"] == 3630 and r["ConfAll"]["n"] == 382 and r["ConfHeavy"]["n"] == 213
    assert 0.97 < r["ConfAll"]["ratio_q"][1] < 1.03 and r["TopAll"]["n"] >= 3630 // 4


def test_build_writes_the_csv_and_macros():
    files, mac = E.build()
    assert "e7_size_runs.csv" in files and r"\newcommand{\EvMlpGapFullCoarsePts}" in mac
    assert r"\newcommand{\VEOneMlpMidLeptonN}{34}" in mac and r"\VEOneMlpRandLeptonN}{8.6}" in mac
    assert r"\newcommand{\EvLepExMlpMidExN}{110}" in mac and r"\EvLepExLinCoarseExCnt}" in mac
    assert r"\newcommand{\EvEThreeConfAllN}{382}" in mac and r"\EvEThreeConfHeavyMedian}{1.01}" in mac

"""experiments/FIGS/v2_readouts.py: the read-outs side by side (figure 2, table C3, sections 4.1-4.3)."""
import copy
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
    assert out["VXbsNearFull"] == "57.4" or out["VXbsNearFull"] == "57.5"
    assert out["VAttnHeads"] == "8" and out["VAttnParams"] == "90{,}684"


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
    assert all(ln.count("&") == 5 for ln in rows) and len(rows) == 1 + 5 + 1 + 2 + 5 + 2
    assert re.search(r"untrained & 10\.17", built[2])

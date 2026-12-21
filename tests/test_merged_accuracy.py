"""experiments/EVAL/merged_accuracy.py: which classes the e <-> mu and quark-flavor merges join, and the sum of scores."""
import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("merged_accuracy", ROOT / "experiments/EVAL/merged_accuracy.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_the_lepton_merge_joins_exactly_the_pairs_that_differ_by_e_and_mu():
    n, g = M.names(), M.index(M.lepton_name)
    size = np.bincount(g)
    assert size.max() == 2 and (size == 2).sum() == 39 and g.max() + 1 == 188 - 39
    got = {frozenset(n[i] for i in np.flatnonzero(g == k)) for k in np.flatnonzero(size == 2)}
    for a, b in (("X_ee", "X_mm"), ("X_tauhtaue", "X_tauhtaum"), ("X_YY_bbe", "X_YY_bbm"), ("X_YY_gee", "X_YY_gmm"),
                 ("X_YY_bcev", "X_YY_bcmv"), ("X_YY_qqtauev", "X_YY_qqtaumv"), ("X_YY_gtauhtaue", "X_YY_gtauhtaum")):
        assert frozenset((a, b)) in got
    # every pair becomes one name once e and m of its lepton part are exchanged
    assert not any(x.startswith("QCD") for p in got for x in p)


def test_the_flavor_merge_keeps_topology_gluons_and_leptons():
    n, g = M.names(), M.index(M.flavor_name)
    at = {x: g[i] for i, x in enumerate(n)}
    assert at["X_bb"] == at["X_cc"] == at["X_bc"] == at["X_qq"] and at["X_gg"] != at["X_bb"]
    assert at["X_YY_bbqq"] == at["X_YY_cccc"] == at["X_YY_bcsq"] and at["X_YY_bbgg"] != at["X_YY_bbqq"]
    assert at["X_YY_bbe"] == at["X_YY_cce"] != at["X_YY_bbm"] and at["X_YY_bcs"] == at["X_YY_bbb"] != at["X_YY_bbg"]
    assert at["QCD_b"] == at["QCD_light"] and at["X_YY_bbee"] == at["X_YY_ssee"]


def test_the_merged_accuracy_sums_the_probabilities():
    z = np.full((2, 188), -50.0)
    z[0, 0], z[0, 1], z[0, 2] = np.log(.4), np.log(.3), np.log(.3)      # argmax class 0; classes 1 + 2 hold 0.6
    z[1, 5] = 0.0
    y = np.array([1, 5])
    g = np.arange(188)
    assert M.merged(z, y, g) == .5
    g2 = g.copy(); g2[2] = 1
    assert M.merged(z, y, g2) == 1.0

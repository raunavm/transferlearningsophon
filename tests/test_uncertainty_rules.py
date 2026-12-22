"""Hand-computed numbers for every place that forms a spread or a significance: sample SDs (n - 1), same-seed differences for the
nested label sets, both sides' run SDs and the test-sample term, 3 sigma, and one resample of the jets shared by every estimator."""
import importlib.util
import json
import math
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))


def _load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_the_bootstrap_verdict():
    B = _load("paired_bootstrap_u", "experiments/STATS/paired_bootstrap.py")
    assert B._sd(np.array([1.0, 2.0, 4.0])) == pytest.approx(math.sqrt(7 / 3))
    rep = np.array([-1.0, 0.0, 1.0])                         # SD 1; with run SDs 2 and 2 sigma is 3
    for delta, passes in ((6.5, False), (8.9, False), (9.1, True), (-9.1, True)):
        v = B._verdict("accuracy", delta, 2.0, 2.0, rep)
        assert v["sigma"] == pytest.approx(3.0) and v["pass"] is passes


def test_run_level_gaps_pair_the_nested_sets_by_seed():
    import ev38_stats as E
    v = {"mtx-l188-s1": 10.0, "mtx-l188-s2": 20.0, "mtx-l188-s3": 40.0, "mtx-l162-s3": 37.0, "mtx-l162-s1": 9.0, "mtx-l162-s2": 18.0}
    d, sd = E.run_gap(v, "L162")                             # differences 1, 2, 3 by seed
    assert (d, sd) == (pytest.approx(2.0), pytest.approx(1.0))


def test_the_size_plots_pairs_and_sides():
    import v2_sizes as SZ
    a = {"mtx-r16q1-s2": {"accuracy": .52, "n_jets": 100}, "mtx-r16q1-s1": {"accuracy": .50, "n_jets": 100}}
    b = {"mtx-l188-s1": {"accuracy": .60, "n_jets": 100}, "mtx-l188-s2": {"accuracy": .63, "n_jets": 100}}
    assert SZ.paired(a, b) == pytest.approx([-10.0, -11.0])
    mean, var = SZ.side(a)
    assert mean == pytest.approx(51.0) and var == pytest.approx(2.0 + 1e4 * .51 * .49 / 100)     # (1 + 1) / (2 - 1), binomial


def test_the_table_differences(monkeypatch):
    V = _load("v2_rev38_u", "experiments/FIGS/v2_rev38.py")
    runs = {"L188": [f"mtx-l188-s{k}" for k in (1, 2, 3)]}
    runs |= {a: [f"mtx-{a}-s{k}" for k in (1, 2, 3)] for d in V.DIFFS for a in d[:2] if a != "L188"}
    monkeypatch.setattr(V, "_pm", lambda mean, sd: (mean, sd))
    R = types.SimpleNamespace(_sizes=lambda per, key: [], summary_ft=None)
    out, _, _ = V.e5(R, {"summary": [None] * 4}, runs, lambda c, a: [1, 2, 4] if a == "L188" else [0, 0, 1], lambda c, a: [0, 0, 0])
    assert out["VPdLpTopRejResFull"] == (pytest.approx(-2.0), pytest.approx(1.0))      # differences -1, -2, -3


def test_the_resonance_difference_has_both_test_terms(tmp_path, monkeypatch):
    import rev35_stats as RV
    monkeypatch.setattr(RV, "DATA", tmp_path)
    (tmp_path / "xbx/xbb").mkdir(parents=True)
    eb = [.005, .01, .015]
    for arm, e, n in (("a", (.4, .5, .6), 400), ("b", (.2, .3, .4), 100)):
        for k, x in enumerate(e, 1):
            rec = {"eps_s_at_star": x, "n_s": n, "n_b": 1000, "curve": {"eps_b": eb, "eps_s": [x - .1, x, x + .1]}}
            (tmp_path / f"xbx/xbb/{arm}-s{k}.json").write_text(json.dumps({"signals": {"xbb": {"head": [rec]}}}))
    r = RV._xbx_row("xbb", "a", "b")
    term = lambda e, n: np.mean([100 * math.sqrt(x * (1 - x) / n + 20 ** 2 * .01 * .99 / 1000) for x in e])  # noqa: E731
    ta, tb = term((.4, .5, .6), 400), term((.2, .3, .4), 100)
    assert r["delta"] == pytest.approx(20) and (r["sd_first"], r["sd_second"]) == (pytest.approx(10), pytest.approx(10))
    assert r["sigma"] == pytest.approx(math.sqrt(200 + ta ** 2 + tb ** 2)) and r["boot_sd"] == pytest.approx(math.hypot(ta, tb))


def test_the_mass_comparison_is_paired_on_the_jets(tmp_path, monkeypatch):
    M = _load("mass_sd_boot_u", "experiments/EVAL/mass_sd_boot.py")
    monkeypatch.setattr(M.AR, "BOOT_RESAMPLES", 20)
    monkeypatch.setattr(M, "BINNINGS", {})
    r = np.random.default_rng(0)
    gen, n = r.uniform(80, 200, 600), 600
    sd = gen * r.normal(1, .1, n)
    base = dict(rows=np.arange(n), label188=r.integers(0, 188, n), jet_pt=np.full(n, 500.0), genjet_sdmass=gen, m_groomed=sd)
    for runs in M.GROUPS.values():
        for k, m in enumerate(runs):
            np.savez(tmp_path / f"{m}_perjet.npz", **base, m_ridge=sd, m_mlp=gen * (1 + (sd / gen - 1) * (1 + .1 * k)))
    assert M.main(["--root", str(tmp_path), "--out", str(tmp_path / "o.json")]) == 0
    g = json.loads((tmp_path / "o.json").read_text())["groups"]["188 classes"]
    same = g["ridge"]["all|inclusive"]                       # the soft-drop mass itself: no difference on any shared resample
    assert same["delta"] == pytest.approx(0, abs=1e-12) and same["boot_sd"] == pytest.approx(0, abs=1e-12)
    e = g["mlp"]["all|inclusive"]
    assert e["sd_a"] == pytest.approx(np.std(e["runs"], ddof=1)) and e["sd_a"] > 0


def test_the_resonance_samples_are_staged_from_held_out_qcd():
    import pyarrow as pa
    S = _load("stage_xbx_u", "experiments/XBS/stage_xbx.py")
    t = pa.table({"jet_label": np.arange(188)})
    at = lambda c: np.flatnonzero(np.asarray(S.class_mask(t, c)))  # noqa: E731
    assert at("qcd").tolist() == list(range(161, 188)) and at("xbb_jc2").tolist() == [0] and at("xbq_jc2").tolist() == [6]
    for role in ("ft_heldout", "ft_test"):
        for c, fam in (("qcd", "QCD"), ("xbb_jc2", "Res2P")):
            fs = S.jc2_files(role, c)
            assert fs and all(S.MS.jc2_role(f) == role and pathlib.Path(f).name.startswith(fam) for f in fs)


def test_the_188_class_bootstrap_reads_the_fits_of_the_tables():
    B = _load("build_boot_tests_jobs_u", "scripts/build_boot_tests_jobs.py")
    assert B.jc2_inputs() and all("/fits_v5_probs/" in p and p.endswith("/best70/jc2bal_N1000000.npz") for p in B.jc2_inputs().values())

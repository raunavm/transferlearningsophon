"""The flavor-boundary groupings with three runs (configs/arms/v2_flav_runs.txt, LEDGER 2026-12-21; plan
docs/ops/flav_s3_downstream_1220.txt part 3): experiments/FIGS/flav_third.py takes the third runs only when every product
of all three is pulled. Then Table A3's macros, the CSV, the guard (significance of the means), Table 1, rev35_stats'
accuracies, the VLpJcTwoFlav* values and the read-out table use three runs; otherwise the outputs are those of the base
commit 1d6e27e6 byte for byte (equal there to the fd7fb4d render's tables)."""
import hashlib
import importlib.util
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/FIGS/data/v2"
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import flav_third as FT  # noqa: E402
import mlst_v2_tables as T  # noqa: E402
import rev35_stats as RV  # noqa: E402

THIRD = {"FLAV_F0": "mtx-flavf0-s3", "FLAV_F1": "mtx-flavf1-s3", "FLAV_F1R": "mtx-flavf1r-s3"}
# synthetic Rej90 of the third runs: (b-quark boundary, random flavor boundary, no flavor boundary)
S3_REJ = {"bb_vs_cc": (500.0, 200.0, 40.0), "bbqq_vs_ccqq": (168.0, 70.0, 10.0), "qcd_bb_vs_cc": (35.6, 19.5, 6.0)}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load("mlst_results_fp3", "experiments/FIGS/mlst_results.py")
V = _load("v2_rev38_fp3", "experiments/FIGS/v2_rev38.py")
RT = _load("readout_table_fp3", "experiments/EVAL/readout_table.py")
RUNS = R._pooled(R._paper(ROOT))


def _sha(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


# ------------------------------------------------------------------ the gate
def test_the_third_runs_and_their_file_names_are_the_builders():
    assert FT.listed(ROOT) == ["mtx-flavf0-s3", "mtx-flavf1r-s3", "mtx-flavf1-s3"]
    assert {FT.arm(m): m for m in FT.listed(ROOT)} == THIRD
    assert FT.E38_PAIRS == tuple(p for p, _ in V.PAIRS)
    BT = _load("build_boot_tests_jobs_fp3", "scripts/build_boot_tests_jobs.py")
    for p in FT.E38_PAIRS:
        assert FT.e38_file(DATA, p, "mtx-flavf0-s3").name == pathlib.Path(BT.e38_rej90_out(p, "flavf0-s3")).name
    two = {f"rej90_flav_{p}.json" for p in FT.E38_PAIRS}
    assert not two & {p.name for m in FT.listed(ROOT) for p in FT.products(DATA, m)}


def _products(data: pathlib.Path, models) -> None:
    """Every product of the given third runs: v5 fits with an accuracy, the Rej90 files (S3_REJ or 50), placeholders
    for the curves and the pretraining record (the gate reads only that they exist)."""
    for m in models:
        a = FT.arm(m)
        f = FT.fits_file(data, m)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"cells": {"best70": {"jc2bal": {"1000000": {"accuracy": 0.4 + 0.001 * len(m)}}}}}))
        for p in FT.E38_PAIRS:
            two = json.loads((DATA / f"e38/rej90_flav_{p}.json").read_text())["models"]
            rej = S3_REJ.get(p, (50.0, 50.0, 50.0))[("FLAV_F1", "FLAV_F1R", "FLAV_F0").index(a)]
            rec = {"n_bkg": 200000, "n_bkg_pass": 400, "n_sig": 200000, "rej90": rej,
                   "rows_sha256": next(iter(two.values()))["rows_sha256"]}
            g = FT.e38_file(data, p, m)
            g.parent.mkdir(parents=True, exist_ok=True)
            g.write_text(json.dumps({"models": {m: rec}, "pair": p}))
        for p in FT.products(data, m)[1 + len(FT.E38_PAIRS):]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}")


def _data(tmp_path: pathlib.Path) -> pathlib.Path:
    """What e2 reads, copied from the pulled data."""
    d = tmp_path / "v2"
    for rel in ("stats/ledger33_exports.json", "pairs_rej90", "e38"):
        src, dst = DATA / rel, d / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("rej90_flav_*-s3.json"))   # the tests write their own
        else:
            shutil.copy(src, dst)
    return d


def test_the_gate_takes_all_three_or_none(tmp_path):
    d = _data(tmp_path)
    assert FT.third(ROOT, d) == {} and FT.status(ROOT, d) is None
    _products(d, ["mtx-flavf0-s3"])
    assert FT.third(ROOT, d) == {}
    assert "two runs per grouping" in FT.status(ROOT, d)
    _products(d, ["mtx-flavf1r-s3", "mtx-flavf1-s3"])
    assert FT.third(ROOT, d) == {a: [m] for a, m in THIRD.items()} and FT.status(ROOT, d) is None


# ------------------------------------------------------------------ two runs: the base commit's outputs
# sha256 of e2's macros (json, sorted keys), its report lines and its CSV, Table 1, rev35_stats' accuracies and A1, on the
# pulled data at 1d6e27e6 with the code before this change (equal there to the fd7fb4d render: numbers.tex,
# rev38.txt, pairs_rej90_runs_status.csv, table1.tex). A re-pull of pairs_rej90, e38 or fits_v5 changes them.
PINS = {"e2_macros": "5776688ff795e596c4f4b6ad1ba989d6622822467218ecbefb85e936d65995d9",
        "e2_lines": "01ba1331b0fb1c8f1b57eaea94b6fdecf9dfd2b55773d8ee83c1ade843c1b6bd",
        "e2_csv": "c78428bec95870b2a3ca26dacdf7e731dfff4c58105fc5a8238ef3eb2e0c68ff",
        "table1": "e42a1dd5109cee4ad2cfaa6c8b39f3ea62c71b626507fa82c46c096e3ea65515",
        "rev35_accuracy": "488ae14b6ae21aae358183cd5dacc273b882171dae74e8a4c0a226e9ac3d698f",
        "rev35_a1": "cf56a75d26b0063113ca132dcb5474002e96a8885bf78ca3099395ac1bd486fd"}


def test_two_runs_give_the_base_commits_outputs():
    if FT.third(ROOT, DATA):
        pytest.skip("the third runs are pulled: the two-run identity no longer applies")
    out, lines, csv_text = V.e2(R, ROOT, DATA, RUNS)
    del out["VRejDropQcdBFullResPct"]                      # added 2026-12-21, after the base commit
    lines = [ln for ln in lines if not ln.startswith("RWD drop")]
    got = {"e2_macros": _sha(json.dumps(out, sort_keys=True)), "e2_lines": _sha("\n".join(lines)), "e2_csv": _sha(csv_text),
           "table1": _sha(T.table1(T.class_maps(ROOT), RUNS)),
           "rev35_accuracy": _sha(json.dumps({a: RV.accuracy(a) for a in RV.RUNS})),
           "rev35_a1": _sha(json.dumps(RV.a1(), sort_keys=True))}
    assert got == PINS


def test_part_of_the_third_runs_keeps_two_runs(tmp_path):
    d = _data(tmp_path)
    before = V.e2(R, ROOT, d, RUNS)
    _products(d, ["mtx-flavf0-s3", "mtx-flavf1-s3"])
    assert V.e2(R, ROOT, d, RUNS) == before


# ------------------------------------------------------------------ three runs
def test_three_runs_give_mean_and_sample_sd_of_three(tmp_path):
    d = _data(tmp_path)
    _products(d, THIRD.values())
    out, lines, csv_text = V.e2(R, ROOT, d, RUNS)
    want = {}
    for pair, pw in V.PAIRS:
        two = json.loads((DATA / f"e38/rej90_flav_{pair}.json").read_text())["models"]
        want[pw] = {}
        for arm, _, w in V.FLAV:
            s3 = S3_REJ.get(pair, (50.0, 50.0, 50.0))[("FLAV_F1", "FLAV_F1R", "FLAV_F0").index(arm)]
            want[pw][arm] = [two[m]["rej90"] for m in RUNS[arm]] + [s3]
            rows = [ln.split(",")[2] for ln in csv_text.splitlines() if ln.startswith(f"{pair},{arm},")]
            assert rows == RUNS[arm] + [THIRD[arm]]
    exp = {}
    V.column_places(want, exp)          # Table A3's cells: mean and SD (ddof 1) of the three runs at the column's place
    assert exp and all(out[k] == v for k, v in exp.items())
    assert any("FLAV_F1 [463.0, 524.9, 500.0]" in ln for ln in lines)      # the report lists the three runs
    assert any(ln.startswith("RWD Bb: FLAV_F1 - FLAV_F1R") and "3 and 3 runs" in ln for ln in lines)
    assert not any(ln.startswith("RWD both runs") for ln in lines)


def test_a_third_run_file_of_other_jets_or_other_runs_stops(tmp_path):
    d = _data(tmp_path)
    _products(d, THIRD.values())
    f = FT.e38_file(d, "bb_vs_cc", "mtx-flavf1-s3")
    doc = json.loads(f.read_text())
    doc["models"]["mtx-flavf1-s3"]["rows_sha256"] = "0" * 64
    f.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="not the test jets"):
        V.e2(R, ROOT, d, RUNS)
    doc["models"] = {"mtx-flavf1-s3": {**doc["models"]["mtx-flavf1-s3"]}, "mtx-flavf1-s1": {}}
    f.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="alone"):
        V.e2(R, ROOT, d, RUNS)


def _guard(monkeypatch, va, vb):
    monkeypatch.setattr(V, "RWD_FACTORS", ())
    monkeypatch.setattr(V, "BOTH_RUNS_ABOVE", (("Bb", "A", "B"),))
    qcd = {"L162": [2.0, 2.0], "L188": [3.0, 3.0]}
    lines = V.rwd_factors({"Bb": {"A": va, "B": vb}, "QcdB": qcd})[1]
    assert lines[0] == "RWD drop QcdB: 1 - L162 / L188 = 0.3333"
    return lines[1:]


def test_the_guard_with_three_runs_is_the_significance_of_the_means(monkeypatch):
    # every run of A above every run of B, yet the difference is under three times its uncertainty: stops
    with pytest.raises(SystemExit, match="not significantly above"):
        _guard(monkeypatch, [10.0, 11.0, 30.0], [9.0, 8.0, 7.0])
    d, s = V.significance([10.0, 11.0, 30.0], [9.0, 8.0, 7.0])
    assert d == pytest.approx(9.0) and s == pytest.approx(np.hypot(np.std([10, 11, 30], ddof=1), 1.0))
    (ln,) = _guard(monkeypatch, [463.0, 525.0, 500.0], [230.0, 151.0, 200.0])
    assert "3 and 3 runs" in ln and "+" in ln.split("(")[1]


def test_the_guard_with_two_runs_is_unchanged(monkeypatch):
    assert _guard(monkeypatch, [463.0, 525.0], [230.0, 151.0]) == ["RWD both runs Bb: A [463.0, 525.0] > B [230.0, 151.0]"]
    with pytest.raises(SystemExit, match="not every run"):
        _guard(monkeypatch, [10.0, 11.0], [9.5, 12.0])


def test_table1_counts_the_third_runs_on_top():
    runs = {**{a: ["a", "b", "c"] for a in T.NESTED}, **{m: ["a", "b"] for m, _ in T.MASS},
            **{c: ["a"] for c in T.class_maps(ROOT) if c.startswith("RAND2_p")}, **{c: ["a", "b", "c"] for c in T.FLAV}}
    maps = T.class_maps(ROOT)
    rows = [ln for ln in T.table_models(maps, runs, 3).splitlines() if ln.startswith((r"\quad", "Total"))]
    assert [ln.split(" & ")[-1].removesuffix(r" \\") for ln in rows] == [
        "3", "3", "3", "3", r"5\,$\times$\,1", "3", "3", "3", "3", "3", "2", "2", "36"]     # the two models with matching: 3 each
    with pytest.raises(SystemExit):
        T.table_models(maps, runs)


def test_rev35_takes_the_third_runs_only_through_the_gate(tmp_path, monkeypatch):
    d = _data(tmp_path)
    fits = d / "linprobe/fits_v5"
    fits.mkdir(parents=True)
    for m in ("mtx-flavf0-s1", "mtx-flavf0-s2"):
        shutil.copy(DATA / f"linprobe/fits_v5/{m}.json", fits)
    monkeypatch.setattr(RV, "DATA", d)
    two = RV.accuracy("FLAV_F0")
    _products(d, ["mtx-flavf0-s3"])                   # its fit is pulled, the others' not: two runs
    assert RV.accuracy("FLAV_F0") == two and len(two) == 2
    _products(d, ["mtx-flavf1r-s3", "mtx-flavf1-s3"])
    assert RV.accuracy("FLAV_F0") == two + [FT.fits_accuracy(d, "mtx-flavf0-s3")]


def test_flavor_probe_accuracies_take_the_third_run_from_its_fit(tmp_path):
    d = tmp_path / "v2"
    _products(d, THIRD.values())
    runs = {a: [m.replace("-s3", "-s1"), m.replace("-s3", "-s2")] for a, m in THIRD.items()}
    for ms in runs.values():
        for m in ms:
            FT.fits_file(d, m).write_text(json.dumps({"cells": {"best70": {"jc2bal": {"1000000": {"accuracy": len(m) / 100}}}}}))
    lp = lambda a: [FT.fits_accuracy(d, m) for m in runs[a]]       # noqa: E731
    assert T.flav_lp(lp, runs, {}, d) == {a: lp(a) for a in T.FLAV}
    got = T.flav_lp(lp, runs, {a: [m] for a, m in THIRD.items()}, d)
    assert all(got[a] == lp(a) + [FT.fits_accuracy(d, THIRD[a])] for a in T.FLAV)
    with pytest.raises(SystemExit, match="not Table 2's values"):
        T.flav_lp(lambda a: [0.0, 0.0], runs, {a: [m] for a, m in THIRD.items()}, d)


# ------------------------------------------------------------------ the read-out table, per read-out
def _readout_dir(tmp_path, models):
    d = tmp_path / "curves"
    d.mkdir(parents=True, exist_ok=True)
    for m in models:
        (d / f"{m}.json").write_text("{}")
    return d


def test_readout_rows_without_third_runs_are_the_old_rows(tmp_path):
    third = RT.third_runs()
    assert sorted(third.values()) == sorted(THIRD.values())
    for readout, _ in RT.READOUTS:
        rows, take, note = RT.rows_for(readout, _readout_dir(tmp_path, []), third)
        assert rows == RT.SETS + ((("untrained", RT.UNTRAINED[readout]),) if readout in RT.UNTRAINED else ())
        assert (take, note) == (False, None)


def test_readout_rows_take_three_runs_per_readout(tmp_path):
    third = RT.third_runs()
    rows, take, note = RT.rows_for("attentive", _readout_dir(tmp_path, third.values()), third)
    got = dict(rows)
    assert take and note is None
    for name, models in RT.SETS:
        assert got[name] == (models + [third[name]] if name in third else models)
    assert all(len(got[name]) == 3 for name in third)
    rows, take, note = RT.rows_for("fine-tuned", _readout_dir(tmp_path / "ft", []), third)
    assert not take and note is None and dict(rows)["b-quark boundary"] == ["mtx-flavf1-s1", "mtx-flavf1-s2"]


def test_readout_rows_with_part_of_the_third_runs_keep_two_and_say_so(tmp_path):
    third = RT.third_runs()
    rows, take, note = RT.rows_for("class token", _readout_dir(tmp_path, ["mtx-flavf0-s3"]), third)
    assert not take and "two runs" in note and dict(rows)["no flavor boundary"] == ["mtx-flavf0-s1", "mtx-flavf0-s2"]


def test_readout_gap_of_a_third_run_is_against_the_188_run_of_seed_three():
    vals = {"mtx-flavf0-s1": 40.0, "mtx-flavf0-s2": 41.0, "mtx-flavf0-s3": 43.0}
    st = RT.stats(vals, {1: 42.0, 2: 42.0, 3: 42.0})
    assert st["mean"] == pytest.approx(np.mean([40, 41, 43])) and st["sd"] == pytest.approx(np.std([40, 41, 43], ddof=1))
    assert st["gap"] == pytest.approx(np.mean([-2, -1, 1])) and st["gap_sd"] == pytest.approx(np.std([-2, -1, 1], ddof=1))


def test_the_third_runs_cells_are_the_other_runs_recipe():
    """fixed_rate/leg_jc2b/<run>/N1000000/s1, as the six cells of runs 1 and 2, and the launched job writes these."""
    B = _load("build_ft_budget_jobs_fp3", "scripts/build_ft_budget_jobs.py")
    third, paper = B.flav_third_cells(), B.paper_cells("jc2b", 1_000_000)
    assert third == {m: paper[m.replace("-s3", "-s1")].replace("-s1/", "-s3/") for m in THIRD.values()}
    assert not set(third) & set(paper)


def test_the_efficiencies_take_the_third_runs(tmp_path):
    """Table A3's lower block: mean and SD of three runs once every product is there, of two before."""
    import v2_readouts as VR
    from v2_rev38 import PAIRS
    d = tmp_path / "v2"
    eff = {m: 0.90 + 0.01 * int(m[-1]) for a in THIRD for m in [*RUNS[a], THIRD[a]]}
    def curves(models):
        for m in models:
            for rel in VR.EFF_DIRS.values():
                f = d / rel / f"{m}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"curves": {p: {VR.EFF_KEY: eff.get(m, 0.9), "label_sha256": "x"} for p, _ in PAIRS}}))
    curves(["mtx-l188-s1", *(m for a in THIRD for m in RUNS[a])])
    assert VR.flavor(d, RUNS)["VEffOneFtBbFlavZero"] == r"91.5\,$\pm$\,0.7"
    shutil.copytree(DATA / "e38", d / "e38")
    _products(d, THIRD.values())
    curves(THIRD.values())
    assert VR.flavor(d, RUNS)["VEffOneAttnBbFlavOne"] == r"92.0\,$\pm$\,1.0"


def test_the_pretraining_hours_and_gpu_types_count_the_third_runs(tmp_path):
    """The text's pretraining GPU-hours and GPU types take the third runs once the gate is on, and only then."""
    d = _data(tmp_path)
    assert R.flavor_third_runs(ROOT, d) == []
    _products(d, THIRD.values())
    third = R.flavor_third_runs(ROOT, d)
    assert sorted(third) == sorted(THIRD.values())
    ep = lambda dev: {"epochs": [{"device": dev, "train_seconds": 3000, "val_seconds": 600}] * 10}   # noqa: E731
    comp = {"mtx-l188-s1": ep("Tesla V100-SXM2-32GB"), **{m: ep("NVIDIA TITAN RTX") for m in third}}
    got = {}

    class Em:
        def macro(self, name, body, *a, **k):
            got[name] = body
    hours = {"L188": R._pretraining_hours(comp, ["mtx-l188-s1"])}
    for extra, total, types in (((), "10", "V100"), (third, "40", "TITAN RTX and V100")):
        R.compute_macros(Em(), comp, {"L188": ["mtx-l188-s1"]}, hours, None, str, third=extra)
        assert (got["ComputeTotalGpuHours"], got["ComputeGpuTypes"]) == (total, types)

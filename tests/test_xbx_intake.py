"""The read-only look at new X->bb / X->bs files (experiments/XBS/intake_samples.py), on small synthetic files: a missing
column, repeated jets, jets shared with the staged sets and with JetClass-II, values that are not finite."""
import hashlib
import importlib.util
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


IN = _load("intake_t", "experiments/XBS/intake_samples.py")
S = _load("stage_tests", "tests/test_xbx_stage.py")          # its synthetic jets and ROOT writer
KEY = list(IN.KEY)


def _with(t, col, rows, values):
    x = np.array(t.column(col).to_numpy())
    x[rows] = values
    return t.set_column(t.schema.get_field_index(col), col, pa.array(x))


def _copy(t, rows, src, src_rows):
    for c in KEY:
        t = _with(t, c, rows, src.column(c).to_numpy()[src_rows])
    return t


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    jc2, staged, present, new = (tmp_path / d for d in ("jc2", "staged", "present", "new"))
    for d in (jc2, staged / "qcd/eval", staged / "xbb/pool", staged / "xbb/eval", present / "Xbb_ntuple", new / "Xbb", new / "Xbs"):
        d.mkdir(parents=True)
    tab = {}
    for name in ("QCD_0000", "QCD_0285", "QCD_0350", "Res2P_0001", "Res2P_0250"):       # training, held-out, test
        tab[name] = S._jets(rng, 3000, 165 if name[0] == "Q" else 0)
        pq.write_table(tab[name], jc2 / f"{name}.parquet")
    pq.write_table(tab["QCD_0350"].slice(0, 500), staged / "qcd/eval/QCD_0350.parquet")
    old = S._jets(rng, 1000, 0)
    pq.write_table(old, present / "Xbb_ntuple/a.parquet")
    pq.write_table(old.slice(0, 700), staged / "xbb/pool/a.parquet")
    pq.write_table(old.slice(700), staged / "xbb/eval/a.parquet")
    monkeypatch.setattr(IN.ST, "jc2_files", lambda role, cls: [str(jc2 / "QCD_0285.parquet")])
    monkeypatch.setattr(IN.ST, "N_VAL", 10)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*.parquet")}

    def run(xbb, xbs):
        """The report on these two tables, written as the new files."""
        for t, d in ((xbb, "Xbb"), (xbs, "Xbs")):
            for i, part in enumerate(t):
                pq.write_table(part, new / d / f"{i}.parquet")
        out = tmp_path / "report.json"
        out.unlink(missing_ok=True)
        assert IN.main(["--folder", str(new), "--signals", "xbb=Xbb", "xbs=Xbs", "--present", str(present), "--staged", str(staged),
                        "--jc2", str(jc2), "--scale", "1", "5", "--workers", "2", "--out", str(out)]) == 0
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in before.items())       # inputs untouched
        return json.loads(out.read_text())
    return rng, tab, old, run, tmp_path


def test_clean_files_raise_no_flag_but_their_size(world):
    rng, tab, old, run, _ = world
    rep = run([S._jets(rng, 400, 0), S._jets(rng, 600, 0)], [S._jets(rng, 500, 0)])
    r = rep["signals"]["xbb"]
    assert (r["jets"], len(r["files"]), r["repeated_jet"], r["repeated_pt_eta"]) == (1000, 2, 0, 0)
    assert rep["control"] == {"jets": 500, "found_in_test_files": 500}
    assert 0 < r["selected_in_window"] < r["selected"] < 1000
    assert all(v[s]["jet"] == 0 for v in rep["present"].values() for s in ("xbb", "xbs"))
    assert r["pair_sizes"]["1"] < r["pair_sizes"]["5"]
    assert all("evaluation jets in the mass window" in f for f in rep["flags"]) and len(rep["flags"]) == 2


def test_a_missing_a_new_and_a_retyped_column_are_named(world):
    rng, _, _, run, _ = world
    t = S._jets(rng, 300, 0)
    odd = t.drop(["part_d0err"]).append_column("event_weight", pa.array(np.ones(300)))
    odd = odd.set_column(odd.schema.get_field_index("jet_pt"), "jet_pt", pa.array(t.column("jet_pt").to_numpy().astype(np.float64)))
    rep = run([S._jets(rng, 300, 0), odd], [S._jets(rng, 300, 0)])
    good, bad = rep["signals"]["xbb"]["files"]
    assert not (good["missing"] or good["new"] or good["other_type"] or good["missing_for_our_networks"])
    assert bad["missing"] == bad["missing_for_our_networks"] == ["part_d0err"] and bad["new"] == ["event_weight"]
    assert bad["other_type"] == {"jet_pt": ["scalar float", "scalar double"]}
    assert any("xbb: 1 of 2 files without a column our networks read: part_d0err" in f for f in rep["flags"])


def test_without_a_key_column_the_overlap_is_said_to_be_unknown(world):
    rng, _, _, run, _ = world
    rep = run([S._jets(rng, 300, 0).drop(["jet_energy"])], [S._jets(rng, 300, 0)])
    assert "repeated_jet" not in rep["signals"]["xbb"] and any("xbb: no key" in f for f in rep["flags"])
    assert all("xbb" not in v for v in rep["present"].values())


def test_repeated_jets_are_counted_within_and_between_files_and_signals(world):
    rng, _, _, run, _ = world
    a, b, c = S._jets(rng, 300, 0), S._jets(rng, 300, 0), S._jets(rng, 300, 0)
    a = _copy(a, np.arange(5), a, np.arange(100, 105))
    b = _copy(b, np.arange(7), a, np.arange(200, 207))
    c = _copy(c, np.arange(4), a, np.arange(290, 294))
    rep = run([a, b], [c])
    r = rep["signals"]["xbb"]
    assert [f["repeated_jets"] for f in r["files"]] == [5, 0] and r["repeated_jet"] == 12
    assert rep["present"]["the other new signal"]["xbs"]["jet"] == 4
    assert any("xbb: 12 repeated jets" in f for f in rep["flags"])


def test_jets_shared_with_the_staged_sets_and_with_jetclass2_are_found(world):
    rng, tab, old, run, _ = world
    t = S._jets(rng, 400, 0)
    t = _copy(t, np.arange(6), old, np.arange(6))                        # staged pool
    t = _copy(t, np.arange(10, 13), old, np.arange(900, 903))            # staged evaluation
    t = _copy(t, np.arange(20, 28), tab["Res2P_0001"], np.arange(8))     # pretraining training
    t = _copy(t, np.arange(40, 42), tab["Res2P_0250"], np.arange(2))     # JetClass-II test
    t = _with(_copy(t, [50], tab["QCD_0000"], [9]), "jet_sdmass", [50], [77.0])      # groomed mass recomputed: looser key only
    rep = run([t], [S._jets(rng, 300, 0)])
    got = {k: v["xbb"]["jet"] for k, v in rep["present"].items()}
    assert got["staged xbb/pool"] == 6 and got["staged xbb/eval"] == 3 and got["the present raw files, Xbb_ntuple"] == 9
    j = rep["jetclass2"]
    assert j["pretrain_train"]["xbb"] == {"jet": 8, "pt_eta": 9} and j["ft_test"]["xbb"]["jet"] == 2 and j["ft_heldout"]["xbb"]["jet"] == 0
    assert any("xbb: 8 jets also in JetClass-II pretrain_train" in f for f in rep["flags"])
    assert not any(f.startswith("xbs") and "also in" in f for f in rep["flags"])


def test_values_that_are_missing_or_not_finite_are_counted(world):
    rng, _, _, run, _ = world
    t = _with(_with(S._jets(rng, 300, 0), "jet_pt", [3, 4], [np.nan, np.inf]), "jet_sdmass", [7], [np.nan])
    e = t.column("part_energy").combine_chunks()
    v = np.array(e.values.to_numpy())
    v[:11] = np.nan
    t = t.set_column(t.schema.get_field_index("part_energy"), "part_energy", pa.ListArray.from_arrays(e.offsets, pa.array(v)))
    eta = t.column("jet_eta").to_pylist()
    eta[9] = None
    t = t.set_column(t.schema.get_field_index("jet_eta"), "jet_eta", pa.array(eta, pa.float32()))
    rep = run([t], [S._jets(rng, 300, 0)])
    assert rep["signals"]["xbb"]["files"][0]["not_finite"] == {"jet_pt": 2, "jet_sdmass": 1, "part_energy": 11, "jet_eta": 1}
    assert any("not finite: jet_eta, jet_pt, jet_sdmass, part_energy" in f for f in rep["flags"])


def test_a_root_file_is_read_and_a_report_is_never_overwritten(world):
    rng, _, _, run, tmp = world
    f = tmp / "new.root"
    S._outside_sample(f, rng, 800)
    trees, cols = IN.columns(str(f))
    assert trees == {"tree": 800} and cols["part_px"].startswith("list float") and cols["jet_pt"] == "scalar float"
    jets, bad, codes = IN.read(str(f), "tree")
    assert jets["jet_pt"].size == 800 and not bad and not codes
    (tmp / "report.json").write_text("kept")
    with pytest.raises(SystemExit, match="exists"):
        IN.main(["--folder", str(tmp), "--signals", "xbb=new", "--out", str(tmp / "report.json")])
    assert (tmp / "report.json").read_text() == "kept"


def test_two_jets_of_one_event_in_neighbouring_rows_show(world):
    phi = np.random.default_rng(2).uniform(-np.pi, np.pi, 4000)
    pairs = np.c_[phi, phi + np.pi].ravel()
    r = IN.back_to_back([(pairs + np.pi) % (2 * np.pi) - np.pi])
    assert r["neighbours"] > 0.5 and r["random_pairs"] < 0.15
    assert IN.back_to_back([phi])["neighbours"] < 0.15


def test_the_newest_cycle_of_a_tree_is_the_one_counted(tmp_path):
    """The extended samples of 2026-12-28 keep an older, shorter cycle of the tree beside the complete one."""
    import uproot
    f = tmp_path / "two.root"
    with uproot.recreate(f) as r:
        for n in (30, 50):
            r["tree"] = {c: np.arange(n, dtype=np.float32) + 1 for c in KEY}
    with uproot.open(f) as r:
        assert len([k for k in r.classnames() if k.startswith("tree")]) == 2
    trees, cols = IN.columns(str(f))
    out, jets = IN.survey([str(f)], cols, KEY, IN.JET_LEVEL, 2)
    assert trees == {"tree": 50} and out["jets"] == jets["jet_pt"].size == 50 and out["repeated_jet"] == 0


def test_the_jet_level_reading_gives_the_same_jets(world):
    rng, _, _, _, tmp = world
    for d in (tmp / "r.root", tmp / "p.parquet"):
        S._outside_sample(d, rng, 400) if d.suffix == ".root" else pq.write_table(S._jets(rng, 400, 0), d)
        tree = next(iter(IN.columns(str(d))[0]))
        full, some = IN.read(str(d), tree)[0], IN.read(str(d), tree, IN.JET_LEVEL)[0]
        assert set(KEY) <= set(full) and set(full) == set(some)
        assert all(np.array_equal(full[c], some[c]) for c in full)

"""The read-out side of the self-supervised model (masked particle modeling) and of the attentive probe (LEDGER
2026-12-18 ~22:0x; docs/ops/ssl_readout_impl_1218.txt): every table and macro is unchanged until they are shown
(experiments/FIGS/v2_ssl.shown; its gate is tested in test_ssl_tables.py), and with synthetic data each appears as a row
of mean +- SD over its three runs. roc_points.py pairs188 --mode attn on synthetic logits."""
import hashlib
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import mlst_v2_tables as V  # noqa: E402
import v2_rev38 as V38  # noqa: E402
import v2_sizes as SZ  # noqa: E402
import v2_ssl as SS  # noqa: E402

MAPS = V.class_maps(ROOT)
SSL_RUNS = ["mtx-mpmcfm-s1", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3"]
# Table 2's rows as they stood before the self-supervised model and the attentive probe (HEAD f22ca1f4)
ROWS_BEFORE = (["188 classes", "162 classes", "43 classes", "17 classes", "17 classes (random)", "untrained network",
                "Sophon (released)"] + ["188 classes", "162 classes", "43 classes", "17 classes", "17 classes (random)",
                                        "trained from scratch"])
CAPTION_BEFORE = (r"\caption{Accuracy of linear probes on frozen features and of fine-tuned models. Rejection is evaluated "
                  r"at 30\% signal efficiency. Entries with errors give the mean $\pm$ one standard deviation across runs "
                  r"or random groupings. Fine-tuning uses \VProbeNTrain{} jets for JetClass-II, \FtSizeESix{} for JetClass "
                  r"and the full binary training sets.}")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rows(tex: str) -> list:
    return [ln.split(" & ")[0] for ln in tex.splitlines() if " & " in ln and not ln.startswith(" ")]


def _pm(cell: str) -> tuple:
    """(mean, SD) of a printed cell; SD 0 when the runs agree and the value prints alone."""
    m, _, sd = cell.partition(r"\,$\pm$\,")
    return float(m.replace("{,}", "")), float(sd.replace("{,}", "") or 0)


def _cell(tex: str, block: str, label: str) -> list:
    """The cells of the row `label` under the italic heading `block`."""
    cur = None
    for ln in tex.splitlines():
        if r"\textit{" in ln:
            cur = ln.split(r"\textit{")[1].split("}")[0]
        elif ln.startswith(label + " & ") and cur == block:
            return [c.strip() for c in ln.removesuffix(r" \\").split(" & ")[1:]]
    raise AssertionError(f"no row {label!r} under {block!r}")


@pytest.fixture(scope="module")
def got():
    return V.capture(ROOT)       # one run of the paper's build (the render's input), ~1 min


@pytest.fixture
def absent(monkeypatch, tmp_path):
    """The gate closed, and the readers on a data folder without any of the new inputs."""
    monkeypatch.setattr(SS, "SHOW", False)
    monkeypatch.setattr(SS, "pooled_accuracy", lambda data, f=SS.pooled_accuracy: f(tmp_path))
    monkeypatch.setattr(SS, "attn_accuracy", lambda data, f=SS.attn_accuracy: f(tmp_path))
    monkeypatch.setattr(SS, "ssl_ft", lambda R, data, f=SS.ssl_ft: f(R, tmp_path))


def test_the_readers_return_nothing_without_their_files(tmp_path):
    assert SS.pooled_accuracy(tmp_path) == {} and SS.attn_accuracy(tmp_path) == {} and SS.ssl_ft(None, tmp_path) == {}
    assert V38.e2more(types.SimpleNamespace(RAND=(), INIT_BN_MODELS=()), ROOT, tmp_path, {}) == ({}, [])
    assert SS.ssl_runs(ROOT) == SSL_RUNS


def test_without_the_new_data_table2_and_the_size_table_are_as_before(got, absent):
    t2 = V.tables23(got, MAPS)[0]
    assert _rows(t2) == ROWS_BEFORE and CAPTION_BEFORE in t2
    assert "Attentive probe" not in t2 and SS.SSL_LABEL not in t2
    size = V.appendix_tables(got, MAPS)["table_size.tex"]
    assert SS.SSL_LABEL not in size and size.count("trained from scratch") == 2


def _ssl_per(acc: dict) -> dict:
    """per of v2_ssl.ssl_ft: {key: {mpmcfm-s<k>: {N: [record]}}} with accuracy acc[key][k-1], R30 100 + k."""
    n = {"jc2": 1_000_000, "jc1": 1_000_000, "top": 1_200_000, "qg": 1_600_000}
    return {key: {f"mpmcfm-s{k}": {n[key]: [{"accuracy": a, "r30": 100.0 + k}]} for k, a in enumerate(v, 1)}
            for key, v in acc.items()}


@pytest.fixture
def shown(monkeypatch):
    """The gate open (v2_ssl.shown), with a resonance read-out for the table built beside the size table."""
    monkeypatch.setattr(SS, "shown", lambda root, data: SSL_RUNS)
    monkeypatch.setattr(SS, "resonance", lambda data, runs, s: [50.0, 51.0, 52.0])


def test_with_synthetic_data_table_2_has_one_fine_tuned_row_more(got, monkeypatch, shown):
    per = _ssl_per({"jc2": (0.36, 0.37, 0.38), "jc1": (0.81, 0.82, 0.83), "top": (0.92, 0.93, 0.94),
                    "qg": (0.82, 0.83, 0.84)})
    monkeypatch.setattr(SS, "ssl_ft", lambda R, data: per)
    t2 = V.tables23(got, MAPS)[0]
    ft = [_pm(x) for x in _cell(t2, "Fine-tuned", SS.SSL_LABEL)]
    assert ft == [(37.0, 1.0), (82.0, 1.0), (93.0, 1.0), (102.0, 1.0), (83.0, 1.0), (102.0, 1.0)]
    # its class token is not trained: no row under the linear probe; the attentive probe is table C3's
    assert _rows(t2) == ROWS_BEFORE[:-1] + [SS.SSL_LABEL, ROWS_BEFORE[-1]] and CAPTION_BEFORE in t2


def test_the_size_table_takes_the_self_supervised_model_at_every_size(got, monkeypatch, shown):
    B = SZ.builder()
    sizes = sorted({*B.SIZES_KEPT, *B.SIZES_NEW["jc2b"]})
    per = {key: {f"mpmcfm-s{k}": {n: [{"accuracy": base + 0.01 * k}] for n in sizes} for k in (1, 2, 3)}
           for key, base in (("jc2", 0.30), ("jc1", 0.70))}
    monkeypatch.setattr(SS, "ssl_ft", lambda R, data: per)
    size = V.appendix_tables(got, MAPS)["table_size.tex"]
    head = [ln for ln in size.splitlines() if ln.startswith("Training jets")]
    assert len(head) == 2 and all(SS.SSL_LABEL in h for h in head)
    col = [h.split(" & ").index(SS.SSL_LABEL) for h in head][0]
    vals = [ln.split(" & ")[col] for ln in size.splitlines() if ln.startswith(r"\ensuremath")]
    assert len(vals) == 2 * len(sizes)
    assert {_pm(v) for v in vals} == {(32.0, 1.0), (72.0, 1.0)}
    S = SZ.Sizes(got["R"], {}, {}, ssl=per)
    assert S.records("jc2b", 1000, SZ.SSL) == {m: {"accuracy": 0.30 + 0.01 * k} for k, m in enumerate(SSL_RUNS, 1)}


def _settled_builder():
    b = SZ.builder()
    b.SSL_ROW_RATE.update({k: v[0] for k, v in b.SSL_SEARCH_START.items()})
    b.SSL_NOT_READ = ()
    return b


def _ssl_readout(b) -> dict:
    rows = {f"{b.TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c for c in b.ssl_row_cells(with_search=True)}
    cells = {}
    for key, d in b.ssl_readout_cells().items():
        c = rows.get(key)
        cells[key] = {"accuracy": 0.5, "dir": d, "recipe": {
            "lr": c["lr"], "max_epochs": str(c["epochs"]), "steps_per_epoch": str(c["spe"] // b.BATCH),
            "subset": f"/data/x/train_N{c['n']}_s1.parquet"} if c else {"lr": "1e-4"}}
        if key.startswith("leg_qg/"):
            cells[key]["herwig"] = {"accuracy": 0.4}
    return {"cells": cells, "missing": [], "root": "/data/results/ft_v2/ssl"}


def test_the_fine_tuning_read_out_is_checked_cell_by_cell(tmp_path):
    b = _settled_builder()
    R = types.SimpleNamespace(_rate_builder=lambda: b, _budget_cells=_load("mlst_results", "experiments/FIGS/mlst_results.py")._budget_cells)
    doc = _ssl_readout(b)
    (tmp_path / "budget").mkdir()
    f = tmp_path / SS.SSL_FT
    f.write_text(json.dumps(doc))
    per = SS.ssl_ft(R, tmp_path)
    assert sorted(per) == ["jc1", "jc2", "jc2_qcd", "qg", "qg_herwig", "top"]
    assert sorted(per["jc2"]) == ["mpmcfm-s1", "mpmcfm-s2", "mpmcfm-s3"] and sorted(per["jc2"]["mpmcfm-s1"]) == list(b.SSL_SIZES)
    assert per["top"]["mpmcfm-s2"] == {1_200_000: [doc["cells"]["leg_top/mpmcfm-s2/N1200000/s1"]]}
    assert per["qg_herwig"]["mpmcfm-s3"][1_600_000] == [{"accuracy": 0.4}]
    for bad in ({"missing": ["leg2/mpmcfm-s1/N1000/s1"]},
                {"cells": {k: v for k, v in doc["cells"].items() if k != "leg2/mpmcfm-s1/N1000/s1"}},
                {"cells": {**doc["cells"], "leg2/mpmcfm-s1/N1000/s1": {**doc["cells"]["leg2/mpmcfm-s1/N1000/s1"],
                                                                    "recipe": {**doc["cells"]["leg2/mpmcfm-s1/N1000/s1"]["recipe"], "lr": "9e-9"}}}},
                {"cells": {**doc["cells"], "leg_top/mpmcfm-s1/N1200000/s1": {**doc["cells"]["leg_top/mpmcfm-s1/N1200000/s1"], "dir": "/x"}}}):
        f.write_text(json.dumps({**doc, **bad}))
        with pytest.raises(SystemExit):
            SS.ssl_ft(R, tmp_path)


def test_attentive_probe_metrics_are_one_set_of_checked_test_jets(tmp_path):
    d = tmp_path / SS.ATTN
    d.mkdir()
    for m, sha in (("mtx-l188-s1", "a"), ("mtx-mpmcfm-s1", "a")):
        (d / f"{m}.json").write_text(json.dumps({"test_accuracy": 0.4, "test_label188_sha256": sha,
                                                 "labels_checked_against": "label188.npy"}))
    assert SS.attn_accuracy(tmp_path) == {"mtx-l188-s1": 0.4, "mtx-mpmcfm-s1": 0.4}
    (d / "initbn-s1.json").write_text(json.dumps({"test_accuracy": 0.1, "test_label188_sha256": "b",
                                                  "labels_checked_against": "label188.npy"}))
    with pytest.raises(SystemExit):
        SS.attn_accuracy(tmp_path)
    (d / "initbn-s1.json").write_text(json.dumps({"test_accuracy": 0.1, "test_label188_sha256": "a",
                                                  "labels_checked_against": None}))
    with pytest.raises(SystemExit):
        SS.attn_accuracy(tmp_path)


def _curve_doc(eff: float, sha: str = "s") -> dict:
    grid = [0.5, 0.9]
    c = {"label_sha256": sha, "eps_s_at_eps_b_0.01": eff, "rejection": [50.0, 10.0 * eff], "n_bkg_pass": [100, 30],
         "n_background": 1000}
    return {"eps_grid": grid, "curves": {p: dict(c) for p, _ in V38.PAIRS}}


def test_the_same_jets_macros_appear_once_their_families_are_pulled(tmp_path):
    runs = {a: [f"mtx-{a.lower()}-s{k}" for k in (1, 2, 3)] for a, _ in V38.SETS}
    runs.update({f"G{k}": [f"mtx-g{k}-s1"] for k in range(1, 6)})
    R = types.SimpleNamespace(RAND=tuple(f"G{k}" for k in range(1, 6)), INIT_BN_MODELS=("initbn-s1", "initbn-s2", "initbn-s3"))
    ref = tmp_path / V38.SAME_DIRS["Lp"]
    ref.mkdir(parents=True)
    (ref / "mtx-l188-s1.json").write_text(json.dumps(_curve_doc(0.9)))
    attn = tmp_path / dict(V38.MORE_DIRS)["Attn"]
    attn.mkdir(parents=True)
    assert V38.e2more(R, ROOT, tmp_path, runs) == ({}, [])          # no curves: not pulled yet
    for ms in runs.values():
        for m in ms:
            (attn / f"{m}.json").write_text(json.dumps(_curve_doc(0.9)))
    for m, e in zip(SSL_RUNS, (0.50, 0.60, 0.70)):
        (attn / f"{m}.json").write_text(json.dumps(_curve_doc(e)))
    out, lines = V38.e2more(R, ROOT, tmp_path, runs)
    assert out["VEffOneAttnBbSsl"] == r"60.0\,$\pm$\,10.0" and out["VEffOneAttnBbFull"] == r"90.0\,$\pm$\,0.0"
    assert "VEffOneAttnBbInit" not in out and "VEffOneAttnBbRand" in out and lines
    assert all(k.isalpha() for k in out)
    ft = tmp_path / dict(V38.MORE_DIRS)["Ft"]
    ft.mkdir(parents=True)
    for m in SSL_RUNS:
        (ft / f"{m}.json").write_text(json.dumps(_curve_doc(0.8)))
    out, _ = V38.e2more(R, ROOT, tmp_path, runs)
    assert out["VEffOneFtQcdBSsl"] == r"80.0\,$\pm$\,0.0" and not any(k.startswith("VEffOneFt") and not k.endswith("Ssl") for k in out)
    (ft / "mtx-mpmcfm-s2.json").write_text(json.dumps(_curve_doc(0.8, sha="other jets")))
    with pytest.raises(SystemExit):
        V38.e2more(R, ROOT, tmp_path, runs)


# ------------------------------------------------------------------ roc_points.py pairs188 --mode attn
pytest.importorskip("sklearn")
RP = _load("roc_points", "experiments/FT/roc_points.py")


def _attn_inputs(tmp_path, monkeypatch, model: str = "mtx-mpmcfm-s1"):
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(188), 30)
    ref = tmp_path / "lpbal" / "mtx-l188-s1" / "jc2bal" / "test" / "best70"
    ref.mkdir(parents=True)
    np.save(ref / "label188.npy", y.astype(np.int16))
    monkeypatch.setattr(RP, "PROBE_BAL", tmp_path / "lpbal")
    monkeypatch.setattr(RP, "ATTN_ROOT", tmp_path / "attn")
    z = rng.normal(size=(y.size, 188)).astype(np.float32)
    z[np.arange(y.size), y] += 2.0
    d = tmp_path / "attn" / model
    d.mkdir(parents=True)
    np.savez(d / "test_logits.npz", rows=np.arange(y.size, dtype=np.int64), y=y.astype(np.int16), logits=z.astype(np.float16))
    m = {"n_test": int(y.size), "test_accuracy": float(np.mean(z.argmax(1) == y)),
         "test_label188_sha256": hashlib.sha256(y.astype(np.int16).tobytes()).hexdigest()}
    (d / "metrics.json").write_text(json.dumps(m))
    return d, m


def test_attentive_probe_pair_curves_from_its_float16_logits(tmp_path, monkeypatch):
    _attn_inputs(tmp_path, monkeypatch)
    out = tmp_path / "pairs188_attn"
    RP.main(["pairs188", "--mode", "attn", "--models", "mtx-mpmcfm-s1", "--out-dir", str(out), "--allow-out", str(tmp_path)])
    doc = json.loads((out / "mtx-mpmcfm-s1.json").read_text())
    assert doc["family"] == "pairs188_attn" and doc["checkpoint"] == "best70" and (out / "DONE").exists()
    assert sorted(doc["curves"]) == sorted(RP.PAIRS188) and doc["method"].startswith("attentive probe")


def test_attentive_probe_logits_that_are_not_its_metrics_are_refused(tmp_path, monkeypatch):
    d, m = _attn_inputs(tmp_path, monkeypatch)
    (d / "metrics.json").write_text(json.dumps({**m, "test_accuracy": m["test_accuracy"] - 0.01}))
    with pytest.raises(SystemExit):
        RP.attn_logits188("mtx-mpmcfm-s1")
    (d / "metrics.json").write_text(json.dumps({**m, "test_label188_sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        RP.attn_logits188("mtx-mpmcfm-s1")


def test_the_attentive_and_self_supervised_paths_agree_across_scripts():
    jobs = _load("build_jc2bal_jobs", "scripts/build_jc2bal_jobs.py")
    pull = _load("pull_mlst_data", "experiments/FIGS/pull_mlst_data.py")
    assert str(RP.ATTN_ROOT) == jobs.ATTN_ROOT == str(pull.ATTN)
    assert tuple(SSL_RUNS) == jobs.ATTN_SSL
    # the pull runs from stdin with no repository, so its pattern is written out: it takes every run of the list and
    # nothing else (no temporary file, no smoke, no masked-particle run of 18 Dec)
    assert all(pull.SSL_POOLED.fullmatch(f"{m}.json") for m in SSL_RUNS)
    assert all(pull.POOLED_FITS.joinpath(f"{m}.json").match("mtx-mpmcfm-*.json") for m in SSL_RUNS)
    assert not [f for f in ("mtx-mpmcfm-s1.tmp.json", "mtx-mpmcfm-s1-smoke1.json", "mtx-mpm-s1.json", "mtx-l188-s1.json")
                if pull.SSL_POOLED.fullmatch(f)]
    b = _settled_builder()
    keys = b.ssl_readout_cells()
    assert {f"leg_jc2b/{m[len('mtx-'):]}/N1000000/s1" for m in SSL_RUNS} <= set(keys)     # roc_points' SSL_FT_METRICS keys
    assert RP.SSL_RUNS == tuple(SSL_RUNS)
    assert [m for m, _ in V38.MORE_DIRS] == ["Lp", "Attn", "Ft"]


def test_the_pull_takes_both_mean_token_probes_of_the_self_supervised_runs(tmp_path, monkeypatch):
    """23 Dec: the JetClass probe on the mean particle token was not pulled. It goes beside the supervised runs' fits."""
    pull, mean = _load("pull_mlst_data", "experiments/FIGS/pull_mlst_data.py"), _load("build_meantoken_jobs", "scripts/build_meantoken_jobs.py")
    assert str(pull.MEAN_JC1) == f"{mean.ROOT}/fits_jc1"
    for const in ("POOLED_FITS", "MEAN_JC1"):
        (tmp_path / const).mkdir()
        monkeypatch.setattr(pull, const, tmp_path / const)
        for f in ("mtx-mpmcfm-s1.json", "mtx-mpmcfm-s1.tmp.json", "mtx-l188-s1.json"):
            (tmp_path / const / f).write_text("{}")
    assert pull.ssl_mean_token() == [("linprobe/pooled/mtx-mpmcfm-s1.json", tmp_path / "POOLED_FITS" / "mtx-mpmcfm-s1.json"),
                                     ("meantoken/jc1/mtx-mpmcfm-s1.json", tmp_path / "MEAN_JC1" / "mtx-mpmcfm-s1.json")]
    assert (ROOT / "experiments/FIGS/data/v2/meantoken/jc1/mtx-l188-s1.json").exists()


# ------------------------------------------------------------------ roc_points.py pairs188 --mode pooled
def _pooled_inputs(tmp_path, monkeypatch, model: str = "mtx-l188-s1", acc_shift: float = 0.0):
    """A fitted linear probe on the mean particle token as pooled_probe.py saves it (the class token's format)."""
    rng = np.random.default_rng(2)
    y = np.repeat(np.arange(188), 30)
    ref = tmp_path / "lpbal" / "mtx-l188-s1" / "jc2bal" / "test" / "best70"
    ref.mkdir(parents=True)
    np.save(ref / "label188.npy", y.astype(np.int16))
    monkeypatch.setattr(RP, "PROBE_BAL", tmp_path / "lpbal")
    monkeypatch.setattr(RP, "POOL_BAL", tmp_path / "pool")
    x = rng.normal(size=(y.size, 128)).astype(np.float32)
    coef = rng.normal(size=(188, 128))
    x += 0.5 * coef[y].astype(np.float32)
    fdir = tmp_path / "pool" / model / "jc2bal" / "test" / "best70"
    fdir.mkdir(parents=True)
    np.save(fdir / "pooled.npy", x)
    np.save(fdir / "label188.npy", y.astype(np.int16))
    z = x.astype(np.float64) @ coef.T
    probs = tmp_path / "pool" / "fits_probs" / model / "best70"
    probs.mkdir(parents=True)
    np.savez(probs / "jc2bal_N1000000.npz", rows=np.arange(y.size), y=y, coef=coef, intercept=np.zeros(188),
             classes=np.arange(188), scaler_mean=np.zeros(128, np.float32), scaler_scale=np.ones(128, np.float32))
    (tmp_path / "pool" / "fits").mkdir(parents=True)
    acc = float(np.mean(z.argmax(1) == y)) + acc_shift
    (tmp_path / "pool" / "fits" / f"{model}.json").write_text(
        json.dumps({"cells": {"best70": {"jc2bal": {"1000000": {"accuracy": acc}}}}}))


def test_mean_token_probe_pair_curves_from_its_saved_fit(tmp_path, monkeypatch):
    _pooled_inputs(tmp_path, monkeypatch)
    out = tmp_path / "pairs188_pooled"
    RP.main(["pairs188", "--mode", "pooled", "--models", "mtx-l188-s1", "--out-dir", str(out), "--allow-out", str(tmp_path)])
    doc = json.loads((out / "mtx-l188-s1.json").read_text())
    assert doc["family"] == "pairs188_pooled" and doc["method"].startswith("linear probe on the frozen mean particle token")
    assert sorted(doc["curves"]) == sorted(RP.PAIRS188) and (out / "DONE").exists()


def test_mean_token_probe_that_is_not_its_fit_is_refused(tmp_path, monkeypatch):
    _pooled_inputs(tmp_path, monkeypatch, acc_shift=0.01)
    with pytest.raises(SystemExit):
        RP.probe_logits188("mtx-l188-s1", "best70", pooled=True)


def test_the_curves_readers_expect_the_family_the_writer_gives():
    """roc_points.py pairs188 names the family by its mode, not by the folder: the table build refused every fine-tuned curve
    of the rehearsal (23 Dec)."""
    text = (ROOT / "experiments/FT/roc_points.py").read_text()
    assert text.count('a.family = f"pairs188_{a.mode}"') == 1
    assert [SS.FAMILIES[c] for c in SS.CURVES] == [f"pairs188_{m}" for m in ("pooled", "attn", "ft")]

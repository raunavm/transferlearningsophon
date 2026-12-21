"""The self-supervised runs in the paper's tables (experiments/FIGS/v2_ssl.py; LEDGER 2026-12-21): nothing changes while
the switch SHOW is off or a run has no product; with SHOW on and all three runs pulled, their rows are the mean +- SD of
three runs, a dash where nothing is measured; a missing product, or one on other test jets, stops the build. Synthetic
products on the pulled supervised references."""
import importlib.util
import json
import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/FIGS/data/v2"
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import ev38_stats as E38  # noqa: E402
import mlst_v2_tables as V  # noqa: E402
import v2_rev38 as V38  # noqa: E402
import v2_sizes as SZ  # noqa: E402
import v2_readouts as VR  # noqa: E402
import v2_ssl as SS  # noqa: E402

MAPS = V.class_maps(ROOT)
RUNS = ["mtx-mpmcfm-s1", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3"]
PM = r"\,$\pm$\,"
CURVE_REF = f"{V38.SAME_DIRS['Lp']}/mtx-l188-s1.json"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _settled_builder():
    b = SZ.builder()
    b.SSL_ROW_RATE.update({k: v[0] for k, v in b.SSL_SEARCH_START.items()})
    return b


B = _settled_builder()


def _write(path: pathlib.Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def _read(path: pathlib.Path):
    return json.loads(path.read_text())


def _curves(eff: float) -> dict:
    ref = _read(DATA / CURVE_REF)["curves"]
    return {"eps_grid": [0.5, 0.9], "curves": {
        p: {"label_sha256": ref[p]["label_sha256"], V38.EFF_KEY: eff, "rejection": [50.0, 10.0], "n_bkg_pass": [100, 30]}
        for p, _ in V38.PAIRS}}


def _run_products(d: pathlib.Path, run: str) -> None:
    """Run k: mean-token accuracy 0.299 + 0.002 k, attentive 0.42 + 0.01 k, curves 0.6 + 0.1 k, resonance 0.50 + 0.01 k."""
    k = int(run[-1])
    _write(d / SS.SSL_POOLED / f"{run}.json",
           {"model": run, "checkpoint_sha256": f"ckpt{k}", "cells": {"best70": {"jc2bal": {"1000000": {"accuracy": round(0.299 + 0.002 * k, 6)}}}}})
    _write(d / SS.ATTN / f"{run}.json", _attn(0.42 + 0.01 * k, run))
    for c in SS.CURVES:
        _write(d / c / f"{run}.json", {**_curves(0.6 + 0.1 * k), "model": run, "family": SS.FAMILIES[c]})
    for s in SS.SIGNALS:
        doc = _read(DATA / f"xbx_v5/{s}/mtx-l188-s1.json")
        doc.update(model=run, readout="pooled particle tokens (extract_v2 pooled.npy)")
        doc["signals"][s]["linear"]["eps_s_at_star"] = 0.50 + 0.01 * k
        _write(d / SS.XBX / s / f"{run}.json", doc)


def _attn(acc: float, run: str = "mtx-l188-s1") -> dict:
    return {"test_accuracy": acc, "test_label188_sha256": "a", "labels_checked_against": "label188.npy", "model": run,
            "run_dir": f"/data/x/{run}", "checkpoint_tag": "best70", "checkpoint_sha256": f"ckpt{run[-1]}", "n_read": 958933,
            "recipe": {"lr": 0.001}}


def _shared(d: pathlib.Path) -> None:
    """The fine-tuning read-out (accuracy 0.35 + 0.01 k in every cell, Rej30 100 + k) and the four bootstraps."""
    want = {k.split("/")[0]: c for k, c in _read(DATA / "budget/fixed_metrics.json")["cells"].items()}
    rows = {f"{B.TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c for c in B.ssl_row_cells(with_search=True)}
    cells = {}
    for key, folder in B.ssl_readout_cells().items():
        tree, init, *_ = key.split("/")
        c, k = rows.get(key), int(init[-1])
        cells[key] = {"accuracy": 0.35 + 0.01 * k, "r30": 100.0 + k, "dir": folder, "herwig": {"accuracy": 0.4},
                      **{f: want[tree][f] for f in ("n_jets", "label188_sha256") if f in want[tree]},
                      "recipe": {"lr": c["lr"], "max_epochs": str(c["epochs"]), "steps_per_epoch": str(c["spe"] // B.BATCH),
                                 "subset": f"/data/x/train_N{c['n']}_s1.parquet"} if c else {"lr": "1e-4"}}
        cells[key]["recipe"]["head_lr_mult"] = str(SS.HEAD_LR / float(cells[key]["recipe"]["lr"]))
        cells[key]["init_checkpoint"] = {"run_dir": f"/data/x/mtx-{init}", "metric": "-val.loss", "sha256": f"ckpt{k}"}
    _write(d / SS.SSL_FT, {"cells": cells, "missing": [], "root": B.SSL_ROOT})
    acc = {"pooled": lambda k: round(0.299 + 0.002 * k, 6), "attn": lambda k: 0.42 + 0.01 * k, "ft": lambda k: 0.35 + 0.01 * k}
    for f, ref in SS.BOOTS.items():
        rec = lambda k: {"r90": {"value": 80.0 + 10 * k}} if f == SS.BOOT_PAIRS else {      # noqa: E731
            "accuracy": {"value": acc[f.split("_")[0]](k)}}
        _write(d / SS.BOOT / f, {"jets_sha256": _read(DATA / ref)["jets_sha256"], "models": {m: rec(int(m[-1])) for m in RUNS}})


def _refs(d: pathlib.Path) -> pathlib.Path:
    """The supervised files the check compares with, copied from the pulled data."""
    for rel in {*SS.BOOTS.values(), "budget/fixed_metrics.json", CURVE_REF, *(f"xbx_v5/{s}/mtx-l188-s1.json" for s in SS.SIGNALS)}:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / rel, d / rel)
    _write(d / SS.ATTN / "mtx-l188-s1.json", _attn(0.40))
    return d


def _all(d: pathlib.Path) -> pathlib.Path:
    _refs(d)
    for m in RUNS:
        _run_products(d, m)
    _shared(d)
    return d


# ------------------------------------------------------------------ the gate
def test_the_switch_is_off_by_default():
    """Row naming and placement are the user's (framing); this test changes with that decision."""
    assert SS.SHOW is False and SS.SSL_LABEL == "self-supervised" and SS.ssl_runs(ROOT) == RUNS


def test_the_gate_takes_all_three_runs_and_the_switch(tmp_path, monkeypatch):
    d = _all(tmp_path)
    monkeypatch.setattr(SS, "SHOW", False)
    assert SS.shown(ROOT, d) == [] and SS.status(ROOT, d) is None       # everything pulled, switch off
    monkeypatch.setattr(SS, "SHOW", True)
    assert SS.shown(ROOT, d) == RUNS and SS.status(ROOT, d) is None
    for p in SS.products(d, RUNS[2]):
        p.unlink()
    assert SS.shown(ROOT, d) == [] and RUNS[2] in SS.status(ROOT, d)    # two of three runs


def _edit(rel, f):
    def go(d):
        doc = _read(d / rel)
        f(doc)
        _write(d / rel, doc)
    return go


FT1 = "leg_jc2b/mpmcfm-s1/N1000000/s1"
BAD = {
    "a run's curves missing": (lambda d: (d / SS.CURVES[2] / f"{RUNS[1]}.json").unlink(), "pulled without"),
    "a run's resonance fit missing": (lambda d: (d / SS.XBX / "xbs" / f"{RUNS[0]}.json").unlink(), "pulled without"),
    "the fine-tuning read-out missing": (lambda d: (d / SS.SSL_FT).unlink(), "pulled without"),
    "a bootstrap missing": (lambda d: (d / SS.BOOT / SS.BOOT_PAIRS).unlink(), "pulled without"),
    "a bootstrap of other jets": (_edit(f"{SS.BOOT}/{SS.BOOT_PAIRS}", lambda x: x.update(jets_sha256="0")), "not the test jets"),
    "a bootstrap without a run": (_edit(f"{SS.BOOT}/{SS.BOOT_PAIRS}", lambda x: x["models"].pop(RUNS[2])), f"no {RUNS[2]}"),
    "a bootstrap of another fit": (_edit(f"{SS.BOOT}/pooled_jc2bal_N1000000.json",
                                         lambda x: x["models"][RUNS[0]]["accuracy"].update(value=0.31)), "accuracy"),
    "a bootstrap of another cell": (_edit(f"{SS.BOOT}/ft_jc2bal_N1000000.json",
                                          lambda x: x["models"][RUNS[0]]["accuracy"].update(value=0.37)), "accuracy"),
    "fewer fine-tuning test jets": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1].update(n_jets=5)), "test jets"),
    "other top-tagging labels": (_edit(SS.SSL_FT, lambda x: x["cells"]["leg_top/mpmcfm-s2/N1200000/s1"].update(
        label188_sha256="0")), "test jets"),
    "another mass window": (_edit(f"{SS.XBX}/xbb/{RUNS[0]}.json", lambda x: x.update(window=[100.0, 230.0])), "xbb"),
    "other resonance jets": (_edit(f"{SS.XBX}/xbs/{RUNS[1]}.json",
                                   lambda x: x["signals"]["xbs"]["linear"].update(n_b=1)), "xbs"),
    # audit 21 Dec, 1e: products of another run or checkpoint
    "the pooled fit of another run": (_edit(f"{SS.SSL_POOLED}/{RUNS[0]}.json", lambda x: x.update(model="mtx-l188-s1")), "mean-token"),
    "a pooled fit of another epoch": (_edit(f"{SS.SSL_POOLED}/{RUNS[0]}.json", lambda x: x.update(checkpoint_sha256="0")), "mean-token"),
    "a pooled fit without its checkpoint": (_edit(f"{SS.SSL_POOLED}/{RUNS[0]}.json", lambda x: x.pop("checkpoint_sha256")),
                                            "mean-token"),
    "the curves of another run": (_edit(f"{SS.CURVES[0]}/{RUNS[0]}.json", lambda x: x.update(model="mtx-l188-s1")), "pairs188_pooled"),
    "the curves of another read-out": (_edit(f"{SS.CURVES[0]}/{RUNS[0]}.json", lambda x: x.update(family="pairs188_ft_ssl")),
                                       "pairs188_pooled"),
    "the attentive probe of another run": (_edit(f"{SS.ATTN}/{RUNS[0]}.json", lambda x: x.update(run_dir="/data/x/mtx-l188-s1")),
                                           "attentive probe"),
    "an attentive probe on fewer jets": (_edit(f"{SS.ATTN}/{RUNS[0]}.json", lambda x: x.update(n_read=100000)), "training"),
    "an attentive accuracy not its bootstrap's": (_edit(f"{SS.ATTN}/{RUNS[0]}.json", lambda x: x.update(test_accuracy=0.5)),
                                                  "accuracy"),
    "an untrained resonance fit": (_edit(f"{SS.XBX}/xbb/{RUNS[0]}.json", lambda x: x.update(checkpoint="init")), "checkpoint"),
    "fine-tuning from another run": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["init_checkpoint"].update(
        run_dir="/data/x/mtx-mpmcfm-s2")), "start"),
    "fine-tuning from another epoch": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["init_checkpoint"].update(sha256="0")), "start"),
    "fine-tuning with another head rate": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["recipe"].update(head_lr_mult="1")),
                                           "head rate"),
    "a class-token resonance fit": (_edit(f"{SS.XBX}/xbb/{RUNS[2]}.json", lambda x: x.pop("readout")), "read-out None"),
}


@pytest.mark.parametrize("case", BAD)
def test_a_missing_product_or_other_test_jets_stops(case, tmp_path, monkeypatch):
    d = _all(tmp_path)
    monkeypatch.setattr(SS, "SHOW", True)
    assert SS.shown(ROOT, d) == RUNS
    spoil, says = BAD[case]
    spoil(d)
    with pytest.raises(SystemExit, match=says):
        SS.shown(ROOT, d)


# ------------------------------------------------------------------ the tables
@pytest.fixture(scope="module")
def got():
    return V.capture(ROOT)       # one run of the paper's build (the render's input), ~1 min


def _tables(got) -> dict:
    """Every table and macro of mlst_v2_tables.main the self-supervised model can enter."""
    t2, _, _, lp, ft = V.tables23(got, MAPS)
    runs = got["R"]._pooled(got["summary"][4])
    return {"table1.tex": V.table1(MAPS, runs, 0, len(SS.shown(ROOT, DATA))), "table2.tex": t2,
            **V.appendix_tables(got, MAPS), "numbers.tex": V.numbers(got, lp, ft, MAPS, runs)}


@pytest.fixture(scope="module")
def before(got):
    """The tables on the repository's data with the switch off."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SS, "SHOW", False)
        return _tables(got)


@pytest.fixture
def pulled(got, tmp_path, monkeypatch):
    """Every read of the self-supervised model's data from a folder with all its products, and the attentive probe of
    every model of its table block."""
    d = _all(tmp_path)
    runs = got["R"]._pooled(got["summary"][4])
    for m in [m for a in V.NESTED + (V.RAND,) for m in runs[a]] + list(got["R"].INIT_BN_MODELS):
        _write(d / SS.ATTN / f"{m}.json", _attn(0.40, m))
        _write(d / SS.CURVES[1] / f"{m}.json", _curves(0.9))
    here = lambda f: lambda *a: f(*(d if isinstance(x, pathlib.Path) and x == DATA else x for x in a))     # noqa: E731
    for mod, names in ((SS, ("shown", "status", "pooled_accuracy", "attn_accuracy", "ssl_ft", "resonance", "bb_rej90")),
                       (V38, ("e2more",))):
        for n in names:
            monkeypatch.setattr(mod, n, here(getattr(mod, n)))
    monkeypatch.setattr(got["R"], "_rate_builder", lambda: B)
    return d


def test_a_closed_gate_changes_no_table_and_no_macro(got, before, pulled, monkeypatch):
    monkeypatch.setattr(SS, "SHOW", False)
    assert _tables(got) == before                      # every product pulled, switch off
    monkeypatch.setattr(SS, "SHOW", True)
    for p in SS.products(pulled, RUNS[1]):
        p.unlink()
    assert _tables(got) == before                      # switch on, two of three runs


def _row(tex: str, label: str, after: str = "") -> list:
    """The cells of the first row `label` below the text `after`."""
    ln = next(x for x in tex[tex.index(after):].splitlines() if x.startswith(label + " & "))
    return [c.strip() for c in ln.removesuffix(r" \\").split(" & ")[1:]]


def test_an_open_gate_prints_mean_sd_and_dashes(got, before, pulled, monkeypatch):
    monkeypatch.setattr(SS, "SHOW", True)
    now, L = _tables(got), SS.SSL_LABEL
    # Table 1: three runs on top of the paper's
    assert _row(now["table1.tex"], L.capitalize())[0] == "--" and _row(now["table1.tex"], L.capitalize())[-1] == "3"
    total = lambda t: int(_row(t["table1.tex"], "Total pretraining runs")[-1])      # noqa: E731
    assert total(now) == total(before) + 3
    # Table 2: no row among the class token's linear probes (audit 21 Dec, 1e M1), the attentive block, every fine-tuned
    # column; table C3 has its mean-token probe beside the label sets'
    t2 = now["table2.tex"]
    assert L not in t2.split(r"\textit{Attentive probe}")[0]
    ssl3 = VR.ssl_values(got["R"], pulled, RUNS)
    assert {w: (round(sum(v) / 3, 6), len(v)) for w, v in ssl3.items()} == {"Pool": (30.3, 3), "Attn": (44.0, 3), "Ft": (37.0, 3)}
    runs = got["R"]._pooled(got["summary"][4])
    c3 = VR.macros(got["R"], DATA, runs, {}, RUNS)[2]
    assert _row(c3, L) == ["--", "--", f"30.30{PM}0.20", f"44.00{PM}1.00", f"37.00{PM}1.00"] and c3.count(f"{L} & ") == 1
    assert L not in VR.macros(got["R"], DATA, runs, {})[2]
    assert _row(t2, L, r"\textit{Attentive probe}")[1:] == ["--"] * 5
    assert float(_row(t2, L, r"\textit{Attentive probe}")[0].split(PM)[0]) == 44.0
    ft = _row(t2, L, r"\textit{Fine-tuned}")
    assert [float(c.split(PM)[0]) for c in ft] == [37.0, 37.0, 37.0, 102.0, 37.0, 102.0]
    assert all(float(c.split(PM)[1]) == 1.0 for c in ft)
    # the resonance table: its own rows unchanged, then two linear-probe blocks, the supervised one from xbx_v5
    res, old = now["table_resonance.tex"], before["table_resonance.tex"]
    assert res.startswith(old.split(r"\bottomrule")[0]) and res.endswith(old.split(r"\bottomrule")[1])
    new = res.removeprefix(old.split(r"\bottomrule")[0])
    assert _row(new, L, r"\textit{Linear probe on the mean particle token}") == [f"52.00{PM}1.00"] * 2
    linear = [100 * _read(DATA / f"xbx_v5/xbb/mtx-l188-s{k}.json")["signals"]["xbb"]["linear"]["eps_s_at_star"] for k in (1, 2, 3)]
    assert _row(new, "188 classes", r"\textit{Linear probe on the class token}")[0].split(PM)[0] == f"{sum(linear) / 3:.2f}"
    assert L not in new.split(r"\textit{Linear probe on the mean")[0]
    assert "The final rows" in V.set_captions(old) and "The final rows" not in V.set_captions(res)
    assert "The two lower blocks use linear probes" in V.set_captions(res)
    # the size table: one more column in both blocks
    heads = [ln for ln in now["table_size.tex"].splitlines() if ln.startswith("Training jets")]
    assert len(heads) == 2 and all(L in h.split(" & ") for h in heads)
    # the macros: the model's own (and the attentive probe's) on top, every other one unchanged
    lines = {k: t["numbers.tex"].splitlines() for k, t in (("old", before), ("new", now))}
    extra = [ln for ln in lines["new"] if ln not in set(lines["old"])]
    assert [ln for ln in lines["new"] if ln not in set(extra)] == lines["old"]
    assert extra and all("Ssl}" in ln or "Attn" in ln for ln in extra)
    for w in ("Lp", "Attn", "Ft"):
        assert rf"\newcommand{{\VEffOne{w}BbSsl}}{{80.0{PM}10.0}}" in extra


def test_the_cells_of_the_hand_written_tables(tmp_path):
    d = _all(tmp_path)
    defs = r"\newcommand{\VRejNinetyTabBbFull}{1{,}466" + PM + "70}\n"
    assert V.ssl_macros(defs, d, RUNS).splitlines() == [
        r"\newcommand{\VSslName}{self-supervised}", rf"\newcommand{{\VRejNinetyTabBbSsl}}{{100{PM}10}}",
        r"\newcommand{\EvPoolAccSslPct}{30.3}"]


# ------------------------------------------------------------------ the pull and the compute totals
def test_the_pull_takes_the_builders_outputs_and_keeps_the_ssl_hours_apart(tmp_path):
    pull = _load("pull_mlst_data_st", "experiments/FIGS/pull_mlst_data.py")
    boot = _load("build_boot_tests_jobs_st", "scripts/build_boot_tests_jobs.py")
    assert str(pull.BOOT_SSL) == boot.SSL_BOOT
    assert {pathlib.Path(o).name for k in ("pooled", "attn") for o in boot.ssl_inputs(k)} <= set(SS.BOOTS)
    assert str(pull.XBX_SSL) == _load("build_xbx_jobs_st", "scripts/build_xbx_jobs.py").FITS_SSL
    rel = lambda p: str(pathlib.Path(p).relative_to(pull.FT))       # noqa: E731
    ssl = [rel(p) for p in B.ssl_readout_cells().values()] + [rel(c["out"]) for c in B.ssl_row_cells(with_search=True)]
    assert all(pull.SSL_CELL.match(c) for c in ssl)
    other = _read(DATA / "budget/ft_attempts.json")["cells"]
    assert not [c for c in other if pull.SSL_CELL.match(c)]
    # a pretraining run without a class accuracy (the self-supervised ones) has a compute record all the same
    for name, val in (("mtx-mpmcfm-s1", {}), ("mtx-l188-s1", {"acc": 0.4})):
        for e in range(pull.N_EPOCHS):
            _write(tmp_path / name / "metrics" / f"epoch-{e:03d}.json",
                   {"epoch": e, "device": "V100", "train": {"seconds": 2.0, "jets_per_s": 1.0}, "val": {"seconds": 1.0, **val}})
        got = pull.compute(tmp_path / name)["epochs"]
        assert len(got) == pull.N_EPOCHS and got[0].get("val_acc") == val.get("acc")


def test_the_pretraining_hours_stay_the_supervised_runs(tmp_path, monkeypatch):
    before = E38.d_cost()
    shutil.copytree(DATA / "compute", tmp_path / "compute")
    _write(tmp_path / "compute/mtx-mpmcfm-s1.json", {"run": "mtx-mpmcfm-s1", "epochs": [{"train_seconds": 9e9, "val_seconds": 0}]})
    monkeypatch.setattr(E38, "DATA", tmp_path)
    assert E38.d_cost() == before

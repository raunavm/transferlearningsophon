"""The self-supervised runs in the paper's tables (experiments/FIGS/v2_ssl.py; LEDGER 2026-12-21): nothing changes while
the switch SHOW is off or a run has no product; with SHOW on and all three runs pulled, their rows are the mean +- SD of
three runs, a dash where nothing is measured; a missing product, or one on other test jets, stops the build. Synthetic
products on the pulled supervised references."""
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/FIGS/data/v2"
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import ev38_stats as E38  # noqa: E402
import mlst_v2_tables as V  # noqa: E402
import ssl_test_numbers as TN  # noqa: E402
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
    b.SSL_NOT_READ = ()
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
           {"model": run, "checkpoint_sha256": f"ckpt{k}", "cells": {"best70": {"jc2bal": {"1000000": dict.fromkeys(
               ("accuracy", "accuracy_stored"), round(0.299 + 0.002 * k, 6))}}}})
    _write(d / SS.ATTN / f"{run}.json", _attn(0.42 + 0.01 * k, run))
    for c in SS.CURVES:
        _write(d / c / f"{run}.json", {**_curves(0.6 + 0.1 * k), "model": run, "family": SS.FAMILIES[c]})
    for s in SS.SIGNALS:
        doc = _read(DATA / f"xbx_v5/{s}/mtx-l188-s1.json")
        doc.update(model=run, readout="pooled particle tokens (extract_v2 pooled.npy)", checkpoint_sha256=f"ckpt{k}")
        doc["signals"][s]["linear"]["eps_s_at_star"] = 0.50 + 0.01 * k
        _write(d / SS.XBX / s / f"{run}.json", doc)


def _attn(acc: float, run: str) -> dict:
    return {**_read(DATA / SS.ATTN / "mtx-l188-s1.json"), "test_accuracy": acc, "test_accuracy_stored": acc, "model": run, "run_dir": f"/data/x/{run}",
            "checkpoint_sha256": f"ckpt{run[-1]}"}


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
    jets, k3 = _read(DATA / "large_pairs/jets.json"), (1, 2, 3)
    _write(d / SS.BIG_JETS, {**jets, "networks": {f"{f}__mtx-mpmcfm-s{k}": f"ckpt{k}" for f in ("frozen", "ft") for k in k3}})
    big = lambda n: {"runs": 3, "passing": [n // (100 * k) for k in k3], "rejection": [n / (n // (100 * k)) for k in k3],    # noqa: E731
                     "mean": 200.0, "sd": 100.0, "test": 5.0}
    sup, doc = _read(DATA / "large_pairs/rejection.json"), {}
    for p, j in jets.items():
        doc[p] = {}
        for r in ("attentive", "fine-tuned"):
            sets = {**{k: sup[p][r]["0.9"]["sets"][k] for k in ("17", "188")}, "ssl": big(j["background"])}
            ratios = {f"{a}/{b}": {"ratio": sets[a]["mean"] / sets[b]["mean"], "sd_of_means": 0.3, "test": 0.4,
                                   "difference": sets[a]["mean"] - sets[b]["mean"], "test_difference": 20.0}
                      for a, b in (("ssl", "17"), ("188", "ssl"))}
            doc[p][r] = {"0.9": {"sets": sets, "ratios": ratios}}
    _write(d / SS.BIG, doc)
    acc = {"pooled": lambda k: round(0.299 + 0.002 * k, 6), "attn": lambda k: 0.42 + 0.01 * k, "ft": lambda k: 0.35 + 0.01 * k}
    for f, ref in SS.BOOTS.items():
        rec = lambda k: {"r90": {"value": 80.0 + 10 * k}} if f == SS.BOOT_PAIRS else {      # noqa: E731
            "accuracy": {"value": acc[f.split("_")[0]](k)}}
        _write(d / SS.BOOT / f, {"jets_sha256": _read(DATA / ref)["jets_sha256"], "models": {m: rec(int(m[-1])) for m in RUNS}})


def _refs(d: pathlib.Path) -> pathlib.Path:
    """The supervised files the check compares with, copied from the pulled data."""
    for rel in {*SS.BOOTS.values(), f"{SS.ATTN}/mtx-l188-s1.json", "budget/fixed_metrics.json", CURVE_REF, "large_pairs/jets.json",
                "large_pairs/rejection.json", *(f"xbx_v5/{s}/mtx-l188-s1.json" for s in SS.SIGNALS)}:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / rel, d / rel)
    return d


def _attempts(start="2026-12-28T00:00:00Z") -> dict:
    return {"root": "/data/x", "cells": {f"ssl/leg_jc2b/mpmcfm-s{k}/N1000000/s1": [
        {"start": start, "end": "2026-12-28T03:00:00Z", "end_kind": "done", "gpu": "NVIDIA GeForce RTX 3090", "init": f"mpmcfm-s{k}",
         "pod": f"p{k}", "node": f"n{k}"}] for k in (1, 2, 3)}}


def _all(d: pathlib.Path) -> pathlib.Path:
    _refs(d)
    for m in RUNS:      # 400 hours a run
        _write(d / f"compute/{m}.json", {"run": m, "epochs": [{"device": "Tesla V100-SXM2-32GB", "train_seconds": 17000.0, "val_seconds": 1000.0}] * 80})
    _write(d / "budget" / SS.ATTEMPTS, _attempts())
    for m in RUNS:
        _run_products(d, m)
    _shared(d)
    return d


# ------------------------------------------------------------------ the gate
def test_the_model_is_shown():
    """Row naming and placement are the user's (28 Dec: it is part of the paper)."""
    assert SS.SHOW is True and SS.SSL_LABEL == "self-supervised" and SS.ssl_runs(ROOT) == RUNS


def test_the_gate_takes_all_three_runs_and_the_switch(tmp_path, monkeypatch):
    d = _all(tmp_path)
    monkeypatch.setattr(SS, "SHOW", False)
    assert SS.shown(ROOT, d) == [] and SS.status(ROOT, d) is None       # everything pulled, switch off
    monkeypatch.setattr(SS, "SHOW", True)
    assert SS.shown(ROOT, d) == RUNS and SS.status(ROOT, d) is None
    for p in SS.products(d, RUNS[2]):
        p.unlink()
    with pytest.raises(SystemExit, match=f"pulled without.*{RUNS[2]}"):         # two of three runs
        SS.shown(ROOT, d)
    for p in (p for m in RUNS[:2] for p in SS.products(d, m)):
        p.unlink()
    assert SS.shown(ROOT, d) == [] and all(m in SS.status(ROOT, d) for m in RUNS)      # none yet


def test_the_gpu_hours_of_the_model(got, tmp_path, monkeypatch):
    """Three runs of 80 epochs of 5 hours and three attempts of 3 hours; the supervised totals do not read them."""
    d = _all(tmp_path)
    assert SS.gpu_hours(got["R"], d, RUNS) == {"VSslPreGpuHours": "1{,}200", "VSslFtGpuHours": "9",
                                                    "VSslGpuTypes": "V100", "VSslFtGpuTypes": "RTX 3090"}
    for doc in (_attempts(start=None), {"root": "", "cells": {}}):
        _write(d / "budget" / SS.ATTEMPTS, doc)
        with pytest.raises(SystemExit, match="attempts"):
            SS.gpu_hours(got["R"], d, RUNS)
    monkeypatch.setattr(SS, "SHOW", True)
    (d / f"compute/{RUNS[1]}.json").unlink()
    with pytest.raises(SystemExit, match=f"pulled without.*compute/{RUNS[1]}"):
        SS.shown(ROOT, d)


def _edit(rel, f):
    def go(d):
        doc = _read(d / rel)
        f(doc)
        _write(d / rel, doc)
    return go


def _mean(doc):
    return doc["cells"]["best70"]["jc2bal"]["1000000"]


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
    "a stored attentive accuracy not its bootstrap's": (_edit(f"{SS.ATTN}/{RUNS[0]}.json", lambda x: x.update(
        test_accuracy=0.4302, test_accuracy_stored=0.4302)), "accuracy"),
    "an attentive probe without its stored accuracy": (_edit(f"{SS.ATTN}/{RUNS[0]}.json", lambda x: x.pop("test_accuracy_stored")), "accuracy"),
    "a mean-token fit without its stored accuracy": (_edit(f"{SS.SSL_POOLED}/{RUNS[0]}.json", lambda x: _mean(x).pop("accuracy_stored")),
                                                     "accuracy"),
    "a resonance fit of another epoch": (_edit(f"{SS.XBX}/xbs/{RUNS[1]}.json", lambda x: x.update(checkpoint_sha256="0")), "checkpoint"),
    "an untrained resonance fit": (_edit(f"{SS.XBX}/xbb/{RUNS[0]}.json", lambda x: x.update(checkpoint="init")), "checkpoint"),
    "fine-tuning from another run": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["init_checkpoint"].update(
        run_dir="/data/x/mtx-mpmcfm-s2")), "start"),
    "fine-tuning from another epoch": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["init_checkpoint"].update(sha256="0")), "start"),
    "fine-tuning with another head rate": (_edit(SS.SSL_FT, lambda x: x["cells"][FT1]["recipe"].update(head_lr_mult="1")),
                                           "head rate"),
    "the large-sample rejections missing": (lambda d: (d / SS.BIG).unlink(), "pulled without"),
    "rejections on other jets": (_edit(SS.BIG_JETS, lambda x: x["bb_vs_cc"].update(rows_sha256="0")), "bb_vs_cc"),
    "rejections of another checkpoint": (_edit(SS.BIG_JETS, lambda x: x["networks"].update({f"frozen__{RUNS[1]}": "0"})),
                                         "attentive probe's checkpoint"),
    "rejections without a fine-tuned run": (_edit(SS.BIG_JETS, lambda x: x["networks"].pop(f"ft__{RUNS[2]}")), "networks"),
    "rejections of two runs": (_edit(SS.BIG, lambda x: x["bb_vs_cc"]["attentive"]["0.9"]["sets"]["ssl"].update(runs=2)),
                               "2 runs"),
    "rejections beside other 17-class runs": (_edit(SS.BIG, lambda x: x["bb_vs_cc"]["fine-tuned"]["0.9"]["sets"]["17"].update(
        passing=[1, 2, 3])), "the 17-class runs pass"),
    "a rejection difference of other sets": (_edit(SS.BIG, lambda x: x["qcd_b_vs_light"]["attentive"]["0.9"]["ratios"][
        "188/ssl"].update(difference=1.0)), "188/ssl: difference"),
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


# each probe's file, where it holds its own accuracy, and the bootstrap that reads its float16 scores
PROBES = {"attentive": (SS.ATTN, lambda x: x, "test_accuracy"), "mean token": (SS.SSL_POOLED, _mean, "accuracy")}


@pytest.mark.parametrize("probe", PROBES)
@pytest.mark.parametrize("sign", (1, -1))
def test_a_probe_may_differ_from_its_float16_scores_by_ties_alone(probe, sign, tmp_path, monkeypatch):
    folder, cell, key = PROBES[probe]
    monkeypatch.setattr(SS, "SHOW", True)
    d = _all(tmp_path)
    assert SS.TIES == pytest.approx(2e-4)
    was = cell(_read(d / folder / f"{RUNS[0]}.json"))[key]
    _edit(f"{folder}/{RUNS[0]}.json", lambda x: cell(x).update({key: was + sign * 1e-4}))(d)
    assert SS.shown(ROOT, d) == RUNS
    _edit(f"{folder}/{RUNS[0]}.json", lambda x: cell(x).update({key: was + sign * 3e-4}))(d)
    with pytest.raises(SystemExit, match="its stored scores'"):
        SS.shown(ROOT, d)


def test_only_the_self_supervised_runs_need_the_stored_accuracy():
    """The label sets' files were written without it, and the tables and read-outs of the paper take them as they are."""
    for p in (DATA / SS.ATTN).glob("mtx-l188-s*.json"):
        assert "test_accuracy_stored" not in _read(p)
    for f in (ROOT / "experiments/FIGS").glob("*.py"):
        assert f.name in ("v2_ssl.py", "ssl_test_numbers.py") or "accuracy_stored" not in f.read_text(), f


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
    """Every read of the self-supervised model's data from a folder with all its products beside the label sets' own
    attentive probes, which the paper prints whatever the switch."""
    d = _all(tmp_path)
    runs = got["R"]._pooled(got["summary"][4])
    for m in [m for a in V.NESTED + (V.RAND,) for m in runs[a]] + list(got["R"].INIT_BN_MODELS):
        for rel in (SS.ATTN, SS.CURVES[1]):
            if (DATA / rel / f"{m}.json").exists():
                shutil.copy(DATA / rel / f"{m}.json", d / rel)
    here = lambda f: lambda *a: f(*(d if isinstance(x, pathlib.Path) and x == DATA else x for x in a))     # noqa: E731
    for mod, names in ((SS, ("shown", "status", "pooled_accuracy", "attn_accuracy", "ssl_ft", "resonance", "bb_rej90",
                       "big_rejection")),
                       (V38, ("e2more",))):
        for n in names:
            monkeypatch.setattr(mod, n, here(getattr(mod, n)))
    monkeypatch.setattr(got["R"], "_rate_builder", lambda: B)
    return d


def test_a_closed_gate_changes_no_table_and_no_macro(got, before, pulled, monkeypatch):
    monkeypatch.setattr(SS, "SHOW", False)
    assert _tables(got) == before                      # every product pulled, switch off
    monkeypatch.setattr(SS, "SHOW", True)
    for p in (p for m in RUNS for p in SS.products(pulled, m)):
        p.unlink()
    assert _tables(got) == before                      # switch on, no run in yet


def _row(tex: str, label: str, after: str = "") -> list:
    """The cells of the first row `label` below the text `after`."""
    ln = next(x for x in tex[tex.index(after):].splitlines() if x.startswith(label + " & "))
    return [c.strip() for c in ln.removesuffix(r" \\").split(" & ")[1:]]


def test_an_open_gate_prints_mean_sd_and_dashes(got, before, pulled, monkeypatch):
    monkeypatch.setattr(SS, "SHOW", True)
    now, L = _tables(got), SS.SSL_LABEL
    # Table 1: three runs on top of the paper's
    assert _row(now["table1.tex"], r"\quad " + L) == [r"\multicolumn{5}{c}{no labels}", "3"]
    total = lambda t: int(_row(t["table1.tex"], "Total")[-1])      # noqa: E731
    assert total(now) == total(before) + 3
    # Table 2: fine-tuned alone, every column; no row among the class token's linear probes (audit 21 Dec, 1e M1). Table C3
    # has its mean-token probe beside the label sets'
    t2, was = (t["table2.tex"].split(r"\begin{tabular}")[1] for t in (now, before))      # the caption says why
    assert L not in t2.split(rf"\textit{{{V.FT_BLOCK}}}")[0] and "ttentive" not in t2
    assert [ln for ln in t2.splitlines() if not ln.startswith(L + " & ")] == was.splitlines()
    ssl3 = VR.ssl_values(got["R"], pulled, RUNS)
    assert {w: (round(sum(v) / 3, 6), len(v)) for w, v in ssl3.items()} == {"Pool": (30.3, 3), "Attn": (44.0, 3), "Ft": (37.0, 3)}
    runs = got["R"]._pooled(got["summary"][4])
    c3 = VR.macros(got["R"], DATA, runs, {}, RUNS)[2]
    assert _row(c3, L) == ["--", "--", f"30.30{PM}0.20", f"44.00{PM}1.00", f"37.00{PM}1.00"] and c3.count(f"{L} & ") == 2      # JetClass-II, JetClass
    assert L not in VR.macros(got["R"], DATA, runs, {})[2]
    ft = _row(t2, L, rf"\textit{{{V.FT_BLOCK}}}")
    assert [float(c.split(PM)[0]) for c in ft] == [37.0, 37.0, 37.0, 102.0, 37.0, 102.0]
    assert all(float(c.split(PM)[1]) == 1.0 for c in ft)
    # the resonance table: a row only beside the label sets' of the same read-out (their mean-token fits)
    res, old = now["table_resonance.tex"], before["table_resonance.tex"]
    mean = r"\textit{Linear probe on the mean particle token}"
    assert mean in old and L not in old
    assert [ln for ln in res.splitlines() if not ln.startswith(L + " & ")] == old.splitlines()
    assert _row(res, L, mean) == [f"52.00{PM}1.00"] * 2 and res.count(f"{L} & ") == 1
    # the size table: one more column in both blocks
    heads = [ln for ln in now["table_size.tex"].splitlines() if ln.startswith("Labeled jets")]
    assert len(heads) == 2 and all(L in h.split(" & ") for h in heads)
    # the macros: the model's own (and the attentive probe's) on top, every other one unchanged
    lines = {k: t["numbers.tex"].splitlines() for k, t in (("old", before), ("new", now))}
    extra = [ln for ln in lines["new"] if ln not in set(lines["old"])]
    assert [ln for ln in lines["new"] if ln not in set(extra)] == lines["old"]
    assert extra and all("Ssl}" in ln or "Attn" in ln for ln in extra)
    for w in ("Lp", "Attn", "Ft"):
        assert rf"\newcommand{{\VEffOne{w}BbSsl}}{{80.0{PM}10.0}}" in extra


def test_the_rejection_table_has_the_model_where_it_has_a_readout(tmp_path):
    d = _all(tmp_path)
    out, tex = VR.big_pairs(d, RUNS), VR.big_table(d, RUNS)
    assert _row(tex, r"\VSslName{}") == ["--", f"200{PM}100", f"200{PM}100"] * 2
    assert {k for k in out if k.endswith("Ssl")} == {f"VBig{w}{p}Ssl" for w in ("Attn", "Ft") for p in ("Bb", "Qb")}
    assert out.items() >= VR.big_pairs(d).items() and "VSslName" not in VR.big_table(d)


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


# ------------------------------------------------------------------ the case and its macros
def test_the_case_follows_from_the_two_differences():
    c = lambda a, b: SS.case((a, 1.0), (b, 1.0))      # noqa: E731
    assert [c(-3.1, -9), c(-3, -9), c(3, -5), c(3.1, -3.1), c(3.1, -3.0), c(9, 3)] == [
        "below", "level", "level", "above", "full", "full"]
    with pytest.raises(SystemExit, match="above the 188-class model"):      # no sentence says so
        c(9, 3.1)


def test_the_case_of_the_large_sample_rejection(tmp_path):
    """Planted rejections of the self-supervised model: 17 classes at 100 +- 6, 188 at 1000 +- 60, test terms of 8, so the
    difference is resolved from three times root(sd^2 + 6^2 + 8^2) below or above 17 classes."""
    def put(attn, ft):
        doc = {SS.BB: {}}
        for readout, (mean, sd) in (("attentive", attn), ("fine-tuned", ft)):
            sets = {"17": {"mean": 100.0, "sd": 6.0}, "188": {"mean": 1000.0, "sd": 60.0}, "ssl": {"mean": mean, "sd": sd}}
            doc[SS.BB][readout] = {"0.9": {"sets": sets, "ratios": {
                "ssl/17": {"ratio": mean / 100, "sd_of_means": 0.3, "test": 0.4, "test_difference": 8.0},
                "188/ssl": {"ratio": 1000 / mean, "sd_of_means": 0.03, "test": 0.04, "test_difference": 8.0}}}}
        _write(tmp_path / SS.BIG, doc)
        got = SS.big_compare(tmp_path)
        return got, [SS.case(got[w]["Coarse"][:2], got[w]["Full"][:2]) for w in ("Attn", "Ft")]

    got, cases = put((131.0, 0.0), (129.0, 0.0))                       # 3 x 10 = 30 above 17 classes
    assert cases == ["above", "level"]
    assert got["Attn"]["Coarse"] == pytest.approx((31.0, 10.0, 1.31, 0.5)) and got["Attn"]["Full"][0] == -869.0
    assert put((69.0, 0.0), (71.0, 0.0))[1] == ["below", "level"]
    assert put((131.0, 5.0), (900.0, 0.0))[1] == ["level", "full"]      # the runs' own spread counts
    assert put((800.0, 0.0), (1150.0, 0.0))[1] == ["above", "full"]    # 150 above 188 classes, 3 x 60.5 = 182
    with pytest.raises(SystemExit, match="above the 188-class model"):
        put((800.0, 0.0), (1200.0, 0.0))


def test_the_text_on_charm_stops_the_build_when_it_fails(tmp_path):
    def put(pair, readout, mean, mark=""):
        doc = {"note": mark}
        for p, means in ((SS.BB, {"attentive": (44.0, 243.0), "fine-tuned": (200.0, 357.0)}),
                         ("qcd_b_vs_light", {"attentive": (214.0, 273.0), "fine-tuned": (321.0, 299.0)})):
            doc[p] = {}
            for r, (m, c) in means.items():
                m = mean if (p, r) == (pair, readout) else m
                s = 39.0 if p != SS.BB else 16.0 if r == "fine-tuned" else 5.6
                doc[p][r] = {"0.9": {"sets": {"ssl": {"mean": m, "sd": s, "test": 9.0}, "17": {"mean": c, "sd": 11.0, "test": 19.0}},
                                     "ratios": {"ssl/17": {"ratio": m / c, "sd_of_means": 0.03, "test": 0.02, "test_difference": 14.0}}}}
        _write(tmp_path / SS.BIG, doc)
        return SS.big_text(tmp_path)

    _write(tmp_path / "large_pairs/rejection.json", {p: {"fine-tuned": {"0.9": {"sets": {"scratch": {"mean": m, "sd": 3.0, "test": 6.0}}}}}
                                                     for p, m in ((SS.BB, 135.0), ("qcd_b_vs_light", 309.0))})
    assert put(None, None, 0)["VSslBigMoreFtBb"].startswith("1.8") and put(None, None, 0)["VSslBigMoreAttnBb"].startswith("5.5")
    for bad in ((SS.BB, "fine-tuned", 150.0), (SS.BB, "fine-tuned", 340.0), ("qcd_b_vs_light", "fine-tuned", 700.0), (SS.BB, "attentive", 230.0)):
        with pytest.raises(SystemExit, match="section 4.6"):
            put(*bad)
        put(*bad, mark=SS.TEST_MARK)


@pytest.fixture(scope="module")
def tests_data(tmp_path_factory):
    """A copy of the pulled data for ssl_test_numbers.write; the products it writes are written again by each case."""
    d = tmp_path_factory.mktemp("v2data") / "v2"
    shutil.copytree(DATA, d)
    return d


@pytest.mark.parametrize("arg", [*SS.CASES, "above,below", "level,above,below,full"])
def test_the_test_numbers_give_the_case_asked_for(arg, got, tests_data, monkeypatch):
    if any(p.exists() for m in RUNS for p in SS.products(DATA, m)):
        pytest.skip("the real products are in")
    want = TN.cases(arg)
    TN.write(tests_data, got, want, B)
    monkeypatch.setattr(got["R"], "_rate_builder", lambda: B)
    monkeypatch.setattr(SS, "SHOW", True)
    with pytest.raises(SystemExit, match="does not say so"):
        SS.shown(ROOT, tests_data)                      # not in a paper without the words
    SS.check(tests_data, RUNS)
    runs = got["R"]._pooled(got["summary"][4])
    out, lines = SS.case_macros(got["R"], tests_data, got["summary"][3], runs, RUNS)
    assert {(w, q): out[f"VSslCase{'' if w == 'Attn' else 'Ft'}{q}"] for w, q in want} == want, lines
    assert (out["VSslCaseBigBb"], out["VSslCaseFtBigBb"]) == (want["Attn", "Bb"], want["Ft", "Bb"]), lines
    more = {out.pop(f"VSslBigMore{w}Bb") for w in ("Attn", "Ft")}
    assert all(re.fullmatch(r"\d+\.\d\\,\$\\pm\$\\,\d+\.\d", x) for x in more)
    big = {f"VSslBigRatio{w}Bb{n}" for w in ("Attn", "Ft") for n in ("Full", "Coarse")}
    assert all(re.fullmatch(r"(0\.\d\d|\d+\.\d)\\,\$\\pm\$\\,(0\.\d\d|\d+\.\d)", out[k]) and not re.search(r"0\.0+$", out[k]) for k in big)
    assert (float(out["VSslBigRatioAttnBbCoarse"].split("\\")[0]) < 1) == (want["Attn", "Bb"] == "below")
    same = {q: "yes" if want["Attn", q] == want["Ft", q] else "no" for q in ("Acc", "Bb")}
    same["BigBb"] = same["Bb"]
    assert {q: out[f"VSslFtSame{q}"] for q in same} == same
    assert set(out) == big | {f"VSslCase{f}{q}" for f in ("", "Ft") for q in ("Acc", "Bb", "BigBb")} | {
        "VSslFtSameAcc", "VSslFtSameBb", "VSslFtSameBigBb"} | {
        "VSslAccAttn", "VSslAccFt", "VSslEffAttnBb", "VSslEffFtBb", "VSslPreGpuHours", "VSslFtGpuHours",
        "VSslGpuTypes", "VSslFtGpuTypes"} | {
        f"VSslGap{w}{q}{n}Raw" for w in ("Attn", "Ft") for q in ("Acc", "Bb") for n in ("Full", "Coarse")}
    assert all(k.isalpha() for k in out)
    # the differences are this model less the label set, paired by run number; without the efficiency's bootstrap the
    # analytic terms take its place and are the larger
    boot = SS.compare(got["R"], tests_data, got["summary"][3], runs, RUNS)
    (tests_data / SS.EFF_BOOT).unlink()
    analytic = SS.compare(got["R"], tests_data, got["summary"][3], runs, RUNS)
    for k, v in boot.items():
        assert v["Coarse"][:2] == analytic[k]["Coarse"][:2]
        assert (analytic[k]["Coarse"][2] > v["Coarse"][2]) == (k[1] == "Bb")
    acc = SS.attn_accuracy(tests_data)
    d = [100 * (acc[a] - acc[b]) for a, b in zip(RUNS, runs["R16_Q1"])]
    assert boot["Attn", "Acc"]["Coarse"][0] == pytest.approx(sum(d) / 3)
    # a bootstrap of other runs or values stops; the attentive probe's reads float16 scores and may be off by ACC_TOL points
    compare = lambda: SS.compare(got["R"], tests_data, got["summary"][3], runs, RUNS)      # noqa: E731
    for w, off, stops in (("attn", 0.015, False), ("attn", 0.025, True), ("ft", 0.015, True)):
        for sign in (1, -1):
            f = tests_data / SS.BOOT / f"{w}_jc2bal_N1000000.json"
            text = f.read_text()
            doc = json.loads(text)
            doc["diffs"]["ssl-17"]["accuracy"]["delta"] += sign * off / 100
            _write(f, doc)
            if stops:
                with pytest.raises(SystemExit, match="the read-outs'"):
                    compare()
            else:
                compare()
            f.write_text(text)


def test_the_test_numbers_stay_in_the_render_pod(tmp_path, monkeypatch):
    done = subprocess.run([sys.executable, str(ROOT / "experiments/FIGS/ssl_test_numbers.py"), "level"], capture_output=True,
                          text=True, env={k: v for k, v in os.environ.items() if k != TN.POD_ENV})
    assert done.returncode and "only by the render job" in done.stderr
    TN.no_real_product(tmp_path)
    _write(tmp_path / SS.products(tmp_path, RUNS[1])[2].relative_to(tmp_path), {})
    with pytest.raises(SystemExit, match="there already"):
        TN.no_real_product(tmp_path)
    for bad in ("", "low", "level,above,full"):
        with pytest.raises(SystemExit):
            TN.cases(bad)
    # nothing it writes is committed, and the committed paper does not print the words
    files = subprocess.run(["git", "ls-files", "experiments/FIGS/data/v2"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    assert len(files) > 1000
    assert not [f for f in files if TN.MARK.encode() in (ROOT / f).read_bytes()]
    assert TN.MARK not in (ROOT / SS.CHECKPOINT).read_text()


def test_the_patched_clone_says_test_numbers_on_every_page(tmp_path, monkeypatch):
    for f in ("experiments/FIGS/v2_ssl.py", "scripts/build_ft_budget_jobs.py", "configs/arms/v2_ssl_runs.txt", SS.CHECKPOINT):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    TN.patch(tmp_path)
    pre = (tmp_path / SS.CHECKPOINT).read_text().split(r"\begin{document}")[0]
    assert r"\AddToHook{shipout/foreground}" in pre and "TEST NUMBERS" in pre
    assert "\nSHOW = True\n" in (tmp_path / "experiments/FIGS/v2_ssl.py").read_text()
    b = _load("patched_builder", tmp_path / "scripts/build_ft_budget_jobs.py")
    assert b.ssl_row_cells(with_search=True)


def test_the_render_job_names_every_test_file(tmp_path, monkeypatch, capsys):
    R = _load("build_render_job_tn", "scripts/build_render_job.py")
    monkeypatch.setattr(R, "OUT_DIR", tmp_path)
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="a" * 40 + " origin/main"))
    run = lambda *a: (monkeypatch.setattr(sys, "argv", ["x", *a]), R.main())      # noqa: E731
    run("--checkpoint", "--storage-line", "90", "--ssl-test-numbers", "above,below")
    text = next(tmp_path.glob("*test-above-below*.yaml")).read_text()
    assert "/render/${COMMIT:0:7}-checkpoint-TEST-above-below" in text and "name: render-checkpoint-test-above-below-" in text
    assert text.index("trap named_test EXIT") < text.index("ssl_test_numbers.py above,below") < text.index("mlst_v2_tables.py >")
    with pytest.raises(SystemExit):
        run("--v2figs", "--ssl-test-numbers", "level")
    run("--checkpoint", "--storage-line", "90")
    assert "TEST" not in next(tmp_path.glob("job-render-checkpoint-aaaaaaa*.yaml")).read_text()


# ------------------------------------------------------------------ figures 2 and 4
def test_figures_2_and_4_draw_the_model_where_it_has_a_read_out(got, tests_data, monkeypatch):
    """One row more in Fig. 2, in every panel, with a marker under the attentive probe and after fine-tuning alone; one curve
    more in both panels of Fig. 4 with its difference below; the same panels without it while the switch is off."""
    sys.path.insert(0, str(ROOT / "experiments/FIGS/figstyle"))
    import v2_main as F
    if any(p.exists() for m in RUNS for p in SS.products(DATA, m)):
        pytest.skip("the real products are in")
    TN.write(tests_data, got, TN.cases("level"), B)
    caught = {}
    monkeypatch.setattr(F.S, "save", lambda fig, path: caught.__setitem__(path, fig))
    monkeypatch.setattr(F, "built_macros", dict)
    assert SS.large_pairs(tests_data, RUNS) == []

    def draw():
        with F.names():
            F.v2_style()
            F.draw_fig2_rankings("fig2")
            F.draw_fig4_finetune("fig4")
        return caught.pop("fig2"), caught.pop("fig4")

    marks = lambda ax: [ln for ln in ax.lines if len(ln.get_xdata()) == 1 and ln.get_marker() == F.SSL_MARKER]     # noqa: E731
    curves = lambda fig: [len([ln for ln in ax.lines if ln.get_color() == F.V2_SERIES_SSL]) for ax in fig.axes]     # noqa: E731
    two, four = draw()
    assert not [m for ax in two.axes for m in marks(ax)] and curves(four) == [0] * 4
    lower = lambda fig: [ax.get_ylabel().split("\n")[0] for ax in fig.axes if "188 classes" in ax.get_ylabel()]     # noqa: E731
    assert lower(four) == ["Model minus"] * 2
    height = two.get_figheight()
    monkeypatch.setattr(F, "ssl_runs", lambda: RUNS)
    monkeypatch.setattr(got["R"], "_rate_builder", lambda: B)
    monkeypatch.setattr(F.M, "_rate_builder", lambda: B)
    monkeypatch.setattr(F.C.P, "DATA", tests_data)
    two, four = draw()
    panels = [ax for ax in two.axes if ax.get_title()[:1] == "("]
    assert len(panels) == 9 and [len(marks(ax)) for ax in panels] == [0] * 3 + [1] * 6
    assert all(ax.get_yticklabels()[-1].get_text() == SS.SSL_LABEL for ax in panels[3::3])
    assert [m.get_markerfacecolor() == "white" for ax in panels[3:] for m in marks(ax)] == [True] * 3 + [False] * 3
    assert two.get_figheight() > height
    assert lower(four) == ["Model minus"] * 2
    assert curves(four) == [1] * 4 and SS.SSL_LABEL in [t.get_text() for t in four.legends[0].get_texts()]
    assert F.SSL_MARKER not in {F.CURVE_MARKERS[n] for n in F.NETS} | {"X"} and F.V2_SERIES_SSL not in F.V2_SERIES.values()

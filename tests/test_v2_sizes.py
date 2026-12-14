"""The half-decade fine-tuning sizes in the tables and the text (experiments/FIGS/v2_sizes.py; user 2026-12-13 18:40,
item 6): final from a complete read-out, FATAL when a cell is missing, placeholders in a draft."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))
import v2_sizes as SZ  # noqa: E402
import mlst_v2_tables as V  # noqa: E402
import make_tables as MT  # noqa: E402

NETS = ("L188", "L162", "R42_Q1", "R16_Q1")
DROP = {"L188": 0.0, "L162": -0.1, "R42_Q1": -1.0, "R16_Q1": -4.0}     # points below 188 classes


def _acc(net: str, n: int, seed: int) -> float:
    """A synthetic accuracy: rising with n, 17 classes furthest below 188, the gap shrinking with n, a seed spread."""
    return 0.40 + 0.01 * np.log10(n) + DROP[net] / 100 * 3 / np.log10(n) + 0.0005 * seed * (1 + 0.1 * DROP[net])


class FakeR:
    SCRATCH = "scratch-v2"

    @staticmethod
    def _ft_rec(per, key, model, n):
        recs = per[key].get(model[len("mtx-"):], {}).get(n)
        return recs[0] if recs else None


def _kept(B):
    """per and runs of the build at the kept sizes."""
    per, runs = {}, {}
    for net, arm in (("L188", "l188"), ("L162", "l162"), ("R42_Q1", "r42q1"), ("R16_Q1", "r16q1")):
        runs[net] = [f"mtx-{arm}-s{s}" for s in (1, 2, 3)]
        for key in ("jc2", "jc1"):
            for s in (1, 2, 3):
                per.setdefault(key, {}).setdefault(f"{arm}-s{s}", {}).update(
                    {n: [{"accuracy": _acc(net, n, s), "n_jets": 900_000}] for n in B.SIZES_KEPT})
    for key in ("jc2", "jc1"):
        per[key]["scratch-v2"] = {n: [{"accuracy": 0.3, "n_jets": 900_000}] * 3 for n in B.SIZES_KEPT}
    return per, runs


def _unsettle(B):
    """No new row settled, whatever the live rate tables hold (B is a fresh copy of the builder)."""
    for t in ("jc2b", "jc1"):
        for n in B.SIZES_NEW[t]:
            B.SIZES_ROW_RATE.pop((t, n), None); B.SIZES_ROW_RATE_SCRATCH.pop((t, n), None)


def _readout(tmp_path, monkeypatch, drop: int = 0, settle: bool = True):
    """Every new row settled at 1e-3 and every cell of sizes_row_cells(with_search=True) read (a synthetic read-out with
    each cell's recipe), less the last drop cells; settle=False: no new row settled."""
    B = SZ.builder()
    if not settle:
        _unsettle(B)
    else:
        for t in ("jc2b", "jc1"):
            for n in B.SIZES_NEW[t]:
                B.SIZES_ROW_RATE[(t, n)], B.SIZES_ROW_RATE_SCRATCH[(t, n)] = "1e-3", "3e-3"
    cells = B.sizes_row_cells(with_search=True)
    docs = {}
    for c in cells[:len(cells) - drop]:
        root, key = c["out"].removeprefix(SZ.FT_ROOT).split("/", 1)
        net = "L188" if not c["init"] else next((v for k, v in SZ.NETS.items() if c["init"].startswith(k + "-")), "L162")
        acc = 0.25 if not c["init"] else _acc(net, c["n"], c["s"] if not c["init"] else int(c["init"][-1]))
        docs.setdefault(root, {})[key] = {
            "accuracy": acc, "n_jets": 900_000,
            "recipe": {"lr": c["lr"], "max_epochs": str(c["epochs"]), "steps_per_epoch": str(c["spe"] // B.BATCH),
                       "subset": f"/data/finetune/x/train_N{c['n']}_s1.parquet"}}
    for name, root in (("sizes_metrics.json", "sizes"), ("sizes_search_metrics.json", "sizes_search")):
        (tmp_path / name).write_text(json.dumps({"root": f"/data/results/ft_v2/{root}", "missing": [],
                                                 "cells": docs.get(root, {})}))
    monkeypatch.setattr(SZ, "SIZES_METRICS", tmp_path / "sizes_metrics.json")
    monkeypatch.setattr(SZ, "SIZES_SEARCH_METRICS", tmp_path / "sizes_search_metrics.json")
    return B, cells, docs


def test_a_complete_readout_is_final_with_every_cell_and_the_text_numbers(tmp_path, monkeypatch):
    monkeypatch.delenv(SZ.PREVIEW_ENV, raising=False)
    B, cells, _ = _readout(tmp_path, monkeypatch)
    per, runs = _kept(B)
    S = SZ.Sizes(FakeR, per, runs, B)
    assert S.final
    for t in ("jc2b", "jc1"):
        assert S.sizes(t) == sorted({*B.SIZES_KEPT, *B.SIZES_NEW[t]}) and 100_000 in S.sizes(t)
        for n in S.sizes(t):
            for net in NETS:
                assert sorted(S.column(t, n)(net)) == pytest.approx(sorted(_acc(net, n, s) for s in (1, 2, 3)))
            assert len(S.column(t, n)(SZ.SCRATCH)) == 3
        body, missing = V.value_table([(f"accuracy {n}", S.column(t, n)) for n in S.sizes(t)],
                                      [(n, n, 3) for n in NETS] + [None, (SZ.SCRATCH, SZ.SCRATCH, 3)], SZ.DRAFT_CELL)
        assert not missing and SZ.DRAFT_CELL not in "\n".join(body)
    tex, lines = SZ.macros(S)
    d = [100 * (_acc("R16_Q1", 1_000, s) - _acc("L188", 1_000, s)) for s in (1, 2, 3)]
    assert rf"\newcommand{{\VSzJcTwoCoarseFullSmallest}}{{{MT.fmt_pm(np.mean(d), np.std(d, ddof=1))}}}" in tex
    assert r"\newcommand{\VSzSmallestN}{\ensuremath{10^{3}}}" in tex
    assert r"\newcommand{\VSzLargestNewN}{\ensuremath{3\times10^{5}}}" in tex
    assert r"\newcommand{\VSzNSmallerWord}{six}" in tex and SZ.DRAFT_MACRO not in tex
    assert not [ln for ln in lines if "FAILS" in ln or "UNTESTED" in ln]


def test_one_cell_not_read_stops_the_build_outside_a_draft(tmp_path, monkeypatch):
    monkeypatch.delenv(SZ.PREVIEW_ENV, raising=False)
    B, *_ = _readout(tmp_path, monkeypatch, drop=1)
    with pytest.raises(SystemExit, match="FATAL: fine-tuning sizes incomplete.*1 cells not read"):
        SZ.Sizes(FakeR, *_kept(B), B)


def test_rows_not_settled_stop_the_build_and_the_rate_table(tmp_path, monkeypatch):
    monkeypatch.delenv(SZ.PREVIEW_ENV, raising=False)
    B, *_ = _readout(tmp_path, monkeypatch, settle=False)
    with pytest.raises(SystemExit, match="FATAL: fine-tuning sizes incomplete"):
        SZ.Sizes(FakeR, *_kept(B), B)
    monkeypatch.setattr(SZ, "builder", lambda: B)
    with pytest.raises(SystemExit, match="FATAL: tab:rates"):
        V.table_rates()


def test_a_draft_prints_placeholders_and_never_a_single_seed(tmp_path, monkeypatch):
    """A preview: only the search's seed-1 cells read at the new sizes; every new cell is DRAFT_CELL, the kept sizes
    print, the text's numbers are DRAFT_MACRO and their clauses untested, and the rate table marks unsettled rows."""
    monkeypatch.setenv(SZ.PREVIEW_ENV, "1")
    B, cells, docs = _readout(tmp_path, monkeypatch)
    (tmp_path / "sizes_metrics.json").write_text(json.dumps({"root": "/data/results/ft_v2/sizes", "missing": ["x"],
                                                             "cells": {}}))
    S = SZ.Sizes(FakeR, *_kept(B), B)
    assert not S.final
    t, n = "jc2b", 1_000
    assert len(S.column(t, n)("L188")) == 1
    body, missing = V.value_table([(f"accuracy {k}", S.column(t, k)) for k in S.sizes(t)],
                                  [(k, k, 3) for k in NETS], SZ.DRAFT_CELL)
    row = next(r for r in body if r.startswith("L188 &")).rstrip(" \\").split(" & ")
    assert [c == SZ.DRAFT_CELL for c in row[1:]] == [k not in B.SIZES_KEPT for k in S.sizes(t)]
    tex, lines = SZ.macros(S)
    assert rf"\newcommand{{\VSzJcTwoCoarseFullSmallest}}{{{SZ.DRAFT_MACRO}}}" in tex
    assert any("UNTESTED" in ln for ln in lines)
    B2 = SZ.builder()
    _unsettle(B2)
    monkeypatch.setattr(SZ, "builder", lambda: B2)
    tab = V.table_rates()
    jc2 = next(ln for ln in tab.splitlines() if ln.startswith("JetClass-II, pretrained")).rstrip(" \\").split(" & ")
    sizes = SZ.rate_sizes(B2, [k for k, _ in V.RATE_TASKS])
    assert [c == SZ.DRAFT_CELL for c in jc2[1:]] == [k in B2.SIZES_NEW["jc2b"] for k in sizes]


def test_a_cell_read_at_another_rate_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.delenv(SZ.PREVIEW_ENV, raising=False)
    B, cells, docs = _readout(tmp_path, monkeypatch)
    doc = json.loads((tmp_path / "sizes_metrics.json").read_text())
    doc["cells"][next(iter(doc["cells"]))]["recipe"]["lr"] = "3e-2"
    (tmp_path / "sizes_metrics.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="FATAL: .* read at"):
        SZ.Sizes(FakeR, *_kept(B), B)


def test_the_rate_table_reads_every_size_and_the_new_rates(tmp_path, monkeypatch):
    """Settled rows: JetClass-II and JetClass at 10^3 ... 10^6, the new rows' rates (10^5 included), the kept sizes'
    recorded rates; top and quark-gluon keep 10^3, 10^4, 10^5 and dashes elsewhere."""
    monkeypatch.delenv(SZ.PREVIEW_ENV, raising=False)
    B, *_ = _readout(tmp_path, monkeypatch)
    monkeypatch.setattr(SZ, "builder", lambda: B)
    tab = V.table_rates()
    sizes = SZ.rate_sizes(B, [k for k, _ in V.RATE_TASKS])
    assert sizes == [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    row = lambda name: next(ln for ln in tab.splitlines() if ln.startswith(name)).rstrip(" \\").split(" & ")[1:]  # noqa: E731
    pre, scr = row("JetClass, pretrained"), row("JetClass, from scratch")
    for n, a, b in zip(sizes, pre, scr):
        if n in B.SIZES_NEW["jc1"]:
            assert (a, b) == (r"$10^{-3}$", r"$3\times10^{-3}$")
        else:
            assert a == V._rate_tex(B.row_rate("jc1", n, "pre") or B.original_rate("jc1", "pre"))
    top = row("top tagging, pretrained")
    assert [c == "--" for c in top] == [n not in B.FIXED_SIZES["top"] for n in sizes]


def test_the_stated_schedule_is_the_builders():
    tex = SZ.schedule_macros(SZ.builder())
    assert tex == {"VSzStepsFloor": "3{,}000", "VSzStepsPerJet": "0.08", "VSzCheckDiv": "160", "VSzCheckMin": "25"}


def test_the_jetclass_ii_set_of_three_hundred_thousand_holds_293356_jets():
    """B6: the class-balanced set of 3 x 10^5 jets holds 293,356 (the census plan, the staged manifest of the sizes
    staged before, and the probes' n_train agree); from 10^5 up every set is short of its size."""
    jets = SZ.jc2_set_jets()
    assert jets[300_000] == 293_356 and jets[100_000] == 99_494 and jets[1_000_000] == 958_933
    assert [n for n in sorted(jets) if jets[n] < n] == [100_000, 300_000, 1_000_000]
    m = SZ.set_macros()
    assert m["VSzJcTwoShortJets"] == "293{,}356" and m["VSzJcTwoShortFromN"] == r"\ensuremath{10^{5}}"


def test_the_probe_clauses_pass_on_the_committed_probes():
    out, lines, bad = SZ.probe_macros()
    assert not bad and len(lines) == 9
    assert out["VPsSmallestN"] == r"\ensuremath{10^{2}}" and out["VPsLargestN"] == r"\ensuremath{10^{6}}"
    assert out["VPsFullTopN"] == r"\ensuremath{1.2\times10^{6}}" and out["VPsFullQgN"] == r"\ensuremath{1.6\times10^{6}}"
    assert float(out["VPsJcTwoCoarseMin"]) < float(out["VPsJcTwoCoarseMax"])

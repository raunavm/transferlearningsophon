"""The models with matching, whose results arrive one file at a time (experiments/FIGS/gen_third.py). In a copy of the repository,
without their files every place of the paper that belongs to them says "awaited", and with a complete set of made-up files every
one of these places holds a number. The made-up files are the results of the same label set without matching under the new names,
so each row of the models with matching must repeat the row above it. They exist in the temporary folder of this test only."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/FIGS"), str(ROOT / "experiments/FIGS/figstyle")]
import app_tables as AT  # noqa: E402
import gen_third as GEN  # noqa: E402
import mlst_v2_tables as T  # noqa: E402
import v2_main as MF  # noqa: E402
import v2_readouts as RO  # noqa: E402
import v2_sizes as SZ  # noqa: E402

PLAIN = {"L188_GEN": ("L188", "188"), "R16_Q1_GEN": ("R16_Q1", "17")}         # the same label set without matching
OWN = ("budget/gen_metrics.json", "large_pairs/rejection_gen.json")
PER_RUN = {f.rsplit("/", 1)[0] for f, _ in GEN.FILES.values()} | {"attn", "mass_meantoken", "xbx_v3/pooled/xbb", "xbx_v3/pooled/xbs",
                                                                 *(f"curves_v2/{c}" for c in GEN.CURVES.values())}
TABLES = {"readouts": 1, "charm": 1, "light": 1, "otherpairs": 1, "datasets": 1, "unnamed": 1, "sizes": 2, "resonance": 1, "benchmarks": 1}      # blocks with rows of these models
FIGURES = ("fig_accuracy", "fig_charm", "fig_unnamed", "figB1_validation")


def _read(p):
    return json.loads(p.read_text())


def _write(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))


def _index(data):
    """index.json lists exactly the files that are there; the files of this model and the one this test edits get new hashes."""
    f = data / "index.json"
    new = [*(p for a in GEN.RUNS for m in (*GEN.RUNS[a], *GEN.PRETRAIN[a]) for p in data.rglob(f"{m}.json")), *(data / x for x in OWN), data / "bb_angle/summary.json"]
    doc = {k: h for k, h in _read(f).items() if (data / k).exists()}
    doc |= {str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest() for p in new if p.exists()}
    _write(f, doc)


def strip(data):
    """Take every result of the models with matching out of data."""
    for a in GEN.RUNS:
        for m in (*GEN.RUNS[a], *GEN.PRETRAIN[a]):
            for p in list(data.rglob(f"{m}.json")):
                p.unlink()
    for x in OWN:
        (data / x).unlink(missing_ok=True)
    doc = _read(data / "bb_angle/summary.json")
    for token in ("pooled", "class"):
        for s in GEN.SET.values():
            doc[token]["sets"].pop(s, None)
    _write(data / "bb_angle/summary.json", doc)
    _index(data)


def fill(data, V, S):
    """Write a complete set of made-up results, each equal to that of the same label set without matching."""
    cells, rates = {}, {}
    angle = _read(data / "bb_angle/summary.json")
    template = _read(data / "linprobe/pooled/mtx-mpmcfm-s1.json")
    for a, (plain, key) in PLAIN.items():
        runs, old = GEN.RUNS[a], V.runs[plain]
        for new, was in zip(runs, old):
            for d in PER_RUN - {"linprobe/pooled"}:
                _write(data / d / f"{new}.json", {**_read(data / d / f"{was}.json"), "model": new})
            for readout, own in GEN.OWN_FILES.items():
                _write(data / own.format(new), {**_read(data / GEN.FILES[readout][0].format(was)), "model": new})
            mean = json.loads(json.dumps(template))
            mean["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"] = AT.MERGED[1](_read(data / AT.MERGED[0].format(was)))
            _write(data / f"linprobe/pooled/{new}.json", {**mean, "model": new})
        for new, was in zip(GEN.PRETRAIN[a], old):
            _write(data / f"compute/{new}.json", {**_read(data / f"compute/{was}.json"), "run": new})
        for task, leg in GEN.LEG.items():
            full = {met: V.tuned(task, met)(plain) for met in ("accuracy", *(("r30",) if task in ("top", "qg") else ()))}
            for k, m in enumerate(runs):
                cells[f"{leg}/{m.removeprefix('mtx-')}/N{GEN.LARGEST[task]}/s1"] = {met: v[k] / (100 if met == "accuracy" else 1) for met, v in full.items()}
        for t, task in (("jc2b", "jc2"), ("jc1", "jc1")):
            for n in S.sizes(t):
                if n != GEN.LARGEST[task]:
                    for m, r in zip(runs, S.records(t, n, plain).values()):
                        cells[f"{GEN.LEG[task]}/{m.removeprefix('mtx-')}/N{n}/s1"] = {"accuracy": r["accuracy"]}
        for pair, stem in GEN.RATE.items():
            for w, test in RO.BIG.items():
                rates.setdefault(stem, {}).setdefault(test, {"0.9": {"sets": {}}})["0.9"]["sets"][GEN.SET[a]] = {
                    "runs": 3, "rejection": list(V.rejection(pair, w)(plain))}
        for token in ("pooled", "class"):
            angle[token]["sets"][GEN.SET[a]] = {**angle[token]["sets"][key], "models": runs}
    _write(data / OWN[0], {"cells": cells, "missing": []})
    _write(data / OWN[1], rates)
    _write(data / "bb_angle/summary.json", angle)
    _index(data)


def build(repo, out):
    """The tables and the figures of a copy of the repository: {table: tex}, the macros, {figure: its text}."""
    import fitz
    for cmd in (["experiments/FIGS/mlst_v2_tables.py"], ["experiments/FIGS/figstyle/v2_main.py", "--outdir", str(out)]):
        r = subprocess.run([sys.executable, *cmd], cwd=repo, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
    tab = repo / "paper/journal/v2/tables"
    return ({t: (tab / f"table_{t}.tex").read_text() for t in TABLES}, "".join((tab / f"{f}.tex").read_text() for f in ("numbers", "results_generated")),
            {f: fitz.open(out / f"{f}.pdf")[0].get_text() for f in FIGURES})


@pytest.fixture(scope="module")
def paper():
    """What the made-up results repeat: the values of the label sets in the repository's own data."""
    got = T.capture(ROOT)
    R, per = got["R"], got["summary"][3]
    return AT.Values(got), SZ.Sizes(R, per, R._pooled(got["summary"][4]), ssl=T.SS.ssl_ft(R, T.REPO / "experiments/FIGS/data/v2"))


@pytest.fixture(scope="module")
def waiting(tmp_path_factory):
    d = tmp_path_factory.mktemp("waiting") / "repo"
    subprocess.run(["git", "clone", "-q", "--shared", str(ROOT), str(d)], check=True)
    strip(d / "experiments/FIGS/data/v2")
    return d, build(d, d.parent / "figures")


@pytest.fixture(scope="module")
def complete(waiting, paper):
    d, _ = waiting
    fill(d / "experiments/FIGS/data/v2", *paper)
    code = d / "experiments/FIGS/gen_third.py"
    was = code.read_text()
    now = re.sub(r"(?m)^GPU_HOURS = .*$", 'GPU_HOURS = (600.0, "A100")', was)
    assert now != was
    code.write_text(now)
    return d, build(d, d.parent / "filled")


def _rows(tex, label):
    return [ln.removesuffix(r" \\").split(" & ")[1:] for ln in tex.splitlines() if ln.removeprefix(r"\quad ").startswith(label + " & ")]


def _names(table):
    return ((AT.NAME["L188"], AT.NAME["L188_GEN"]), (AT.NAME["R16_Q1"], AT.NAME["R16_Q1_GEN"])) if table != "benchmarks" else (
        ("188 classes", GEN.NAMES["L188_GEN"]), ("17 classes", GEN.NAMES["R16_Q1_GEN"]))


def test_without_their_results_every_place_says_awaited(waiting):
    tables, numbers, figures = waiting[1]
    for t, blocks in TABLES.items():
        for plain, match in _names(t):
            rows = _rows(tables[t], match)
            assert len(rows) == blocks and all(c == AT.AWAITED for r in rows for c in r), (t, rows)
            assert not any(AT.AWAITED in r for r in _rows(tables[t], plain)), t
    assert "models with matching are not yet available" in re.search(r"\\newcommand\{\\CapAwaited\}\{(.*)\}", numbers)[1]
    for f, text in figures.items():
        assert GEN.AWAITED in text, f
        assert all(n in " ".join(text.split()) for n in GEN.NAMES.values()), f


def test_a_complete_set_of_results_fills_every_place(complete):
    d, (tables, numbers, figures) = complete
    data = d / "experiments/FIGS/data/v2"
    left = subprocess.run([sys.executable, "experiments/FIGS/gen_third.py"], cwd=d, capture_output=True, text=True, check=True).stdout.strip()
    wait = GEN.untrained_late(data)                                                  # the untrained networks have a switch of their own
    assert left == ("\n".join(f"untrained network: {r}" for r in wait) or "nothing awaited")
    for t, blocks in TABLES.items():
        for plain, match in _names(t):
            rows, want = _rows(tables[t], match), _rows(tables[t], plain)
            assert len(rows) == blocks and rows == want and not any(AT.AWAITED in r for r in rows), (t, rows, want)
    assert re.search(r"\\newcommand\{\\CapAwaited\}\{\}", numbers) and r"\pending" not in re.search(r"\\newcommand\{\\VTaGenHours\}\{(.*)\}", numbers)[1]
    late = {"fig_accuracy": bool(SZ.builder().SSL_NOT_READ),                          # the self-supervised model on fewer jets
            "fig_unnamed": len(set(wait) & {"angle", "mass", "xbs"})}
    assert {f: n for f, text in figures.items() if (n := text.count(GEN.AWAITED))} == {f: n for f, n in late.items() if n}
    # one file less, and this readout alone is awaited again
    for readout in (*GEN.READOUTS, *GEN.FILES):
        assert all(GEN.runs_of(data, a, readout) is not None for a in GEN.RUNS), readout
    for readout in ("attn", "curves_ft", "xbs", "mass", "validation", *GEN.FILES):
        where = {"attn": "attn", "curves_ft": "curves_v2/large_ft", "xbs": "xbx_v3/pooled/xbs", "mass": "mass_meantoken", "validation": "compute"}
        run = (GEN.PRETRAIN if readout == "validation" else GEN.RUNS)["L188_GEN"][1]
        f = data / (GEN.file_of(readout).format(run) if readout in GEN.FILES else f"{where[readout]}/{run}.json")
        kept = f.read_bytes()
        f.unlink()
        assert GEN.runs_of(data, "L188_GEN", readout) is None and GEN.runs_of(data, "R16_Q1_GEN", readout) is not None, readout
        f.write_bytes(kept)


def test_the_hours_of_the_other_models_do_not_count_these_runs(waiting, complete):
    hours = [re.search(r"\\newcommand\{\\ComputeTotalGpuHours\}(.*?)%", b[1][1]) for b in (waiting, complete)]
    assert hours[0] and hours[0][1] == hours[1][1]


def test_the_untrained_networks_wait_for_their_switch(paper, monkeypatch):
    """gen_third.UNTRAINED_BN: their opening angle and resonances say awaited until it is set, in the tables and in figure 4."""
    V, dash = paper[0], AT.NONE
    for state in (False, True):
        monkeypatch.setattr(GEN, "UNTRAINED_BN", state)
        (angle,), (res,) = (_rows(t(V), "random weights") for t in (AT.unnamed, AT.resonances))
        assert [c == AT.AWAITED for c in angle[:3]] == [not state] * 3
        assert res[0] == res[2] == dash and [res[k] == AT.AWAITED for k in (1, 3)] == [not state] * 2
        assert [(MF.six_values(r)[MF.BASE] is None) for r in ("angle", "xbb", "xbs")] == [not state] * 3


def test_nothing_made_up_is_in_the_repository(complete):
    assert subprocess.run(["git", "status", "--porcelain", "--", "experiments/FIGS/data/v2"], cwd=ROOT, capture_output=True, text=True, check=True).stdout == ""

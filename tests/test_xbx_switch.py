"""The switch between the two resonance studies (experiments/FIGS/xbx_data.py), the pull of the present one
(scripts/ops/pull_xbx_v3.py), its comparisons (xbx_compare.py) and its test numbers, on small trees of made-up files."""
import importlib.util
import json
import pathlib
import re
import shutil
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/FIGS/data/v2"
sys.path.insert(0, str(ROOT / "experiments/FIGS"))
import mlst_results as R  # noqa: E402
import rev35_stats as RV  # noqa: E402
import v2_readouts as RO  # noqa: E402
import v2_rev35 as V35  # noqa: E402
import v2_ssl as SS  # noqa: E402
import xbx_compare as XC  # noqa: E402
import xbx_data as XD  # noqa: E402
import xbx_test_numbers as XT  # noqa: E402

FIRST = ("xbx", "xbx_v5", "meantoken/xbx", "xbx_scratch", "xbx_scratch_training")
NESTED = {"L188": [f"mtx-l188-s{k}" for k in (1, 2, 3)], "R16_Q1": [f"mtx-r16q1-s{k}" for k in (1, 2, 3)]}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    d = tmp_path_factory.mktemp("first") / "v2"
    for f in FIRST:
        shutil.copytree(DATA / f, d / f)
    return d


@pytest.fixture()
def both(first, tmp_path, monkeypatch):
    """The first study's files and the whole present study, made up at 0.9 of the first one's efficiencies."""
    monkeypatch.setenv(XD.TEST_ENV, "1")
    d = tmp_path / "v2"
    shutil.copytree(first, d)
    XT.write(d)
    return d


def _edit(p: pathlib.Path, change) -> None:
    doc = json.loads(p.read_text())
    change(doc)
    p.write_text(json.dumps(doc))


# ------------------------------------------------------------------ all or nothing
def test_the_repository_holds_the_present_study_whole_or_not_at_all():
    there = [p for p in XD.products() + XD.ssl_products() if (DATA / p).exists()]
    assert not there or not XD.missing(DATA)
    assert len(XD.class_models()) == 33 and len(XD.pooled_models()) == 20 and len(XD.products()) == 2 * (33 + 20 + 3) + 2


def test_one_missing_file_keeps_every_number_of_the_first_study(both):
    assert XD.new(both) and XD.path(both, "xbx") == both / "xbx_v3/class" and "present one" in XD.status(both)
    for rel in (XD.products()[0], "xbx_v3/class/xbs/mtx-flavf1-s3.json", "xbx_v3/pooled/xbb/init-s3.json",
                "xbx_v3/scratch/xbs/s3.json", XD.STAGING, XD.TRAINING):
        kept = (both / rel).read_bytes()
        (both / rel).unlink()
        assert not XD.new(both) and all(XD.path(both, f) == both / f for f in XD.NEW)
        assert XD.macros(both) == {} and rel in XD.status(both)
        (both / rel).write_bytes(kept)
    assert XD.new(both)


def _values(data, monkeypatch) -> dict:
    """Every kind of reader the build uses, on one tree."""
    monkeypatch.setattr(RV, "DATA", data)
    XR = _load("xbx_report_sw", "experiments/XBS/xbx_report.py")
    fits, scr = R.V4.load_xbx(data, XR), R.xbx_scratch(data)
    row = RV._xbx_row("xbs", "mtx-l188", "scratch")
    return {"head": 100 * XR.readout(fits["mtx-l188-s1"]["xbb"], "head")["eps_s_at_star"],
            "class-token probe": 100 * XR.readout(fits["mtx-l188-s1"]["xbb"], "linear")["eps_s_at_star"],
            "output": 100 * fits["mtx-l188-s1"]["xbb"]["zero_shot_xbb"]["eps_s_at_star"],
            "scratch": 100 * scr["xbs"][0]["eps_s_at_star"], "difference": row["delta"],
            "at 0.1%": 100 * V35.head_side(data, "xbb", "mtx-r16q1-s1", 0.001)[0],
            "mean token": RO.meantoken_eff(data, NESTED, "xbb")["R16_Q1"][0],
            "closest class": float(RO.closest_class(data, NESTED["L188"]))}


def test_every_reader_follows_the_switch(first, both, monkeypatch):
    old, new = _values(first, monkeypatch), _values(both, monkeypatch)
    for k in old:
        assert new[k] == pytest.approx(XT.SCALE * old[k], abs=0.06 if k == "closest class" else 1e-9), k
    assert len(json.loads((XD.path(both, "xbx_scratch_training") / V35.CURVES).read_text())["runs"]) == 6
    assert RV._xbx_row("xbb", "mtx-l188", "mtx-r16q1")["source"].startswith("xbx_v3/class/xbb")


def test_no_reader_goes_past_the_switch():
    """A folder of the first study is named in a path only by the switch, its made-up twin, the pull, and the two places
    that read the first study itself (mlst_v4.load_xbx's old branch, the statistics export the tables no longer read)."""
    direct = re.compile(r'(?:data|DATA) / f?"(?:xbx|xbx_v5|xbx_ssl_v5|xbx_scratch|xbx_scratch_training|meantoken/xbx)\b')
    found = {}
    for p in (ROOT / "experiments/FIGS").rglob("*.py"):
        for ln in p.read_text().splitlines():
            if direct.search(ln):
                found.setdefault(p.name, []).append(ln.strip())
    assert set(found) == {"mlst_v4.py", "mlst_figures.py"}, found
    assert found["mlst_figures.py"] == ['if not (DATA / "xbx").is_dir():']


def test_the_self_supervised_fits_come_from_the_study_the_paper_prints(both):
    run = SS.ssl_runs(ROOT)[0]
    want = [p for p in SS.products(both, run) if p.parent.name in XD.SIGNALS]
    assert want == [both / f"xbx_v3/ssl/{s}/{run}.json" for s in XD.SIGNALS]
    (both / "xbx_ssl_v5/xbb").mkdir(parents=True)           # one of the first study is not taken for them
    shutil.copy(both / "xbx_v5/xbb/mtx-l188-s1.json", both / f"xbx_ssl_v5/xbb/{run}.json")
    with pytest.raises(FileNotFoundError):
        SS.resonance(both, [run], "xbb")
    assert "no fit of the self-supervised runs" in XD.status(both)


# ------------------------------------------------------------------ one design, one test sample
BAD = {"another model's file": ("class/xbb/mtx-l162-s1.json", lambda d: d.update(model="mtx-l188-s1")),
       "two trainings of the classifier": ("class/xbs/mtx-l162-s1.json", lambda d: d["signals"]["xbs"]["head"].pop()),
       "other test jets": ("class/xbs/mtx-r16q1-s2.json", lambda d: d["signals"]["xbs"].update(n_sig_in_window=11926)),
       "a read-out on other jets": ("class/xbb/init-s2.json", lambda d: d["signals"]["xbb"]["linear"].update(n_b=5)),
       "the first study's training sample": ("scratch/xbb/s2.json", lambda d: d["training"].update(n_train_per_class=50645)),
       "a class-token fit among the mean-token ones": ("pooled/xbb/mtx-l188-s2.json", lambda d: d.pop("readout")),
       "another network behind the mean token": ("pooled/xbb/mtx-l188-s2.json", lambda d: d.update(checkpoint_sha256="x"))}


@pytest.mark.parametrize("what", BAD)
def test_a_file_that_does_not_belong_stops_the_build(what, both):
    XD.check(both)
    rel, change = BAD[what]
    _edit(both / XD.ROOT / rel, change)
    with pytest.raises(SystemExit, match=re.escape(pathlib.Path(rel).stem)):
        XD.check(both)


def test_a_penalty_at_the_edge_of_its_grid_stops_the_build(both):
    def edge(d):
        r = d["signals"]["xbb"]["linear"]
        r["C"] = max(float(c) for c in r["search"])
    _edit(both / "xbx_v3/pooled/xbb/mtx-r42q1-s1.json", edge)
    with pytest.raises(SystemExit, match="edge of its grid"):
        R.V4.load_xbx(both, _load("xbx_report_sw2", "experiments/XBS/xbx_report.py"))


def test_test_numbers_are_not_built_into_an_unmarked_paper(both, monkeypatch):
    monkeypatch.delenv(XD.TEST_ENV)
    assert XD.TEST_MARK == XT.MARK == SS.TEST_MARK and XD.TEST_MARK not in (ROOT / SS.CHECKPOINT).read_text()
    with pytest.raises(SystemExit, match="does not say so"):
        XD.check(both)
    with pytest.raises(SystemExit, match="there already"):
        XT.write(both)


def test_the_macros_of_the_present_study(first, both, monkeypatch):
    assert XD.macros(first) == {}
    m = XD.macros(both)
    assert m == {"VXbxNew": "", "VXbxTrainMassLo": "15", "VXbxTrainMassHi": "500", "VXbxPoolMillion": "16",
                 "VXbxNTrainMillion": "1.25", "VXbxTwoNTrainMillion": "2.5", "VXbxNValPerClass": "25{,}600",
                 "VXbxScratchEpochs": "50", "VXbxScratchGpuHours": "120", "VXbbNTestJets": "102{,}000", "VXbsNTestJets": "102{,}000"}
    paper = "".join(p.read_text() for p in (ROOT / "paper/journal/v2").glob("*.tex"))
    assert set(re.findall(r"\\(VXbx(?:New|Train|Pool|NTrain|Scratch)[A-Za-z]*|VXb[bs]NTestJets)", paper)) <= set(m)


# ------------------------------------------------------------------ the pull
@pytest.fixture()
def pull():
    return _load("pull_xbx_v3_t", "scripts/ops/pull_xbx_v3.py")


def _log(epochs: int, minutes: int = 30) -> str:
    out = []
    for e in range(epochs):
        h = 40 * e
        t = lambda m: f"[2026-12-{1 + (h + m) // 1440:02d} {(h + m) // 60 % 24:02d}:{(h + m) % 60:02d}:00,123] INFO: "      # noqa: E731, B023
        out += [t(0) + f"Epoch #{e} training", t(minutes - 1) + f"Train AvgLoss: {0.5 / (e + 1):.5f}, AvgAcc: 0.9{e:03d}",
                t(minutes - 1) + f"Epoch #{e} validating", t(minutes) + f"\x1b[1mEpoch #{e}: Current validation metric: 0.95{e:03d} (best: 0.96000)\x1b[0m"]
    return "\n".join(out) + "\n"


def _volume(pull, both) -> dict:
    """{file on the volume: text} of a finished study."""
    got = {src: (both / rel.replace("/ssl/", "/pooled/").replace("mtx-mpmcfm", "mtx-l188")).read_text()
           for rel, src in pull.sources().items()}
    for r in pull.scratch_runs():
        d = f"{pull.SCRATCH}/{r}"
        got[f"{d}/train.log"] = _log(50)
        got[f"{d}/best_epoch.json"] = json.dumps({"epoch": 40, "metric": .96, "n_epochs": 50, "metrics": [.95] * 50})
        got[f"{d}/ft_manifest.json"] = json.dumps({"ft_seed": r[-1], "gpu_device_name": "NVIDIA L4", "secret": "x"})
    for s in XD.SIGNALS:
        got[f"{pull.STAGE}/pairs/{s}/manifest.json"] = json.dumps({
            "signal": s, "signal_files": ["a"] * 196, "head_samples": 2_500_000, "written_utc": "t",
            "train_draw": {"n_per_class": XT.N_TRAIN, "signal_pool": 1}, "val_draw": {"n_per_class": 25_600, "signal_pool": 16_387_310, "qcd_pool": 9}})
        got[f"{pull.STAGE}/{s}/eval/manifest.json"] = json.dumps({"name": s, "eval_fraction": 1.0, "outputs": {"a": 100_000, "b": 1491}})
    return got


def test_the_pull_asks_for_every_file_and_writes_what_the_switch_needs(pull, both, first, tmp_path):
    got = _volume(pull, both)
    assert set(pull.needed()) == set(got) | {f"{pull.SCRATCH}/{r}/DONE" for r in pull.scratch_runs()}
    assert len(pull.sources()) == len(XD.products()) - 2 + len(XD.ssl_products())
    new = pull.files(got, ssl=False)
    assert set(new) == set(XD.products()) and set(pull.files(got, ssl=True)) == set(XD.products() + XD.ssl_products())
    d = tmp_path / "pulled"
    shutil.copytree(first, d)
    (d / "index.json").write_text(json.dumps({"xbx/other.json": "kept"}, indent=1) + "\n")
    pull.write(new, d)
    index = json.loads((d / "index.json").read_text())
    assert index.pop("xbx/other.json") == "kept" and set(index) == set(new) and XD.new(d)
    XD.check(d)
    assert XD.macros(d)["VXbbNTestJets"] == "101{,}491" and XD.macros(d)["VXbxScratchGpuHours"] == "150"
    run = json.loads(new[XD.TRAINING])["runs"]["xbb/s2"]
    assert run["gpu_hours"] == 25.0 and len(run["val_metric"]) == len(run["train_loss"]) == 50 and run["first_nonfinite_epoch"] is None
    assert run["manifest"]["ft_seed"] == "2" and "secret" not in run["manifest"]


@pytest.mark.parametrize("change, match", [
    (lambda pull, g: g.update({f"{pull.SCRATCH}/xbb/s1/train.log": _log(49)}), "not 50"),
    (lambda pull, g: g.update({f"{pull.STAGE}/xbb/eval/manifest.json": json.dumps(
        {"name": "xbb", "eval_fraction": .25, "outputs": {}})}), "not the whole one")])
def test_the_pull_refuses_an_unfinished_run_or_a_partial_test_sample(change, match, pull, both):
    got = _volume(pull, both)
    change(pull, got)
    with pytest.raises(SystemExit, match=match):
        pull.files(got, ssl=False)


def test_the_pod_sends_nothing_while_a_file_is_missing(pull, tmp_path):
    import subprocess
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text("{}")
    ask = lambda keep: json.loads(subprocess.run([sys.executable, "-"], input=pull.REMOTE % json.dumps([[str(a), str(b)], keep]),      # noqa: E731
                                                 capture_output=True, text=True, check=True).stdout)
    assert ask("all") == {"missing": [str(b)], "files": {}} and ask("part")["files"] == {str(a): "{}"}
    b.write_text("1")
    assert ask("none") == {"missing": [], "files": {}} and set(ask("all")["files"]) == {str(a), str(b)}


def test_a_part_never_lands_in_the_papers_data(pull, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--part", str(DATA / "look")])
    with pytest.raises(SystemExit, match="outside the paper's data"):
        pull.main()


# ------------------------------------------------------------------ the comparisons
def test_the_rule_of_three_times_the_uncertainty():
    a, b = [(60.0, 0.3), (61.0, 0.3), (62.0, 0.3)], [(50.0, 0.4), (51.0, 0.4), (52.0, 0.4)]
    c = XC.compare(a, b)
    assert c["difference"] == pytest.approx(10) and c["uncertainty"] == pytest.approx(np.sqrt(1 + 1 + .09 + .16)) and c["significant"]
    assert XC.verdict(c) == "significantly higher" and XC.verdict(XC.compare(b, a)) == "significantly lower"
    edge = [(v + 3 * c["uncertainty"] - 10.01, t) for v, t in a]
    assert XC.compare(edge, b)["significant"] is False
    assert XC.verdict(XC.compare(a[:2], b)) == "no verdict"          # a model with a mass target


def test_the_comparisons_agree_with_the_builds_own(both, monkeypatch):
    monkeypatch.setattr(RV, "DATA", both)
    res = XC.results(both)
    for sig in XD.SIGNALS:
        p = res[sig][XC.CLASSIFIER]["pairs"]
        for a, b, x, y in (("188", "17", "mtx-l188", "mtx-r16q1"), ("188", XC.SCRATCH, "mtx-l188", "scratch")):
            row = RV._xbx_row(sig, x, y)
            assert (p[a, b]["difference"], p[a, b]["uncertainty"]) == (pytest.approx(row["delta"]), pytest.approx(row["sigma"]))
        assert len(res[sig][XC.CLASSIFIER]["values"]["17 (random)"]) == 5 and p["162 + mass", "162"]["significant"] is None
        assert all(len(res[sig][XC.CLASSIFIER]["values"][f]) == 3 for f in XC.FLAV)
        assert not any("untrained" in k for k in p) and ("188", "untrained") in res[sig][XC.LINEAR]["pairs"]


def _ssl(both, scale) -> None:
    for s in XD.SIGNALS:
        for k, m in enumerate(XD._runs("v2_ssl_runs.txt"), 1):
            doc = json.loads((both / f"xbx_v3/pooled/{s}/mtx-r16q1-s{k}.json").read_text())
            doc["model"] = m
            doc["signals"][s]["linear"] = XT._record(doc["signals"][s]["linear"], XT.N_SIGNAL[s], scale)
            p = both / f"xbx_v3/ssl/{s}/{m}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(doc))


def test_the_self_supervised_model_is_compared_on_the_mean_token_only(both):
    assert XC.ssl_case(XC.results(both)["xbb"]) == "not there"
    for scale, case in ((0.7, "below all"), (1.3, "above all")):
        _ssl(both, scale)
        res = XC.results(both)
        assert all(XC.ssl_case(res[s]) == case for s in XD.SIGNALS)
    XD.check(both)
    for t in (XC.CLASSIFIER, XC.LINEAR):
        assert XC.SSL not in res["xbb"][t]["values"] and not any(XC.SSL in k for k in res["xbb"][t]["pairs"])
    text = "\n".join(XC.report(both))
    assert "above all" in text and text.count("## X -> b") == 6


def test_the_cases_of_the_nested_label_sets():
    def res(*bad, sign=1):
        return {XC.CLASSIFIER: {"pairs": {(a, b): {"significant": (a, b) in bad, "difference": sign * 5.0}
                                          for _, a, b in XC.pairs(XC.CLASSIFIER)}}}
    assert XC.coarse_labels(res())[0] == "none"
    assert XC.coarse_labels(res(("188", "17"), ("43", "17")))[0] == "coarsest"
    assert XC.coarse_labels(res(("188", "17"), ("188", "43")))[0] == "steps" and XC.coarse_labels(res(("43", "17")))[0] == "steps"
    assert XC.coarse_labels(res(("188", "17"), ("188", "43"), ("188", "162")))[0] == "all"
    assert XC.coarse_labels(res(("188", "17"), sign=-1))[0] == "reversed"


# ------------------------------------------------------------------ the text and the render
def test_the_text_of_the_present_study_waits_for_the_switch():
    """Behind \\ifdefined\\VXbxNew the text, else a mark; the floats and labels stay outside."""
    tex = {f: (ROOT / f"paper/journal/v2/{f}.tex").read_text() for f in ("appendix", "captions")}
    blocks = re.findall(r"\\ifdefined\\VXbxNew\n(.*?)\n\\else\n(.*?)\n\\fi", tex["appendix"], re.S)
    assert len(blocks) == 2 and all(r"\pending" in b and r"\pending" not in a and r"\vfig" not in a + b for a, b in blocks)
    assert tex["captions"].count(r"\ifdefined\VXbxNew\else{} \pending{") == 2
    for a, _ in blocks:
        prose = re.sub(r"\\[A-Za-z]+(\{[^}]*\})?|\$[^$]*\$", "", a)
        assert not re.search(r"\d", prose), prose           # every number from the build


def test_the_render_takes_the_studys_test_numbers_only_with_the_marked_paper(tmp_path, monkeypatch):
    B = _load("build_render_job_x", "scripts/build_render_job.py")
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    monkeypatch.setattr(B, "ROOT", tmp_path)
    monkeypatch.setattr(B.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="a" * 40 + " origin/main"))
    run = lambda *a: (monkeypatch.setattr(sys, "argv", ["x", "--checkpoint", "--storage-line", "90", *a]), B.main())      # noqa: E731
    with pytest.raises(SystemExit, match="--ssl-test-numbers"):
        run("--xbx-test-numbers")
    run("--ssl-test-numbers", "below", "--xbx-test-numbers")
    text = next(tmp_path.glob("*test-below-xbx-*.yaml")).read_text()
    assert "ssl_test_numbers.py below --resonance >" in text and "-checkpoint-TEST-below-xbx" in text
    run("--ssl-test-numbers", "below")
    assert "--resonance" not in next(tmp_path.glob("*test-below-aaaaaaa*.yaml")).read_text()

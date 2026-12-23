"""The flavor-boundary third runs' downstream jobs (configs/arms/v2_flav_runs.txt, LEDGER 2026-12-21; plan
docs/ops/flav_s3_downstream_1220.txt part 2, C1-C4 and C6): each builder builds a job of one third run alone with its
checkpoint and outputs; every paper-run spec is byte for byte what it was before (9c8c77ee); the third runs' Rej90
files never take the name of the s1/s2 runs' files."""
import hashlib
import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = "mtx-s9.99"
RUN = "mtx-flavf0-s3"
THIRD = ("mtx-flavf0-s3", "mtx-flavf1r-s3", "mtx-flavf1-s3")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


JB = _load("build_jc2bal_jobs_f3", "scripts/build_jc2bal_jobs.py")
R5 = _load("build_refit_v5_jobs_f3", "scripts/build_refit_v5_jobs.py")
BT = _load("build_boot_tests_jobs_f3", "scripts/build_boot_tests_jobs.py")
G = _load("build_gallery_data_job_f3", "scripts/build_gallery_data_job.py")


def _runs(name):
    return [l.strip() for l in (ROOT / "configs/arms" / name).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def _sha(texts) -> str:
    return hashlib.sha256("\n=====\n".join(texts).encode()).hexdigest()


# ------------------------------------------------------------------ the run lists
def test_the_third_runs_are_listed_apart_from_the_27_paper_runs():
    paper, flav = _runs("v2_paper_runs.txt"), _runs("v2_flav_runs.txt")
    assert len(paper) == 27 and tuple(flav) == THIRD and not set(paper) & set(flav)
    rows = JB.flav_models()
    assert [r[0] for r in rows] == list(THIRD)
    for m, run, rung, k, reg, ckpts, variants in rows:
        assert (run, rung, k, reg, ckpts, variants) == (m, "none", 17, 0, ("best70",), ())   # no BatchNorm twin
    assert [r[0] for r in JB.flav_models([RUN])] == [RUN]
    assert len(JB.models()) == 30 and not {r[0] for r in JB.models()} & set(THIRD)
    for bad in (["mtx-flavf0-s1"], ["mtx-l188-s3"], ["mtx-nonsense-s3"]):
        with pytest.raises(SystemExit):
            JB.flav_models(bad)


# ------------------------------------------------------------------ the paper runs' specs do not change
# sha256 of the builders' output at tag mtx-s9.99, recorded at 9c8c77ee before the third runs' changes
PINS = {"jc2bal": "50eecad49b7dbce969480d91b032d8b1a35c92ef576038b16f947da13a5b452b",
        "refit5": "69ff82b9aeea9ecd49ed9275ef4d6174292bff37b729b1ff23122e6a76d996c6",
        "boot_e38": "3b488ada79e68ef833ba41e3df6ca96b437d24c273afca16174e7f3f2eb6a1ce",
        "gallery": "61f371e8332c92d6143a631f3810329884e013eb70650fe3e27d61d23d8ecb2e"}
JB_KINDS = ("stage", "ref", "ref2", "split", "extract", "fit", "mlp", "masscurves", "kin", "xfill", "fitfill", "sib",
            "sibstage", "sibx", "coarse", "qcdhf", "ckptid", "sophon", "val200k", "valfixed", "bbccstage", "pooled",
            "pooledfit", "attn")


def paper_texts() -> dict:
    """{builder: [spec texts]} of every paper-run job the changed builders write with their default arguments (the
    jc2bal ones into JB.OUT_DIR)."""
    out = {}
    JB.main(["--tag", T, *JB_KINDS])
    JB.main(["--tag", T, "extract", "--only", "3-5", "--name", "jc2bal-x-part-raunav"])
    out["jc2bal"] = [p.read_text() for p in sorted(JB.OUT_DIR.iterdir())]
    out["refit5"] = [v for _k, v in sorted(R5.build(T, 5).items())]
    out["boot_e38"] = [BT.e38_spec(T, "16Gi"), BT.e38gg_spec(T, "16Gi")]
    out["gallery"] = [fn() for _k, (fn, _n, _d) in sorted(G.MODES.items())]
    return out


def test_every_paper_run_spec_is_byte_identical(tmp_path, monkeypatch, capsys):
    import ssl_guards
    monkeypatch.setattr(ssl_guards, "check", lambda *a: None)      # T is no tag (the check: tests/test_ssl_guards.py)
    monkeypatch.setattr(JB, "OUT_DIR", tmp_path)
    got = {k: _sha(v) for k, v in paper_texts().items()}
    assert got == PINS


@pytest.mark.parametrize("name", ["job-boot-e38-raunav.yaml", "job-boot-e38gg-raunav.yaml"])
def test_the_launched_e38_specs_rebuild_unchanged(name):
    text = (ROOT / "experiments/STATS/k8s" / name).read_text()
    tag = re.search(r"--branch ([\w.\-]+)", text).group(1)
    mem = re.search(r'memory: "(\w+)"', text).group(1)
    fn = BT.e38gg_spec if "e38gg" in name else BT.e38_spec
    assert fn(tag, mem) == text


# ------------------------------------------------------------------ C1, C2: extraction and attentive probe
def test_extract_builds_one_job_for_the_third_run_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(JB, "OUT_DIR", tmp_path)
    assert JB.main(["--tag", T, "extract", "--models", RUN]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["job-jc2bal-x-flavf0-s3-raunav.yaml"]
    text = (tmp_path / "job-jc2bal-x-flavf0-s3-raunav.yaml").read_text()
    assert "name: jc2bal-x-flavf0-s3-raunav\n" in text and "completions: 1\n" in text
    assert re.findall(r"^\s+\d+\) MODEL=.*$", text, flags=re.M) == [
        f'            0) MODEL={RUN}; RUN_DIR=/data/results/mtx_v2/{RUN}; RUNG=none; K=17; REG=0; CKPTS="best70"; '
        'VARIANTS="";;']
    assert "best70_bn" not in text and 'nvidia.com/gpu: "1"' in text and f"--branch {T} " in text
    assert "extract jc2bal_pairs train /data/finetune/jc2_bal/pairs_train.parquet" in text
    assert 'extract jc2bal_pairs test "/data/finetune/jc2_bal/pairs_test_part0.parquet' in text
    assert "for N in 1000 10000 100000; do extract jc2bal train_N${N}" in text
    assert "/data/results/eval/v2_linprobe_bal/${MODEL}/DONE" in text
    with pytest.raises(SystemExit):
        JB.extract_spec(T, 1, names=["mtx-l188-s1"])
    with pytest.raises(SystemExit):
        JB.extract_spec(T, 1, (0,), names=[RUN])


def test_the_attentive_probe_takes_the_third_run_by_name_only(tmp_path, monkeypatch, capsys):
    assert not {m for m, *_ in JB.attn_models()} & set(THIRD) and len(JB.attn_models()) == 33
    assert JB.attn_models([RUN]) == [(RUN, RUN, 17, 0, "best70")]
    monkeypatch.setattr(JB, "OUT_DIR", tmp_path)
    assert JB.main(["--tag", T, "attn", "--models", RUN]) == 0
    text = (tmp_path / "job-jc2bal-attn-flavf0-s3-raunav.yaml").read_text()
    assert "name: jc2bal-attn-flavf0-s3-raunav\n" in text and "completions: 1\n" in text
    assert f"0) MODEL={RUN}; RUN_DIR=/data/results/mtx_v2/{RUN}; K=17; REG=0; CKPT=best70;;" in text
    assert "OUT=/data/results/eval/v2_attn/${MODEL}" in text and "--epochs 10" in text
    assert JB.attn_spec(T, 1, "64Gi", ["mtx-l188-s1", RUN])[0] == "jc2bal-attn-raunav"   # a mixed list as before


# ------------------------------------------------------------------ C3: the v5 fit
def test_the_refit_takes_the_third_run_with_skip_old(tmp_path, monkeypatch, capsys):
    text = R5.fit_spec(T, 1, [RUN])
    assert "name: refit5-fit-flavf0-s3-raunav\n" in text and "completions: 1\n" in text
    assert re.findall(r"^\s+\d+\) MODEL=.*$", text, flags=re.M) == [
        f'            0) MODEL={RUN}; CKPTS="best70"; EXTRA="--skip-old"; '
        f'NEED=/data/results/eval/v2_linprobe_bal/{RUN}/DONE;;']
    assert "--out /data/results/eval/v2_linprobe_bal/fits_v5 --probs-out /data/results/eval/v2_linprobe_bal/fits_v5_probs" in text
    monkeypatch.setattr(R5, "ROOT", tmp_path)
    monkeypatch.setattr(R5, "OUT_DIR", tmp_path / "k8s")
    assert R5.main(["--tag", T, "fit", "--models", RUN]) == 0
    assert sorted(p.name for p in (tmp_path / "k8s").iterdir()) == ["job-refit5-fit-flavf0-s3-raunav.yaml"]
    pinned = (tmp_path / "k8s" / "job-refit5-fit-flavf0-s3-raunav.yaml").read_text()
    # main builds at its default parallelism; one model is one completion either way
    assert pinned == R5.pin_cpu(text.replace("parallelism: 1\n", "parallelism: 5\n"), R5.FAMILY_CPU["linear"])
    assert "node-2-6.sdsc.optiputer.net" in pinned
    for argv in (["--tag", T, "fit", "fill", "--models", RUN], ["--tag", T, "fit", "--models", "mtx-l188-s1"]):
        with pytest.raises(SystemExit):
            R5.main(argv)


# ------------------------------------------------------------------ C4: Rej90 under new names
PAIRS = BT.REJ50_PAIRS + ("gg_vs_qq",)


def test_the_third_runs_rej90_names_never_take_an_s1_s2_file():
    old = {BT.e38_rej90_out(p) for p in PAIRS}
    new = {BT.e38_rej90_out(p, m.removeprefix("mtx-")) for p in PAIRS for m in THIRD}
    assert len(new) == len(PAIRS) * len(THIRD) and not old & new
    assert BT.e38_rej90_out("bb_vs_cc", "flavf0-s3") == "/data/results/eval/e38/rej90_flav_bb_vs_cc_flavf0-s3.json"
    for name, fn in (("boot-e38", BT.e38_spec), ("boot-e38gg", BT.e38gg_spec)):
        text = fn(T, "16Gi", RUN)
        assert f"name: {name}-flavf0-s3-raunav\n" in text and "completions: 1\n" in text
        outs = set(re.findall(r"--out (/data/results/eval/e38/\S+\.json)", text))
        assert outs and outs <= new and not {o for o in old if o in text}
        assert not re.search(r"mtx-flavf\w*-s[12]\b", text) and "probe_confusion.py" not in text
        assert re.search(r"mtx-flavf\w*-s3\b", fn(T, "16Gi")) is None      # the s1/s2 job never reads a third run
    assert BT.e38_spec(T, "16Gi", RUN).count("pairs_rej90.py") == len(BT.REJ50_PAIRS)
    gg = BT.e38gg_spec(T, "16Gi", RUN)
    assert f"--model {RUN} --checkpoints best70 --gluon-pair --grid v5" in gg
    assert "/data/results/eval/v2_linprobe_bal/fits_v5_gg/mtx-flavf0-s3.json" in gg
    with pytest.raises(SystemExit):
        BT.e38_spec(T, "16Gi", "mtx-flavf0-s1")


def test_the_e38_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(BT, "ROOT", tmp_path)
    monkeypatch.setattr(BT, "OUT_DIR", tmp_path / "k8s")
    assert BT.main(["--tag", T, "--e38", "--flav-run", RUN]) == 0
    assert BT.main(["--tag", T, "--e38gg", "--flav-run", RUN]) == 0
    assert sorted(p.name for p in (tmp_path / "k8s").iterdir()) == ["job-boot-e38-flavf0-s3-raunav.yaml",
                                                                    "job-boot-e38gg-flavf0-s3-raunav.yaml"]
    with pytest.raises(SystemExit):
        BT.main(["--tag", T, "--flav-run", RUN])


# ------------------------------------------------------------------ C6 and step 7: the curves
def test_the_curve_jobs_of_the_third_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(G, "OUT", tmp_path / "job-gallery-data-raunav.yaml")
    assert G.main(["--tag", T, "--mode", "probe-v5-flav", "--models", RUN, "--storage-line", "90"]) == 0
    assert G.main(["--tag", T, "--mode", "pairs188-flav", "--models", RUN, "--storage-line", "90"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["job-gallery-data-probe-v5-flavf0-s3-raunav.yaml",
                                                          "job-readout-pairs188-flavf0-s3-raunav.yaml"]
    pairs = (tmp_path / "job-gallery-data-probe-v5-flavf0-s3-raunav.yaml").read_text()
    calls = [l.strip() for l in pairs.splitlines() if "roc_points.py" in l]
    files = " ".join(f for f in G.V5_PAIR_FILES if f != "jc2bal_pairs_ee_vs_mm")
    assert calls == [f"python3 experiments/FT/roc_points.py probes --family pairs --probs-root {G.V5_PROBS} "
                     f"--fits-root {G.V5_FITS} --files {files} --models {RUN} --out-dir {G.ROC}/pairs_v5"]
    assert "jc2bal_pairs_bb_vs_cc" in files and "echo done >" not in pairs and '[ "${USED}" -le 90 ]' in pairs
    assert f"refit_checks.py --family {G.V5_FITS} --expect {RUN}" in pairs and 'memory: "16Gi"' in pairs
    r188 = (tmp_path / "job-readout-pairs188-flavf0-s3-raunav.yaml").read_text()
    assert [l.strip() for l in r188.splitlines() if "roc_points.py" in l] == [
        f"python3 experiments/FT/roc_points.py pairs188 --mode probe --models {RUN} --out-dir {G.ROC}/pairs188_probe_rwc",
        f"python3 experiments/FT/roc_points.py pairs188 --mode attn --models {RUN} --out-dir {G.ROC}/pairs188_attn"]
    assert f"/data/results/eval/v2_attn/{RUN}/metrics.json" in r188
    readout = _load("readout_table_f3", "experiments/EVAL/readout_table.py")
    assert {d for _m, d in G.PAIRS188_FLAV} <= {d for _r, d in readout.READOUTS}
    for argv in (["--tag", T, "--mode", "probe-v5-flav"], ["--tag", T, "--mode", "probe-v5", "--models", RUN],
                 ["--tag", T, "--mode", "pairs188-flav", "--models", "mtx-l188-s1"]):
        with pytest.raises(SystemExit):
            G.main(argv)

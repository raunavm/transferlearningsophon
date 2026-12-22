"""The self-supervised runs' frozen read-out jobs (configs/arms/v2_ssl_runs.txt; docs/ops/ssl_downstream_ready_1221.txt):
mean-token extraction and fit (build_jc2bal_jobs pooled-ssl, pooledfit-ssl), the attentive probe's job name, the curve
and readout-table jobs (build_gallery_data_job pairs188-ssl, pairs188-ssl-ft) and the readout table's row. The 17
models' pooled jobs and every pinned builder output stay as they were (tests/test_flav_s3_builders.py pins them)."""
import importlib.util
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = "mtx-s9.99"
SSL = ("mtx-mpmcfm-s1", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


JB = _load("build_jc2bal_jobs_sslds", "scripts/build_jc2bal_jobs.py")
G = _load("build_gallery_data_job_sslds", "scripts/build_gallery_data_job.py")
RT = _load("readout_table_sslds", "experiments/EVAL/readout_table.py")


@pytest.fixture(autouse=True)
def _any_tag(monkeypatch):
    """These tests build at tags that do not exist (the tag's own check: tests/test_ssl_guards.py)."""
    import ssl_guards
    monkeypatch.setattr(ssl_guards, "check", lambda *a: None)


def _listed():
    return tuple(l.strip() for l in (ROOT / "configs/arms/v2_ssl_runs.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#"))


def _cases(text):
    return [l.strip() for l in text.splitlines() if re.match(r"^\s+\d+\) MODEL=", l)]


# ------------------------------------------------------------------ pooled-ssl, pooledfit-ssl
def test_the_ssl_runs_are_the_list_and_never_among_the_17_pooled_models():
    assert JB.SSL_RUNS == _listed() == SSL and JB.ATTN_SSL == JB.SSL_RUNS
    assert len(JB.POOL_MODELS) == 17 and not set(JB.POOL_MODELS) & set(SSL)
    assert JB.ssl_models() == [(m, m, "none", 0, 0, ("best70",)) for m in SSL]
    assert JB.ssl_models(["mtx-mpmcfm-s2"]) == [("mtx-mpmcfm-s2", "mtx-mpmcfm-s2", "none", 0, 0, ("best70",))]
    for bad in (["mtx-l188-s1"], ["mtx-mpm-s1"], ["mtx-mpmcfm-s1-smoke1"]):
        with pytest.raises(SystemExit):
            JB.ssl_models(bad)


def test_the_ssl_pooled_extraction_is_the_17_models_job_with_no_output_layer_and_a_done_guard():
    name, text = JB.pooled_ssl_spec(T, 3, "48Gi")
    assert name == "jc2bal-pooled-x-ssl-raunav" and f"name: {name}\n" in text and "completions: 3\n" in text
    assert _cases(text) == [f"{i}) MODEL={m}; RUN_DIR=/data/results/mtx_v2/{m}; RUNG=none; K=0; REG=0;;"
                            for i, m in enumerate(SSL)]
    guard = '[ -f ${RUN_DIR}/DONE ] || { echo "FATAL: ${RUN_DIR} has not finished"; exit 42; }'
    assert text.count(guard) == 1
    assert text.index("/data/results/eval/v2_pooled_bal/${MODEL}/DONE ] && ") < text.index(guard) \
        < text.index("gpu_probe.py") < text.index("extract_v2.py")
    assert "--num-reg ${REG} --checkpoints best70" in text and "--no-pooled" not in text
    assert 'nvidia.com/gpu: "1"' in text and "backoffLimitPerIndex: 1" in text and '-le 90 ]' in text
    # the supervised job, its name, count, cases and the guard aside, is the same text
    sup_name, sup = JB.pooled_spec(T, 3, "48Gi")
    assert sup_name == "jc2bal-pooled-x-raunav" and guard not in sup and len(_cases(sup)) == 17
    strip = lambda t, n, k: "\n".join(l for l in t.replace(f"name: {n}\n", "").replace(f"completions: {k}\n", "")  # noqa: E731
                                      .splitlines() if guard not in l and not re.match(r"^\s+\d+\) MODEL=", l))
    assert strip(text, name, 3) == strip(sup, sup_name, 17)


def test_the_ssl_pooled_fit_job():
    name, text = JB.pooledfit_ssl_spec(T, 3, "24Gi")
    assert name == "jc2bal-pooled-fit-ssl-raunav" and "completions: 3\n" in text and "nvidia.com/gpu" not in text
    assert _cases(text) == [f"{i}) MODEL={m};;" for i, m in enumerate(SSL)]
    assert "pooled_probe.py --model ${MODEL} --root /data/results/eval/v2_pooled_bal" in text
    assert '[ -f /data/results/eval/v2_pooled_bal/${MODEL}/DONE ] || { echo "FATAL: ${MODEL} is not extracted"; exit 42; }' in text
    sup_name, sup = JB.pooledfit_spec(T, 3, "24Gi")
    assert sup.replace(sup_name, name).replace("completions: 17", "completions: 3").splitlines()[:30] == \
        text.splitlines()[:30]


def test_the_ssl_kinds_write_their_own_jobs_named_after_the_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(JB, "OUT_DIR", tmp_path)
    assert JB.main(["--tag", T, "pooled-ssl", "pooledfit-ssl"]) == 0
    assert JB.main(["--tag", T, "pooled-ssl", "--models", "mtx-mpmcfm-s2"]) == 0
    assert JB.main(["--tag", T, "pooledfit-ssl", "--models", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "job-jc2bal-pooled-fit-mpmcfm-s2-mpmcfm-s3-raunav.yaml", "job-jc2bal-pooled-fit-ssl-raunav.yaml",
        "job-jc2bal-pooled-x-mpmcfm-s2-raunav.yaml", "job-jc2bal-pooled-x-ssl-raunav.yaml"]
    one = (tmp_path / "job-jc2bal-pooled-x-mpmcfm-s2-raunav.yaml").read_text()
    assert _cases(one) == ["0) MODEL=mtx-mpmcfm-s2; RUN_DIR=/data/results/mtx_v2/mtx-mpmcfm-s2; RUNG=none; K=0; REG=0;;"]
    with pytest.raises(SystemExit):
        JB.main(["--tag", T, "pooled-ssl", "--models", "mtx-l188-s1"])


def test_the_attentive_probe_of_the_ssl_runs_alone_gets_its_own_job():
    assert JB.attn_spec(T, 3, "64Gi", list(SSL))[0] == "jc2bal-attn-ssl-raunav"
    name, text = JB.attn_spec(T, 1, "64Gi", ["mtx-mpmcfm-s1"])
    assert name == "jc2bal-attn-mpmcfm-s1-raunav"
    assert _cases(text) == ["0) MODEL=mtx-mpmcfm-s1; RUN_DIR=/data/results/mtx_v2/mtx-mpmcfm-s1; K=0; REG=0; CKPT=best70;;"]
    assert JB.attn_spec(T, 5, "64Gi")[0] == "jc2bal-attn-raunav"          # the default list keeps its name
    assert JB.attn_spec(T, 1, "64Gi", ["mtx-mpmcfm-s1", "mtx-l188-s1"])[0] == "jc2bal-attn-raunav"


# ------------------------------------------------------------------ the curve and readout-table jobs
def test_the_ssl_curve_jobs(tmp_path, monkeypatch, capsys):
    assert not set(G.SSL_MODES) & set(G.MODES)               # MODES' specs are pinned
    monkeypatch.setattr(G, "OUT", tmp_path / "job-gallery-data-raunav.yaml")
    for mode in G.SSL_MODES:
        assert G.main(["--tag", T, "--mode", mode, "--storage-line", "90"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["job-readout-pairs188-ssl-ft-raunav.yaml",
                                                          "job-readout-pairs188-ssl-raunav.yaml"]
    ms = " ".join(SSL)
    a = (tmp_path / "job-readout-pairs188-ssl-raunav.yaml").read_text()
    assert [l.strip() for l in a.splitlines() if "experiments/" in l and "python3" in l] == [
        f"python3 experiments/FT/roc_points.py pairs188 --mode pooled --models {ms} --out-dir {G.ROC}/pairs188_pooled",
        f"python3 experiments/FT/roc_points.py pairs188 --mode attn --models {ms} --out-dir {G.ROC}/pairs188_attn",
        f"python3 experiments/FT/roc_points.py probes --family pairs --probs-root {G.POOL_BAL}/fits_probs "
        f"--fits-root {G.POOL_BAL}/fits --files jc2bal_pairs_bb_vs_cc --models {ms} --out-dir {G.ROC}/pairs_pooled_ssl",
        f"python3 experiments/EVAL/readout_table.py --out {G.READOUT_SSL}"]
    for m in SSL:
        assert f"{G.POOL_BAL}/fits/{m}.json" in a and f"/data/results/eval/v2_attn/{m}/metrics.json" in a
    assert f"echo done > {G.ROC}/pairs_pooled_ssl/DONE" in a and 'memory: "16Gi"' in a and '-le 90 ]' in a
    b = (tmp_path / "job-readout-pairs188-ssl-ft-raunav.yaml").read_text()
    assert [l.strip() for l in b.splitlines() if "experiments/" in l and "python3" in l] == [
        f"python3 experiments/FT/roc_points.py pairs188 --mode ft --models {ms} --out-dir {G.ROC}/pairs188_ft_ssl",
        f"python3 experiments/EVAL/readout_table.py --out {G.READOUT_SSL}"]
    assert "/data/results/ft_v2/ssl/ssl_metrics.json" in b
    # the folders the curves go to are the ones the readout table reads for its self-supervised row
    assert {d for _m, d in G.PAIRS188_SSL} | {"pairs188_ft_ssl"} == set(RT.SSL_DIRS.values())
    with pytest.raises(SystemExit):
        G.main(["--tag", T, "--mode", "pairs188-ssl", "--models", SSL[0]])


# ------------------------------------------------------------------ the readout table's self-supervised row
def _doc(model):
    return {"model": model, "curves": {}}


def test_the_readout_table_takes_the_ssl_row_only_when_every_run_is_scored(tmp_path):
    assert RT.SSL_RUNS == list(SSL) and "class token" not in RT.SSL_DIRS
    assert RT.ssl_docs("mean token", tmp_path) == (None, None)               # no folder
    d = tmp_path / "pairs188_pooled"
    d.mkdir()
    (d / "mtx-mpmcfm-s1.json").write_text(json.dumps(_doc("mtx-mpmcfm-s1")))
    assert RT.ssl_docs("mean token", tmp_path) == (None, None)               # no DONE
    (d / "DONE").touch()
    docs, note = RT.ssl_docs("mean token", tmp_path)
    assert docs is None and "mtx-mpmcfm-s1" in note and "row left out" in note
    for m in SSL[1:]:
        (d / f"{m}.json").write_text(json.dumps(_doc(m)))
    docs, note = RT.ssl_docs("mean token", tmp_path)
    assert note is None and list(docs) == list(SSL) and docs["mtx-mpmcfm-s2"]["model"] == "mtx-mpmcfm-s2"
    assert RT.ssl_docs("class token", tmp_path) == (None, None)
    assert RT.ssl_docs("attentive", tmp_path) == (None, None)                # its own folder, not there


def test_the_ssl_fine_tuned_accuracy_is_the_ssl_readout_and_the_gap_is_per_seed():
    class RP:
        SSL_FT_METRICS = staticmethod(lambda: {"cells": {"leg_jc2b/mpmcfm-s2/N1000000/s1": {"accuracy": 0.41}}})
    assert RT.accuracy(RP, "fine-tuned", "mtx-mpmcfm-s2", {}) == 0.41
    st = RT.stats({m: 40.0 + i for i, m in enumerate(SSL)}, {1: 42.0, 2: 42.0, 3: 43.0})
    assert st["gap"] == pytest.approx(((40 - 42) + (41 - 42) + (42 - 43)) / 3)

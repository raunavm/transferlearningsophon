"""The rehearsal of the self-supervised evaluation on small samples (scripts/ssl_rehearsal.py) runs the builders' own
scripts, writes only to its scratch folder, and changes nothing outside a rehearsal."""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHA = "0" * 40


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load("ssl_rehearsal", "scripts/ssl_rehearsal.py")


def _budget(monkeypatch, on):
    monkeypatch.setenv("TLS_SSL_REHEARSAL", str(ROOT / R.SCHEDULE)) if on else monkeypatch.delenv("TLS_SSL_REHEARSAL", raising=False)
    return _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")


def test_without_the_switch_the_builder_is_unchanged(monkeypatch):
    b = _budget(monkeypatch, False)
    assert b.SSL_REHEARSAL == {} and {(c["task"], c["n"]) for c in b.ssl_ext_cells()} == set(b.SSL_SEARCH_EXT)
    for c in b.ssl_search_cells():
        s = b.sizes_cell(c["task"], c["init"], c["n"], 1, c["lr"], b.SSL_SEARCH_ROOT)
        assert {k: c[k] for k in ("epochs", "spe", "val", "patience")} == {k: s[k] for k in ("epochs", "spe", "val", "patience")}
        assert (b.ssl_steps(c["n"]), b.ssl_check(c["n"])) == (b.sizes_steps(c["n"]), b.sizes_check(c["n"]))


def test_the_switch_changes_the_self_supervised_cells_alone(monkeypatch):
    a, b, d = _budget(monkeypatch, False), _budget(monkeypatch, True), json.loads((ROOT / R.SCHEDULE).read_text())
    assert a.fixed_cells({1_000_000}) == b.fixed_cells({1_000_000}) and a.sizes_row_cells() == b.sizes_row_cells()
    for x, y in zip(a.ssl_search_cells(), b.ssl_search_cells()):
        assert y == {**x, "epochs": d["steps"] // d["check"], "spe": d["check"] * b.BATCH, "val": d["val"]}
    assert all(b.ssl_row_rate(t, n) for t in b.SSL_TASKS for n in b.SSL_SIZES) and len(b.ssl_readout_cells()) == 48


def test_every_step_is_the_builders_script(monkeypatch):
    """Undoing the declared replacements gives back the text the builder wrote."""
    monkeypatch.delenv("TLS_SSL_REHEARSAL", raising=False)
    for group, (*_x, jobs) in R.GROUPS.items():
        got = [s for s in R.steps(group, "REF")]
        want = [R.script_of(d)[0] for argv, part in jobs for d in R.built(argv, part).values()]
        for text in want:
            if "best70_ssl\n" in text and "samples_for ()" in text:
                for old, new in R.FULL_LINES:
                    assert text.count(old) == 1
                    text = text.replace(old, new)
            if "MEANTOKEN" in text:
                text = re.sub(*R.JC1_LINE, text)
            assert any(s == text.replace(R.TAG, "REF") for _n, s, _e in got), group
        assert len({n for n, *_ in got}) == len(got)


def test_pods_mount_the_scratch_folder_as_data():
    for group, (gpu, cpu, mem, deadline, _j) in R.GROUPS.items():
        d = yaml.safe_load(R.spec(group, SHA, "true", gpu, cpu, mem, deadline))
        c, = d["spec"]["template"]["spec"]["containers"]
        assert c["volumeMounts"][0] == {"name": "data", "mountPath": "/data", "subPath": "results/eval/ssl_proof_1222/root"}
        assert d["spec"]["backoffLimit"] == 1 and "raunav" in d["metadata"]["name"]
        assert ("nvidia.com/gpu" in c["resources"]["requests"]) == gpu


def test_the_builders_leave_no_spec_behind():
    git = lambda: subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout      # noqa: E731
    before = git()
    R.built([R.JB, "--tag", R.TAG, "pooled-ssl", "--models", *R.SSL], "")
    assert git() == before


def test_the_controls_take_the_self_supervised_job():
    text = R.control_tokens("REF")[0][1]
    assert "--rung none" not in text.split("case")[0] and "MODEL=mtx-ctl188-s1" in text and "K=0; REG=0" in text
    assert os.path.exists(ROOT / "experiments/EVAL/ssl_path_control.py") and "ssl_path_control.py" in R.CONTROL
    assert sys.modules["build_jc2bal_jobs"].SSL_RUNS == tuple(R.SSL)


def test_the_table_pod_builds_the_named_commit_not_its_own_clone():
    (a, pull, _e), (b, build, _f) = R.table_steps("1" * 40)
    assert (a, b) == ("pull-11111111", "build-11111111")
    assert R.REPO.removesuffix(".git") + " " + "1" * 40 in pull and R.REPO not in pull      # the pod reads R.REPO from its clone
    T = _load("ssl_table_rehearsal", "experiments/EVAL/ssl_table_rehearsal.py")
    ours = ("budget/ssl_metrics.json", "linprobe/pooled/mtx-mpmcfm-s1.json", "meantoken/jc1/mtx-mpmcfm-s1.json", "attn/mtx-mpmcfm-s3.json", "xbx_ssl_v5/xbs/mtx-mpmcfm-s2.json",
            "curves_v2/pairs188_ft_ssl/mtx-mpmcfm-s1.json", "bootstrap_ssl/ft_jc2bal_N1000000.json", "budget/ft_attempts_ssl.json")
    others = ("budget/fixed_metrics.json", "attn/mtx-l188-s1.json", "curves_v2/pairs188_pooled/mtx-l188-s1.json", "index.json",
              "bootstrap/l3_v5/probe_jc2bal_N1000000.json", "linprobe/fits_v5/mtx-l188-s1.json")
    assert all(T.OURS.fullmatch(f) for f in ours) and not any(T.OURS.fullmatch(f) for f in others)


def test_the_bootstraps_keep_their_cpu_model():
    """Their script stops on another CPU, so the pod takes the node expressions the builder writes."""
    for group in ("scores", "finetuned"):
        keys = [e["key"] for e in R.pins(group)]
        assert keys.count("kubernetes.io/hostname") == 1 and "feature.node.kubernetes.io/cpu-model.id" in keys, (group, keys)
    assert R.pins("fits") == [] and R.pins("table") == []


def test_the_gpu_pod_keeps_off_every_node_a_builder_keeps_off(tmp_path, monkeypatch):
    """22 Dec: the resonance jobs name k8s-haosu-12, the rehearsal's pod did not, and its GPU stopped answering there."""
    off = R.bad_nodes("tokens")
    assert "k8s-haosu-12.sdsc.optiputer.net" in off
    monkeypatch.setattr(R, "OUT_DIR", tmp_path)
    monkeypatch.setattr(R.ssl_guards, "missing", lambda commit: [])     # SHA is an older commit; the guards have their own test
    R.main(["--commit", SHA, "tokens"])
    d = yaml.safe_load((tmp_path / "job-ssl-proof-tokens-raunav.yaml").read_text())
    t, = d["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    named, = [e["values"] for e in t["matchExpressions"] if e["operator"] == "NotIn"]
    assert set(off) <= set(named) and len(named) == len(set(named))


def test_without_a_gpu_only_the_gpu_test_changes(tmp_path, monkeypatch):
    texts = [s for _n, s, _e in R.steps("tokens", "REF") if "gpu_ok ()" in s]
    assert texts and all(s.count(R.GPU_TEST) == 1 for s in texts)
    monkeypatch.setattr(R, "OUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="lacks checks"):              # a commit without the guards is not rehearsed
        R.main(["--commit", SHA, "--no-gpu", "tokens"])
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(R.ssl_guards, "missing", lambda commit: [])
    R.main(["--commit", SHA, "--no-gpu", "tokens"])
    d = yaml.safe_load((tmp_path / "job-ssl-proof-tokens-raunav.yaml").read_text())
    c, = d["spec"]["template"]["spec"]["containers"]
    assert "nvidia.com/gpu" not in c["resources"]["requests"] and not any(x in c["args"][0] for x in (R.GPU_TEST, "gpu_probe"))
    R.main(["--commit", SHA, "--no-gpu", "jc1-x"])
    c, = yaml.safe_load((tmp_path / "job-ssl-proof-jc1-x-raunav.yaml").read_text())["spec"]["template"]["spec"]["containers"]
    assert "nvidia.com/gpu" not in c["resources"]["requests"] and "gpu_probe" not in c["args"][0]


def test_every_self_supervised_job_names_its_runtime():
    """The image by digest and pyarrow at one version, as the supervised refits: a moved tag or a new release stops nothing
    otherwise."""
    L = _load("build_mtx_launch", "scripts/build_mtx_launch.py")
    seen = set()        # the groups of the second run repeat jobs
    for *_x, jobs in R.GROUPS.values():
        for argv, part in jobs:
            for name, d in R.built(argv, part).items():
                c, = d["spec"]["template"]["spec"]["containers"]
                assert c["image"] == L.V2_IMAGE, name
                for line in re.findall(r"pip install[^\n]*", c["args"][0]):
                    assert "pyarrow" not in line or L.V2_PYARROW in line, (name, line)
                seen.add(name)
    assert len(seen) == 30
    assert L.pin_runtime("pip install -q pyarrow==25.0.1 scikit-learn\nimport pyarrow") == "pip install -q pyarrow==25.0.1 scikit-learn\nimport pyarrow"


def test_the_large_sample_steps_read_their_own_index():
    names = [n for n, _s, _e in R.steps("large", "REF")]
    assert names == ["pairs-scores", "pairs-rejection", "pairs-jets"]
    d = yaml.safe_load(R.spec("large", SHA, "true", *R.GROUPS["large"][:4]))
    m = d["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert m[1:4] == R.LARGE_MOUNTS and all(x["subPath"].startswith("results/eval/ssl_proof_1222/root/large_b/") for x in m[1:4])
    assert "stage_ssl_rehearsal.py --root /data/results/eval/ssl_proof_1222/root large\n" in R.stage_spec("REF", SHA, "large", "stage-large")


def test_the_control_alone_and_its_tolerance():
    """One float16 step at the value's own size is the stored arrays' rounding; two steps are not."""
    assert [n for n, _s, _e in R.steps("control", "REF")] == ["control-pooled-x.0", "control-pooled-x.1", "control-counts"]
    assert "stage_ssl_rehearsal.py --root /data/results/eval/ssl_proof_1222/root untrained\n" in R.stage_spec("REF", SHA, "untrained", "stage-untrained")
    c = _load("ssl_path_control", "experiments/EVAL/ssl_path_control.py")
    a = np.array([100.0, 1.0, 0.0], np.float16)
    assert c.beyond_step(a, a + np.array([0.0625, 0, 0], np.float16)) <= 0 < 0.06 < c.beyond_step(a, a + np.array([0.125, 0, 0], np.float16))
    assert set(c.CONTROLS) == set(R.CONTROLS)


def test_the_fine_tuning_runs_on_the_builders_gpus():
    """22 Dec: the rows' pod took an 11 GB card, which the real jobs do not use, and ran out of memory."""
    for group in ("search", "rows", "full"):
        e, = R.pins(group)
        assert e["key"] == "nvidia.com/gpu.product" and "Tesla-V100-SXM2-32GB" in e["values"] and not any("2080" in v for v in e["values"])
    assert R.pins("tokens") == []


def test_the_control_counts_the_jets_that_change_class():
    c = _load("ssl_path_control", "experiments/EVAL/ssl_path_control.py")
    q = np.array([[1, 1, 0], [2, 1, 0], [0, 3, 3], [5, 0, 0]], np.float16)      # two ties; the first of the tied is taken
    z = np.array([[1, 1.25, 0], [2, 2.5, 0], [0, 3, 3.5], [5, 0, 0]], np.float32)
    o = c.other_class(z, q, np.array([1, 0, 0, 0]))
    assert (o["jets"], o["right_in_new_only"], o["right_in_stored_only"], o["ties_in_stored"]) == (3, 1, 1, 2)
    assert (o["jets_without_a_tie_in_stored"], o["largest_gap_in_new"], o["new_equal_to_stored"]) == (1, 0.5, False)
    assert o["rows_label_new_stored_gap"][1] == [1, 0, 1, 0, 0.5]


def test_every_run_has_a_passing_jet_in_the_picked_pairs():
    s = _load("stage_ssl_rehearsal", "experiments/EVAL/stage_ssl_rehearsal.py")
    row, side = np.arange(100), np.repeat([1, 0], 50)
    x = np.where(side == 1, 1.0, 0.0)
    x[90] = 2.0        # the one background jet this run passes lies beyond the plain ones
    got = s.pick(row, side, [x], 10, 5)
    assert got.tolist() == [*range(10), *range(50, 55), 90]


def test_a_second_run_writes_beside_the_first(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT_DIR", tmp_path)
    monkeypatch.setattr(R.ssl_guards, "missing", lambda sha: [])      # SHA is no commit
    for extra in ([], ["--again"]):
        R.main(["--commit", SHA, *extra, "attn"])
        d = yaml.safe_load((tmp_path / "job-ssl-proof-attn-raunav.yaml").read_text())
        m = [x for x in d["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] if x["name"] == "data"]
        assert m[1:] == (R.AGAIN if extra else []) and all(x["subPath"].startswith(R.SCRATCH) for x in m)
    fresh = [x["mountPath"] for x in R.AGAIN if "/again/" in x["subPath"]]
    assert "/data/results/ft_v2/best70_ssl" in fresh and "/data/results/eval/v2_attn/mtx-mpmcfm-s3" in fresh and "/data/steps" in fresh


def test_the_jetclass_mean_token_step_and_its_control():
    """Step 5b: the builder's two jobs and the same for the 188-class run in the self-supervised form, on the small split."""
    x, f = R.steps("jc1-x", "REF"), R.steps("jc1-fit", "REF")
    assert [n for n, *_ in x] == ["meantoken-x-ctl188-s1", "meantoken-x-mpmcfm-s1.0"]
    assert [n for n, *_ in f] == ["meantoken-fit-ctl188-s1", "meantoken-fit-mpmcfm-s1.0", "jc1-known"]
    for (_n, c, _e), (_m, s, _g) in zip(x, x[1:]):
        assert c == s.replace("mtx-mpmcfm-s1", "mtx-ctl188-s1") and "RUN_DIR=/data/results/mtx_v2/mtx-ctl188-s1" in c
        assert "jc1 train_N4096 /data/finetune/jc1/train_N1000000_s1.parquet" in s
    assert "--no-class-check --labels-of mtx-l188-s1" in f[0][1] and "train_N1000000" not in f[1][1]
    d = yaml.safe_load(R.spec("jc1-fit", SHA, "true", *R.GROUPS["jc1-fit"][:4]))
    m = d["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert m[1:3] == R.STORED and all(v["readOnly"] for v in R.STORED)
    c = _load("ssl_jc1_control", "experiments/EVAL/ssl_jc1_control.py")
    assert c.test_rows(200, 40).tolist() == [10 * k + i for k in range(20) for i in range(2)]

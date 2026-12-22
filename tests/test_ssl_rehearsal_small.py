"""The rehearsal of the self-supervised evaluation on small samples (scripts/ssl_rehearsal.py) runs the builders' own
scripts, writes only to its scratch folder, and changes nothing outside a rehearsal."""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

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
    assert b.SSL_REHEARSAL == {} and b.SSL_SEARCH_EXT == {} and b.SSL_ROW_RATE == {}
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

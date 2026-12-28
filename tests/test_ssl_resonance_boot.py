"""The self-supervised runs' resonance benchmark and test-jet bootstraps (-ca 2026-12-21, B1 and C6):
scripts/build_xbx_jobs.py --ssl-tag (extraction with the pooled token kept, CPU linear probe on it),
experiments/XBS/fit_xbx.py --readout pooled, scripts/build_boot_tests_jobs.py --ssl, and paired_bootstrap.py reading the
attentive probe's logits for the argmax share alone."""
import hashlib
import importlib.util
import json
import pathlib
import subprocess

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAG = "mtx-s9.99"
SSL = [ln.strip() for ln in (ROOT / "configs/arms/v2_ssl_runs.txt").read_text().splitlines()
       if ln.strip() and not ln.startswith("#")]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


XB = _load("build_xbx_jobs_ssl_t", "scripts/build_xbx_jobs.py")
BT = _load("build_boot_tests_jobs_ssl_t", "scripts/build_boot_tests_jobs.py")


@pytest.fixture(autouse=True)
def _any_tag(monkeypatch):
    """These tests build at tags that do not exist (the tag's own check: tests/test_ssl_guards.py)."""
    import ssl_guards
    monkeypatch.setattr(ssl_guards, "check", lambda *a: None)


def _script(text):
    return yaml.safe_load(text)["spec"]["template"]["spec"]["containers"][0]["args"][0]


# ------------------------------------------------------------------ B1: build_xbx_jobs --ssl-tag
def test_the_ssl_runs_are_the_files_and_never_in_the_paper_build():
    assert len(SSL) == 3 and XB.ssl_models() == [(m, m, "L188", 0, 0, "best70") for m in SSL]
    assert not any("mpmcfm" in m for m, *_ in XB.models())
    assert not any("mpmcfm" in n for n in XB.build())
    on_disk = {p.name for p in (ROOT / "experiments/XBS/k8s").glob("*.yaml")}
    assert not any("-ssl-" in n for n in on_disk)          # SSL specs go to k8s/ssl/, never beside build()'s


def test_the_ssl_build_is_one_extraction_and_one_cpu_fit_per_run(tmp_path):
    specs = XB.build_ssl(TAG)
    stems = [m.removeprefix("mtx-") for m in SSL]
    assert sorted(specs) == sorted([f"job-xbx-ihep-ssl-x-{s}-raunav.yaml" for s in stems]
                                   + [f"job-xbx-ihep-ssl-fit-{s}-raunav.yaml" for s in stems])
    for name, text in specs.items():
        d = yaml.safe_load(text)
        assert d["metadata"]["name"] == name.removeprefix("job-").removesuffix(".yaml")
        assert f'--branch "{TAG}"' in text and f"-le {XB.IHEP_LINE} ]" in text and XB.GUARD not in text
        assert all(n in text for n in XB.IHEP_BAD_NODES)
        req = XB.IHEP_REQ["x" if "-ssl-x-" in name else "fit"]
        assert text.count(f'memory: "{req["memory"]}", cpu: "{req["cpu"]}"') == 2
        assert ("nvidia.com/gpu" in text) == ("-ssl-x-" in name)
        f = tmp_path / f"{name}.sh"
        f.write_text(_script(text))
        assert subprocess.run(["bash", "-n", str(f)], capture_output=True).returncode == 0, name


@pytest.mark.parametrize("model", SSL)
def test_the_extraction_keeps_the_pooled_token_and_waits_for_the_run(model):
    s = _script(XB.build_ssl(TAG)[f"job-xbx-ihep-ssl-x-{model.removeprefix('mtx-')}-raunav.yaml"])
    assert "--no-pooled" not in s and "--rung none" in s and "--num-classes 0 --num-reg 0 --checkpoints best70" in s
    assert f"--run-dir /data/results/mtx_v2/{model} " in s
    done = s.index(f"[ -f /data/results/mtx_v2/{model}/DONE ] ||")
    assert done < s.index("extract () {") and "exit 42" in s[done:s.index("\n", done)]
    for sig in XB.IHEP_SIGNALS:                                     # both samples, their closure, the QCD jets once
        assert f"{XB.CLOSURE_ROOT}/{sig}/PASS" in s and s.count(f"extract {sig}/") == 3
    assert s.count("extract qcd/eval") == 1 and f"OUT={XB.EX_ROOT}/{model}/$1" in s


@pytest.mark.parametrize("model", SSL)
def test_the_fit_is_the_v5_linear_probe_on_the_pooled_token_in_its_own_folder(model):
    s = _script(XB.build_ssl(TAG)[f"job-xbx-ihep-ssl-fit-{model.removeprefix('mtx-')}-raunav.yaml"])
    assert XB.FITS_SSL not in (XB.FITS, XB.FITS_IHEP, "/data/results/eval/xbx/fits_ihep_v5")
    for sig in XB.IHEP_SIGNALS:
        line = next(ln for ln in s.splitlines() if f"--out {XB.FITS_SSL}/{sig}" in ln)
        assert line.strip().startswith("--signals") and "--linear-only --grid v5 --readout pooled" in line
        assert f"{XB.window_arg(XB.MX)} --mx {XB.MX:g}" in line
        assert f"[ -f {XB.FITS_SSL}/{sig}/{model}.json ] ||" in s
        for part in ("train", "val", "eval"):
            assert f"{XB.EX_ROOT}/{model}/{sig}/{part}/best70/manifest.json ] || {{" in s
    assert f"{XB.EX_ROOT}/{model}/qcd/eval/best70/manifest.json ] || {{" in s
    assert s.index("manifest.json") < s.index("fit_xbx.py")


# ------------------------------------------------------------------ B1: fit_xbx --readout pooled
F = _load("fit_xbx_ssl_t", "experiments/XBS/fit_xbx.py")
W = (150.0, 230.0)


def _split(d, x_cls, x_pool, y, msd, ckpt):
    d.mkdir(parents=True)
    np.save(d / "features.npy", x_cls.astype(np.float16))
    np.save(d / "pooled.npy", x_pool.astype(np.float16))
    np.save(d / "label188.npy", y.astype(np.int16))
    np.save(d / "rows.npy", np.arange(y.size))
    np.savez(d / "observers.npz", jet_pt=np.full(y.size, 500.0), jet_eta=np.zeros(y.size), jet_sdmass=msd)
    (d / "manifest.json").write_text(json.dumps({
        "n_feature_rows": int(y.size), "n_stream": int(y.size), "has_head": False,
        "checkpoint": str(ckpt), "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}))


def _ssl_model(tmp_path):
    """A model whose class token is noise and whose pooled token separates the signal."""
    rng = np.random.default_rng(0)
    ckpt = tmp_path / "net_epoch-75_state.pt"
    ckpt.write_bytes(b"ssl")
    md = tmp_path / "xbx" / "mtx-mpmcfm-s1"
    shift = np.r_[np.full(8, 1.0), np.zeros(120)]
    jets = lambda n, cls: (rng.normal(0, 1, (n, 128)), rng.normal(0, 1, (n, 128)) + cls * shift)  # noqa: E731
    for part, n in (("train", 1000), ("val", 400)):
        (cs, ps), (cb, pbk) = jets(n, 1), jets(n, 0)
        y = np.r_[np.ones(n), np.zeros(n)]
        _split(md / "xbb" / part / "best70", np.r_[cs, cb], np.r_[ps, pbk], y, rng.uniform(50, 300, 2 * n), ckpt)
    c, p = jets(3000, 1)
    _split(md / "xbb" / "eval" / "best70", c, p, np.ones(3000), rng.uniform(50, 300, 3000), ckpt)
    c, p = jets(20000, 0)
    _split(md / "qcd" / "eval" / "best70", c, p, np.zeros(20000), rng.uniform(50, 300, 20000), ckpt)
    return md


def test_the_pooled_readout_fits_the_mean_token_and_the_class_readout_the_class_token(tmp_path):
    pytest.importorskip("torch")
    md = _ssl_model(tmp_path)
    pooled = F.fit_signal(md, "xbb", "best70", W, (), linear_only=True, readout="pooled")
    cls = F.fit_signal(md, "xbb", "best70", W, (), linear_only=True)
    assert pooled["linear"]["auc"] > 0.9 and 0.4 < cls["linear"]["auc"] < 0.6
    assert "head" not in pooled and "zero_shot_xbb" not in pooled
    # the build's analytic test-sample term (mlst_results xbx_side) needs these of every read-out it scores
    for k in ("curve", "eps_s_at_star", "n_s", "n_b"):
        assert k in pooled["linear"]


def test_a_pooled_split_of_the_wrong_shape_is_refused(tmp_path):
    md = _ssl_model(tmp_path)
    np.save(md / "xbb" / "eval" / "best70" / "pooled.npy", np.zeros((10, 128), np.float16))
    with pytest.raises(SystemExit, match="pooled.npy"):
        F.load(md / "xbb" / "eval" / "best70", "pooled")


def test_the_pooled_readout_is_the_linear_probe_alone_and_recorded(tmp_path):
    pytest.importorskip("torch")
    md = _ssl_model(tmp_path)
    base = ["model", "--root", str(md.parent), "--model", md.name, "--signals", "xbb", "--checkpoint", "best70",
            "--window", "150", "230", "--mx", "200", "--readout", "pooled"]
    with pytest.raises(SystemExit, match="--linear-only"):
        F.main(base + ["--out", str(tmp_path / "a")])
    F.main(base + ["--linear-only", "--grid", "v5", "--out", str(tmp_path / "b")])
    doc = json.loads((tmp_path / "b" / f"{md.name}.json").read_text())
    assert doc["readout"].startswith("pooled") and doc["linear_only"] and doc["grid"] == "v5"
    assert doc["signals"]["xbb"]["linear"]["auc"] > 0.9
    # the record names the checkpoint its features came from (v2_ssl.identity compares it with the run's)
    assert doc["checkpoint_sha256"] == hashlib.sha256((tmp_path / "net_epoch-75_state.pt").read_bytes()).hexdigest()


def test_a_fit_on_splits_of_two_checkpoints_is_refused(tmp_path):
    md = _ssl_model(tmp_path)
    f = md / "qcd" / "eval" / "best70" / "manifest.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "checkpoint_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="2 checkpoints"):
        F.main(["model", "--root", str(md.parent), "--model", md.name, "--signals", "xbb", "--checkpoint", "best70", "--window",
                "150", "230", "--mx", "200", "--readout", "pooled", "--linear-only", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------ C6: paired_bootstrap on the attentive logits
PB = _load("paired_bootstrap_ssl_t", "experiments/STATS/paired_bootstrap.py")


def test_logits_give_the_probabilities_accuracy_and_only_with_headline_only(tmp_path):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 5, 2000)
    paths = {}
    for k in (1, 2, 3):
        z = rng.normal(size=(y.size, 5))
        z[np.arange(y.size), y] += k * 0.5
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        np.savez(tmp_path / f"p{k}.npz", rows=np.arange(y.size), y=y, p=p)
        np.savez(tmp_path / f"z{k}.npz", rows=np.arange(y.size), y=y.astype(np.int16), logits=z.astype(np.float16))
        paths[k] = z.astype(np.float16)
    common = ["--headline-only", "--b", "20", "--diff", "d=a1/a2,a3"]
    PB.main([f"--model=a{k}={tmp_path}/p{k}.npz" for k in (1, 2, 3)] + common + ["--out", str(tmp_path / "p.json")])
    PB.main([f"--model=a{k}={tmp_path}/z{k}.npz" for k in (1, 2, 3)] + common + ["--out", str(tmp_path / "z.json")])
    p, z = (json.loads((tmp_path / f"{n}.json").read_text()) for n in ("p", "z"))
    for k in (1, 2, 3):
        acc = np.mean(paths[k].astype(np.float64).argmax(1) == y)
        assert z["models"][f"a{k}"]["accuracy"]["value"] == pytest.approx(acc)
    assert z["diffs"]["d"]["accuracy"]["boot_sd"] > 0
    with pytest.raises(SystemExit, match="headline-only"):
        PB.main([f"--model=a1={tmp_path}/z1.npz", "--b", "5", "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="headline-only"):
        PB.main([f"--model=a1={tmp_path}/z1.npz", "--headline", "--b", "5", "--out", str(tmp_path / "y.json")])


# ------------------------------------------------------------------ C6: build_boot_tests_jobs --ssl
def test_the_ssl_runs_are_build_jc2bal_jobs_ssl_models():
    assert BT.ssl_models() == SSL


@pytest.mark.parametrize("kind", ("pooled", "attn"))
def test_the_ssl_frozen_jobs_read_their_readout_and_write_outside_the_pulled_folders(kind, tmp_path):
    text = BT.ssl_spec(TAG, "16Gi", kind)
    s = _script(text)
    assert f"name: boot-ssl-{kind}-raunav\n" in text and "nvidia.com/gpu" not in text and f'--branch {TAG} ' in text
    assert not BT.SSL_BOOT.startswith("/data/results/bootstrap/")
    ins = BT.ssl_inputs(kind)
    for out, (task, d, flags) in ins.items():
        assert out.startswith(BT.SSL_BOOT + "/") and f"[ -e {out} ] ||" in s and task == "npz"
        assert list(d)[:3] == SSL and all(f"--model {m}={p}" in s for m, p in d.items())
        arms = BT.SSL_ATTN_ARMS if kind == "attn" else BT.SSL_ARMS
        for a in arms:
            assert f"--diff {BT.dname('ssl', a)}={','.join(SSL)}/{','.join(BT.models(a))}" in flags
        assert "--headline-only" in flags or "--headline --r90" in flags
    if kind == "pooled":
        assert {pathlib.Path(o).name for o in ins} == {"pooled_jc2bal_N1000000.json", "pooled_jc2bal_pairs_bb_vs_cc.json"}
        assert all(p.startswith("/data/results/eval/v2_pooled_bal/fits_probs/") for _, d, _ in ins.values() for p in d.values())
    else:
        (_, d, _), = ins.values()
        assert all(p.endswith("/test_logits.npz") and p.startswith("/data/results/eval/v2_attn/") for p in d.values())
        assert "initbn-s1" in d
    assert s.index("all inputs present") < s.index("paired_bootstrap.py")
    f = tmp_path / "x.sh"
    f.write_text(s)
    assert subprocess.run(["bash", "-n", str(f)], capture_output=True).returncode == 0


def test_the_ssl_finetuned_job_waits_for_its_settled_row_and_reads_the_logit_cells(monkeypatch):
    orig = BT._load

    def unsettled(name, rel):
        m = orig(name, rel)
        if name == "build_ft_budget_jobs":
            monkeypatch.setattr(m, "SSL_ROW_RATE", {})
        return m

    monkeypatch.setattr(BT, "_load", unsettled)
    with pytest.raises(SystemExit, match="not settled"):
        BT.ssl_spec(TAG, "16Gi", "ft")

    def settled(name, rel):
        m = orig(name, rel)
        if name == "build_ft_budget_jobs":
            monkeypatch.setitem(m.SSL_ROW_RATE, ("jc2b", 1_000_000), "1e-4")
        return m

    monkeypatch.setattr(BT, "_load", settled)
    (out, (task, cells, flags)), = BT.ssl_inputs("ft").items()
    assert task == "jc2b" and out == f"{BT.SSL_BOOT}/ft_jc2bal_N1000000.json"
    assert cells["mtx-mpmcfm-s1"].endswith("/ssl_search/leg_jc2b/mpmcfm-s1_lr1e-4/N1000000/s1")
    assert cells["mtx-mpmcfm-s2"].endswith("/ssl/leg_jc2b/mpmcfm-s2/N1000000/s1")
    sup = BT.ftfix_cells("jc2b", 1_000_000, True)
    assert all(cells[m] == sup[m] for a in BT.SSL_ARMS for m in BT.models(a)) and all(m in cells for m in BT.SCRATCH)
    assert "--diff ssl-scratch=" in flags and "--headline-only" in flags
    s = _script(BT.ssl_spec(TAG, "16Gi", "ft"))
    assert f"{cells['mtx-mpmcfm-s3']}/DONE" in s and f"{cells['mtx-mpmcfm-s3']}/features/logits.npy" in s
    assert "--task jc2b" in s and "nvidia.com/gpu" not in s


def test_the_ssl_option_names_its_job(tmp_path, monkeypatch):
    monkeypatch.setattr(BT, "ROOT", tmp_path.parent)
    monkeypatch.setattr(BT, "OUT_DIR", tmp_path)
    assert BT.main(["--tag", TAG, "--ssl", "pooled"]) == 0
    assert (tmp_path / "job-boot-ssl-pooled-raunav.yaml").read_text() == BT.ssl_spec(TAG, "16Gi", "pooled")

"""The mean-particle-token probes of the resonance and JetClass tasks (scripts/build_meantoken_jobs.py,
experiments/EVAL/pooled_jc1.py; user 2026-12-21, item 4)."""
import importlib.util
import json
import pathlib
import subprocess

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = "mtx-s9.99"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("build_meantoken_jobs", "scripts/build_meantoken_jobs.py")
P = _load("pooled_jc1", "experiments/EVAL/pooled_jc1.py")


def _script(text):
    body = text.split("        - |\n")[1].split("        resources:")[0]
    return "\n".join(l[10:] for l in body.splitlines())


def test_models_and_vocabulary():
    r = B.rows()
    assert [m[0] for m in r] == list(B.JB.POOL_MODELS) and len(r) == 17
    assert {m[4] for m in r} == {188, 162, 43, 17} and all(m[5] == 0 for m in r)
    assert B.rows(("mtx-mpmcfm-s1",))[0][3:] == ("none", 0, 0)
    for bad in ("mtx-l162mass-s1", "mtx-flavf0-s1", "init-s1"):
        with pytest.raises(SystemExit):
            B.rows((bad,))


def test_the_specs_run_the_paper_recipe_on_the_pooled_token():
    for mk in (B.x_spec, B.fit_spec):
        name, text = mk(T, 5, "48Gi")
        assert "completions: 17" in text and "raunav" in name and "-le 90 ]" in text and f"--branch {T} " in text
        assert subprocess.run(["bash", "-n"], input=_script(text), text=True).returncode == 0
    x, f = B.x_spec(T, 5, "48Gi")[1], B.fit_spec(T, 5, "48Gi")[1]
    assert "--no-pooled" not in x and 'nvidia.com/gpu: "1"' in x and "nvidia.com/gpu" not in f
    assert x.count("--checkpoints best70") == 2 and B.LPJ.DATASETS["jc1"][1] in x
    # JetClass's config has no genjet_sdmass: extract_v2.py's default observers stop it (22 Dec)
    assert x.count("--observers jet_pt jet_eta jet_sdmass") == 2
    assert f.count("--linear-only --grid v5 --readout pooled") == 2 and "--window 150 230 --mx 200" in f
    assert "/data/results/eval/xbx/" not in x + f       # nothing of the class-token folders is written


def test_ssl_runs_take_jetclass_only():
    with pytest.raises(SystemExit):
        B.x_spec(T, 1, "48Gi", ("mtx-mpmcfm-s1",))
    x = B.x_spec(T, 1, "48Gi", ("mtx-mpmcfm-s1",), ("jc1",))[1]
    f = B.fit_spec(T, 1, "48Gi", ("mtx-mpmcfm-s1",), ("jc1",))[1]
    assert "xbb/train" not in x and "[ -f ${RUN_DIR}/DONE ]" in x and "--no-class-check" in f and "fits_xbx" not in f


def _split(d, y, cls, pool, sha="a"):
    d.mkdir(parents=True)
    np.save(d / "features.npy", cls.astype(np.float16)); np.save(d / "pooled.npy", pool.astype(np.float16))
    np.save(d / "label188.npy", y.astype(np.int16)); np.save(d / "rows.npy", np.arange(y.size))
    (d / "manifest.json").write_text(json.dumps({"n_feature_rows": int(y.size), "n_stream": int(y.size),
                                                 "checkpoint_sha256": sha}))


def test_the_jetclass_fit_reads_the_mean_token_not_the_class_token(tmp_path):
    r = np.random.default_rng(1)
    centre = r.normal(size=(10, 128))
    for root in ("new", "old"):
        r2 = np.random.default_rng(2)
        for s, n in (("train_N1000000", 0), ("val", 500), ("test", 1000)):
            if s.startswith("train"):
                continue
            y = np.arange(n) % 10
            _split(tmp_path / root / "m" / "jc1" / s / "best70", y, r2.normal(size=(n, 128)),
                   centre[y] + 0.3 * r2.normal(size=(n, 128)))
    y = np.arange(2000) % 10
    _split(tmp_path / "new" / "m" / "jc1" / "train_N2000" / "best70", y, r.normal(size=(2000, 128)),
           centre[y] + 0.3 * r.normal(size=(2000, 128)))
    assert P.main(["--model", "m", "--root", str(tmp_path / "new"), "--class-root", str(tmp_path / "old"),
                   "--out", str(tmp_path / "f"), "--probs-out", str(tmp_path / "p")]) == 0
    d = json.loads((tmp_path / "f" / "m.json").read_text())
    c = d["cells"]["best70"]["jc1"]["2000"]
    assert c["accuracy"] > 0.95                          # the class token is noise: about 0.1
    assert d["readout"].startswith("pooled") and d["grid"] == "v5" and len(c["search"]) == len(d["c_grid"])
    assert d["class_token_check"]["test"]["max_abs_diff"] == 0.0 and d["checkpoint_sha256"] == "a"


def test_the_class_token_check_refuses_other_jets_checkpoints_and_values(tmp_path):
    y, x = np.arange(100) % 10, np.random.default_rng(0).normal(size=(100, 128))
    _split(tmp_path / "a", y, x, x)
    _split(tmp_path / "rows", np.roll(y, 1), x, x)
    _split(tmp_path / "ckpt", y, x, x, sha="b")
    _split(tmp_path / "vals", y, np.roll(x, 1, 0), x)
    for bad in ("rows", "ckpt", "vals"):
        with pytest.raises(SystemExit):
            P.class_check(tmp_path / "a", tmp_path / bad)


def test_a_part_that_fails_fails_the_pod():
    """The three parts of a model run side by side; the pod waits for all and stops on any that fails."""
    x = _script(B.x_spec(T, 1, "64Gi")[1])
    tail = x[x.index("{\nxbx xbb/train"):x.index('echo "PEAK_BYTES')].replace(B.XB.STAGE, "/nonexistent")
    assert tail.count("& P") == 3 and tail.count("wait ${P") == 3
    for bad in ("none", "xbb/val", "val", "test"):
        stub = 'set -euo pipefail\nls () { echo f; }\nTEST1=t\n' + "".join(
            f'{fn} () {{ sleep 0.1; [ "$1" != "{bad}" ] || exit 1; }}\n' for fn in ("xbx", "jc1"))
        r = subprocess.run(["bash"], input=stub + tail + "echo ALL\n", text=True, capture_output=True)
        assert (r.returncode == 0 and "ALL" in r.stdout) == (bad == "none"), (bad, r)


def test_the_extraction_keeps_off_the_node_that_lost_five_pods():
    x = B.x_spec(T, 2, "48Gi", ("mtx-rand2p4-s2", "mtx-rand2p5-s2"))[1]
    line = next(ln for ln in x.splitlines() if "ry-gpu-01.sdsc" in ln)
    assert '"ucm-fiona01.ucmerced.edu"]' in line and '"ry-gpu-08.sdsc.optiputer.net"' in line

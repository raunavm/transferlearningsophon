"""Frozen mean-token probes at states 9, 19, 39 of self-supervised run 1 (scripts/build_ssl_epoch_probes.py,
experiments/EVAL/ssl_epoch_probe.py; user 21 Dec): one CPU Job per state that waits for the state, /data read-only with
one writable subPath, the states kept by pretrain_v2's window, the waiter's exits, the stop rule and gate g1's gain."""
import importlib.util
import json
import pathlib
import re
import subprocess

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("_build_ssl_epoch_probes", "scripts/build_ssl_epoch_probes.py")
P = _load("_ssl_epoch_probe", "experiments/EVAL/ssl_epoch_probe.py")
REF = "mtx-epprobe-test"


def _spec(state):
    name, text = B.job(state, REF, 90)
    return name, text, yaml.safe_load(text)


@pytest.mark.parametrize("state", B.STATES)
def test_spec_properties(state):
    name, text, job = _spec(state)
    pod = job["spec"]["template"]["spec"]
    (c,) = pod["containers"]
    assert name == f"ssl-epprobe-e{state:03d}-raunav" == job["metadata"]["name"] and len(name) <= 63
    assert job["kind"] == "Job" and job["metadata"]["namespace"] == "cms-ml" and job["spec"]["backoffLimit"] == 1
    rules = job["spec"]["podFailurePolicy"]["rules"]
    assert rules[0]["action"] == "FailJob" and rules[0]["onExitCodes"]["values"] == [42]
    assert pod["restartPolicy"] == "Never" and job["spec"]["activeDeadlineSeconds"] == B.DEADLINE_S
    for k in ("requests", "limits"):
        assert c["resources"][k] == {"memory": B.MEM, "cpu": B.CPU, "ephemeral-storage": "20Gi"}
    assert "nvidia.com/gpu" not in text
    for word in ("configmap", "secret", "cronjob"):
        assert word not in text.lower()
    mounts = {m["mountPath"]: m for m in c["volumeMounts"]}
    assert mounts["/data"]["readOnly"] is True and "subPath" not in mounts["/data"]
    assert mounts["/out"]["subPath"] == "results/eval/ssl_epoch_probes/mtx-mpmcfm-s1"
    assert {v["name"]: v.get("persistentVolumeClaim", {}).get("claimName") for v in pod["volumes"]}["data"] \
        == "transfer-learning-vol"
    assert {e["name"]: e.get("value") for e in c["env"]}["REPO_REF"] == REF
    script = c["args"][0]
    assert script.count('[ "${USED}" -le 90 ]') == 2 and subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0


@pytest.mark.parametrize("state", B.STATES)
def test_waits_for_the_state_then_extracts_and_probes_it(state):
    script = _spec(state)[2]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    wait = script.index(f"until [ -f /data/results/mtx_v2/mtx-mpmcfm-s1/net_epoch-{state}_state.pt ]; do")
    assert wait < script.index("python3 experiments/EVAL/extract_v2.py") < script.index("ssl_epoch_probe.py")
    assert f"--state {state} --features /workspace/feat --out-dir /out" in script
    assert f"{state} in r['keep_epochs']" in script
    # the rehearsal's flags and splits; the references only while /out/reference.json is missing
    assert "--prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows --diag-stride 0" in script
    assert f"/data/finetune/jc2_bal/test.parquet {B.TEST_JETS} $5 test" in script
    assert "/data/finetune/jc2_bal/train_N100000_s1.parquet 0 $5 train_N100000" in script
    assert f'sets /data/results/mtx_v2/mtx-mpmcfm-s1 none 0 "{state} init" mtx-mpmcfm-s1' in script
    assert "sets /data/results/mtx_v2/mtx-l188-s1 L188 188 best70 mtx-l188-s1" in script
    for out in re.findall(r"--(?:out|dst|out-dir) (\S+)", script):
        assert out.startswith(("/workspace/", "/out")), out


def _waiter(tmp, state):
    lines = B.script(state, 90)
    i = next(k for k, x in enumerate(lines) if x.startswith("until "))
    loop = "\n".join(lines[i:lines.index("done", i) + 1]).replace(B.RUN_DIR, str(tmp)).replace(
        f"sleep {B.POLL_S}", "sleep 0.1")
    return "set -euo pipefail\n" + loop + "\necho READY\n"


def test_the_waiter_runs_when_the_state_appears_and_stops_if_it_never_will(tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "epoch-009.json").write_text("{}")
    r = subprocess.run(["bash", "-c", f"(sleep 0.5; touch {tmp_path}/net_epoch-9_state.pt) & " + _waiter(tmp_path, 9)],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "READY" in r.stdout and "waiting for state 9" in r.stdout
    (tmp_path / "metrics" / "epoch-020.json").write_text("{}")
    r = subprocess.run(["bash", "-c", _waiter(tmp_path, 19)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 42 and "no state 19" in r.stdout


def test_the_states_are_kept_by_the_window_and_others_refused(tmp_path, monkeypatch):
    assert set(B.STATES) <= B.kept_states() and 10 not in B.kept_states()
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    assert B.main(["--ref", REF, "--storage-line", "90"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"job-ssl-epprobe-e{s:03d}-raunav.yaml" for s in B.STATES]
    with pytest.raises(SystemExit):
        B.main(["--ref", REF, "--storage-line", "90", "--states", "10"])


def test_d0_gain_is_gate_g1_s():
    # the first smoke's epoch 1 (smoke_gate.json reconstruction.per_target.abs_d0.gain_nats = 0.07923056326501499)
    diag = {"abs_d0": {"ce_nats": 2.6265825738864996, "cond_entropy_pt_decile_nats": 2.7058131371515146,
                       "rows": 18955733},
            "abs_dz": {"ce_nats": 2.5, "cond_entropy_pt_decile_nats": 2.4, "rows": 1}}
    g = P.d0_gain({"val": {"diag": diag}})
    assert g["abs_d0"]["gain_nats"] == pytest.approx(0.07923056326501499, abs=1e-15)
    assert g["abs_dz"]["gain_nats"] == pytest.approx(-0.1)


REJ = {"rej90_bb_vs_cc": 4.0, "rej90_sigma": 0.1}
REJ_U = {"rej90_bb_vs_cc": 1.3, "rej90_sigma": 0.01}


def test_rule_passes_only_above_three_sigma_and_a_positive_d0_gain():
    n = 102_400
    ok = P.rule(19, 0.17, 0.066, n, 0.05, REJ, REJ_U)
    assert ok["applies"] and ok["pass"] and not ok["stop_three_seeds"] and ok["rej90_above_untrained_3_sigma"]
    sigma = np.hypot(np.sqrt(0.066 * 0.934 / n), np.sqrt(0.066 * 0.934 / n))
    close = P.rule(19, 0.066 + 2.9 * sigma, 0.066, n, 0.05, REJ, REJ_U)
    assert not close["probe_above_untrained"] and close["stop_three_seeds"]
    assert P.rule(19, 0.066 + 3.2 * sigma, 0.066, n, 0.05, REJ, REJ_U)["pass"]
    for gain in (0.0, -0.01):
        r = P.rule(19, 0.17, 0.066, n, gain, REJ, REJ_U)
        assert not r["pass"] and r["stop_three_seeds"] and not r["d0_gain_above_zero"]
    # recorded at the other states, never a stop there; Rej90 is not in the rule
    for s in (9, 39):
        r = P.rule(s, 0.05, 0.066, n, -1.0, REJ, REJ_U)
        assert not r["applies"] and not r["pass"] and not r["stop_three_seeds"]
    assert P.rule(19, 0.17, 0.066, n, 0.05, REJ_U, REJ)["pass"]


def test_rej90_is_gate_g4_s_binary_probe(tmp_path):
    g = _load("_g", "experiments/MTX/mpm_smoke_gate.py")
    rng = np.random.default_rng(0)
    for split, n in (("train_N100000", 4000), ("test_bbcc", 2000)):
        d = tmp_path / "m" / "jc2bal" / split / "e009"
        d.mkdir(parents=True)
        y = rng.integers(0, 4, n) if split == "train_N100000" else rng.integers(0, 2, n)
        x = rng.normal(size=(n, 128)).astype(np.float16)
        x[:, 0] += (y == g.BB) * 1.5
        np.save(d / "pooled.npy", x)
        np.save(d / "label188.npy", y)
    r = P.rej90(tmp_path, "m", "e009")
    want = g.probes(tmp_path / "m" / "jc2bal" / "train_N100000" / "e009", tmp_path / "m" / "jc2bal" / "test_bbcc" / "e009",
                    multiclass=False)
    assert r == want and r["acc188"] is None and r["rej90_bb_vs_cc"] > 1.5


def test_reference_is_read_back_when_present(tmp_path):
    doc = {"untrained": {"labels": {}}, "supervised_188": {"labels": {}}}
    (tmp_path / "reference.json").write_text(json.dumps(doc))
    assert P.reference(tmp_path / "feat", "mtx-mpmcfm-s1", tmp_path) == doc

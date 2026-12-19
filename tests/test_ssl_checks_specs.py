"""The SSL re-decision's two zero-GPU checks (scripts/build_ssl_checks.py, 19 Dec): CPU only, names with raunav,
backoffLimit 1, us-west, storage line 90 at most, /data read-only with one writable subPath, code from git at the ref,
the JetParticle-JEPA weights checked by sha256, no ConfigMap or Secret; and the particle choice of the token probe."""
import importlib.util
import pathlib

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("_build_ssl_checks", "scripts/build_ssl_checks.py")
REF = "mtx-sslcheck.1"
SPECS = dict([B.ipcheck(REF, 90), B.jpjepa(REF, 90)])


@pytest.mark.parametrize("name", sorted(SPECS))
def test_spec_properties(name):
    text = SPECS[name]
    job = yaml.safe_load(text)
    pod = job["spec"]["template"]["spec"]
    (c,) = pod["containers"]
    assert job["kind"] == "Job" and job["metadata"]["name"] == name and "raunav" in name and len(name) <= 63
    assert job["metadata"]["namespace"] == "cms-ml" and job["spec"]["backoffLimit"] == 1
    assert pod["restartPolicy"] == "Never"
    for k in ("requests", "limits"):
        assert c["resources"][k] == {"memory": "32Gi", "cpu": "8", "ephemeral-storage": "20Gi"}
    assert "gpu" not in text.lower()
    for word in ("configmap", "secret", "cronjob"):
        assert word not in text.lower()
    terms = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    region = [e for e in terms[0]["matchExpressions"] if e["key"] == "topology.kubernetes.io/region"]
    assert region == [{"key": "topology.kubernetes.io/region", "operator": "In", "values": ["us-west"]}]
    vols = {v["name"]: v for v in pod["volumes"]}
    assert vols["data"]["persistentVolumeClaim"]["claimName"] == "transfer-learning-vol"
    mounts = {m["mountPath"]: m for m in c["volumeMounts"]}
    assert mounts["/data"] == {"name": "data", "mountPath": "/data", "readOnly": True}
    assert mounts["/out"] == {"name": "data", "mountPath": "/out", "subPath": "results/eval/ssl_checks_1219"}
    env = {e["name"]: e.get("value") for e in c["env"]}
    assert env["REPO_REF"] == REF and env["OMP_NUM_THREADS"] == "8"
    script = c["args"][0]
    assert '[ "${USED}" -le 90 ] || { echo "FATAL: /data is ${USED}% full"; exit 42; }' in script
    assert "git clone -q https://github.com/raunavm/transferlearningsophon.git /workspace/repo" in script
    assert 'git checkout -q "${REPO_REF}"' in script
    assert script.index("exit 42") < script.index("git clone")
    assert "/out/" in script and "COMPLETE" in script.strip().splitlines()[-1]


def test_jpjepa_code_and_weights_pinned():
    s = SPECS["ssl-jpjepa-raunav"]
    assert f"checkout -q {B.JPJ_COMMIT}" in s and len(B.JPJ_COMMIT) == 40
    assert f'echo "{B.JPJ_SHA256}  /workspace/jpjepa_mini_pretrained.ckpt" | sha256sum -c -' in s
    assert s.index("sha256sum -c") < s.index("jpjepa_probe.py")


def test_ipcheck_reads_the_smoke_run_and_both_sets():
    s = SPECS["ssl-ipcheck-raunav"]
    assert f"R={B.SMOKE_RUN};" in s and "--checkpoints bestval init --variants mqg" in s
    assert "/data/finetune/jc2_bal/train_N100000_s1.parquet" in s and "--src /data/finetune/jc2_bal/test.parquet" in s
    assert "--feature-classes 0 1 --prefix-features 0 --data-test /workspace/test_bbcc.parquet" in s


def test_storage_line_above_90_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    with pytest.raises(SystemExit):
        B.main(["--ref", REF, "--storage-line", "92"])
    assert not list(tmp_path.iterdir())


def test_pick_takes_at_most_k_charged_particles():
    M = _load("_mpm_ip_check", "experiments/EVAL/mpm_ip_check.py")
    rng = np.random.default_rng(0)
    charged = rng.random((50, 40)) < 0.3
    charged[0] = False
    charged[1, :3] = True
    charged[1, 3:] = False
    sel = M.pick(charged, 8, rng)
    assert not (sel & ~charged).any()
    assert (sel.sum(1) == np.minimum(charged.sum(1), 8)).all()
    assert sel[1, :3].all() and not sel[0].any()

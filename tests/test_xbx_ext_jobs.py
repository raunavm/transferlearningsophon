"""The specs of the resonance study on the extended samples (scripts/build_xbx_ext_jobs.py)."""
import importlib.util
import pathlib
import re
import subprocess
import textwrap

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_xbx_ext_jobs_t", ROOT / "scripts/build_xbx_ext_jobs.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
SPECS = E.build("mtx-test")
script = lambda t: yaml.safe_load(t)["spec"]["template"]["spec"]["containers"][0]["args"][0]


def test_every_model_once_and_every_script_parses():
    names = [m[0] for m in E.models()]
    assert len(names) == len(set(names)) == 36 and len(SPECS) == 2 + 2 * 36 + 2 * 6
    for n, t in SPECS.items():
        d = yaml.safe_load(t)
        assert n == f"job-{d['metadata']['name']}.yaml" and "raunav" in n and d["metadata"]["namespace"] == "cms-ml"
        r = subprocess.run(["bash", "-n"], input=script(t), text=True, capture_output=True)
        assert r.returncode == 0, (n, r.stderr)
        assert "-le 90 ]" in t and "-lt 85 ]" not in t


def _writes(line, root):
    return re.search(r"(--out |--root |OUT=|mkdir -p |rm -?\w* ?|touch )\S*" + re.escape(root), line)


def test_nothing_is_written_into_the_earlier_study():
    assert _writes("x --out /data/xbx/v2/a", "/data/xbx/v2") and _writes("mkdir -p /data/xbx/v2/a", "/data/xbx/v2")
    for n, t in SPECS.items():
        s = script(t)
        for root in ("/data/xbx/v2", "/data/results/eval/xbx/", "/data/results/xbx/scratch_ihep"):
            for line in s.splitlines():
                if root in line:         # read, tested for or linked, never an output
                    assert not _writes(line, root), (n, line)
        assert "convert --name" not in s and "woodson" not in s or "stage" in n


def test_the_extended_samples_train_and_the_present_ones_test():
    for sig, new in E.TRAIN_DIRS.items():
        s = script(SPECS[f"job-xbx-ext-stage-{sig}-raunav.yaml"])
        assert f"TEST=$(ls {E.B.SAMPLE_DIRS[sig]}/*.root" in s and f"TRAIN=$(ls {new}/*.root" in s
        assert f"convert-eval --name {sig} --window 150 230 --files ${{TEST}}" in s
        assert f"pair --signal {sig} --files ${{TRAIN}}" in s


def test_each_model_gets_the_probes_the_paper_uses():
    fit = lambda m: script(SPECS[f"job-xbx-ext-fit-{m}-raunav.yaml"])
    assert "fits/class/" not in fit("mpmcfm-s1") and "--readout pooled" in fit("mpmcfm-s1")
    assert "fits/pooled/" not in fit("flavf0-s3") and "--linear-only" not in fit("flavf0-s3")
    head = [c for c in fit("l188-s1").split("|| halt") if "fits/class/" in c]
    assert len(head) == 2 and all("--linear-only" not in c for c in head)
    assert all("--linear-only" in c for c in fit("init-s1").split("|| halt") if "fit_xbx.py model" in c)
    x = lambda m: script(SPECS[f"job-xbx-ext-x-{m}-raunav.yaml"])
    assert "--no-pooled" in x("flavf0-s3") and "--no-pooled" not in x("l188-s1")


def test_from_scratch_is_sophons_schedule():
    for sig in E.SIGNALS:
        s = script(SPECS[f"job-xbx-ext-scratch-{sig}-s1-raunav.yaml"])
        assert "--num-epochs 50" in s and "weight_decay 0.01" in s and "--start-lr 5e-4" in s
        assert f"OUT={E.SCRATCH}/{sig}/s1" in s


def test_the_a100_copy_is_the_same_run_and_the_extractions_leave_its_cards_free():
    terms = lambda t: [{e["key"]: e["values"] for e in m["matchExpressions"]} for m in yaml.safe_load(t)["spec"]["template"]["spec"][
        "affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]]
    for sig in E.SIGNALS:
        for k in E.B.SCRATCH_SEEDS:
            name, a100 = (f"xbx-ext-scratch-{sig}-{q}s{k}-raunav" for q in ("", "a100-"))
            one, two = SPECS[f"job-{name}.yaml"], SPECS[f"job-{a100}.yaml"]
            owner = name if (sig, k) == ("xbb", 1) else a100
            assert script(two).replace(f"--owner {owner}", f"--owner {name}") == script(one)
            (c,) = yaml.safe_load(two)["spec"]["template"]["spec"]["containers"]
            assert c["resources"]["limits"]["nvidia.com/a100"] == "1" and "nvidia.com/gpu" not in c["resources"]["limits"]
            assert "nvidia.com/gpu.product" not in terms(two)[0]
    west, central = terms(SPECS["job-xbx-ext-x-l162-s1-raunav.yaml"])
    assert west["topology.kubernetes.io/region"] == ["us-west"] and not set(west["nvidia.com/gpu.product"]) & set(E.B.LAUNCH.V2_FT_GPU)
    assert central["topology.kubernetes.io/region"] == ["us-central"] and central["kubernetes.io/hostname"] == west["kubernetes.io/hostname"]

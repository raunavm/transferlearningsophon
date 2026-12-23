#!/usr/bin/env python3
"""Rehearse the evaluation of the self-supervised runs on small samples (docs/ops/ssl_tables_wiring_1221.txt section 6),
with the jobs their builders write today.

Each group is one pod that runs the containers' scripts of real specs one after the other. A script is taken from the
builder's own output, not edited, apart from what is declared here:
  * the tag TAG the builder was given is replaced by the branch REF, which the pod makes at the pushed commit;
  * FULL_LINES, for the top and quark/gluon full-set jobs alone: jets an epoch, validation jets, the published test
    counts and the table of the subsets' sha256, which name the full samples in the script itself.
The pod's /data is the folder ROOT (stage_ssl_rehearsal.py's small samples and stand-in runs), mounted by subPath: the
hard-coded paths hold, and nothing a job writes can reach a real result. The schedule of the self-supervised JetClass-II
and JetClass cells comes from configs/arms/ssl_rehearsal.json (build_ft_budget_jobs.SSL_REHEARSAL_ENV).

A step that fails does not stop the next; each prints STEP <name> rc=<n> seconds=<s>, its log is kept in ROOT/steps/.

    python3 scripts/ssl_rehearsal.py --commit SHA stage          CPU: the samples (mounts the whole of /data)
    python3 scripts/ssl_rehearsal.py --commit SHA tokens         one GPU: mean tokens, attentive probes, resonance tokens
    python3 scripts/ssl_rehearsal.py --commit SHA --tree SHA2 table    CPU, last: pull, merge, tables at SHA2
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ssl_guards  # noqa: E402

OUT_DIR = ROOT / "experiments" / "EVAL" / "k8s" / "ssl_rehearsal"
SCHEDULE = "configs/arms/ssl_rehearsal.json"
SCRATCH = "results/eval/ssl_proof_1222/root"
TAG = "mtx-s99.99"
REPO = "https://github.com/raunavm/transferlearningsophon.git"
IMAGE = ("gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning@sha256:"
         "db235b515a278198ebc6dc2c607c9c38cfb10e6b46e29ed2847ec9f4af6191e7")
JC1_LINE = r"train_N1000000(?!_s1)", "train_N4096"      # the mean-token probe on JetClass: the split's folder names its size
RUNS = ("mpmcfm-s1", "mpmcfm-s2", "mpmcfm-s3")
FULL_LINES = (
    ("samples_for () { case $1 in 1000) echo 10000;; *) echo $1;; esac; }", "samples_for () { echo 10240; }"),
    ("then echo 20000; else echo 200000; fi; }", "then echo 4096; else echo 4096; fi; }"),
    ('[ "${NTEST_top}" -eq 404000 ] && [ "${NTEST_qg}" -eq 200000 ] && [ "${NTEST_herwig}" -eq 200000 ]',
     '[ "${NTEST_top}" -eq 8192 ] && [ "${NTEST_qg}" -eq 8192 ] && [ "${NTEST_herwig}" -eq 8192 ]'),
    ("--table experiments/FT/data/ft_v2_subsets_sha256.json", "--table /data/finetune/ssl_rehearsal_subsets_sha256.json"))

JB, XB, FT, BU = "scripts/build_jc2bal_jobs.py", "scripts/build_xbx_jobs.py", "scripts/build_ft_jobs.py", "scripts/build_ft_budget_jobs.py"
MT = "scripts/build_meantoken_jobs.py"
GA, BO = "scripts/build_gallery_data_job.py", "scripts/build_boot_tests_jobs.py"
SSL = [f"mtx-{r}" for r in RUNS]
XBX = [XB, "--ssl-tag", TAG, "--pin-not-yet-tagged"]
BUDGET = [BU, "--tag", TAG, "--storage-line", "90"]
# group: (GPU, cpu, memory, deadline in seconds, [(builder's command, the specs taken by a part of their name)])
GROUPS = {
    "tokens": (True, 2, "16Gi", 3600, [([JB, "--tag", TAG, "pooled-ssl", "--models", *SSL], ""),
                                       ([JB, "--tag", TAG, "attn", "--models", *SSL], ""), (XBX, "-ssl-x-")]),
    "search": (True, 2, "16Gi", 5400, [([*BUDGET, "ssl-search"], ""), ([*BUDGET, "ssl-ext"], "")]),
    "rows": (True, 2, "16Gi", 5400, [([*BUDGET, "ssl-rows"], "")]),
    "full": (True, 2, "16Gi", 5400, [([FT, "--ssl-full", TAG], "")]),
    "fits": (False, 8, "24Gi", 7200, [([JB, "--tag", TAG, "pooledfit-ssl", "--models", *SSL], ""), (XBX, "-ssl-fit-")]),
    "scores": (False, 4, "16Gi", 7200, [([GA, "--tag", TAG, "--mode", "pairs188-ssl", "--storage-line", "90"], ""),
                                        ([BO, "--tag", TAG, "--ssl", "pooled"], ""), ([BO, "--tag", TAG, "--ssl", "attn"], "")]),
    "finetuned": (False, 4, "24Gi", 7200, [([*BUDGET, "readout-ssl"], ""),
                                           ([GA, "--tag", TAG, "--mode", "pairs188-ssl-ft", "--storage-line", "90"], ""),
                                           ([BO, "--tag", TAG, "--ssl", "ft"], "")]),
    "attn": (True, 2, "16Gi", 3600, [([JB, "--tag", TAG, "attn", "--models", *SSL], "")]),
    "meantoken": (False, 8, "24Gi", 7200, [([JB, "--tag", TAG, "pooledfit-ssl", "--models", *SSL], "")]),
    "jc1-x": (True, 2, "16Gi", 3600, [([MT, "--tag", TAG, "x", "--models", SSL[0], "--parts", "jc1"], "")]),
    "jc1-fit": (False, 8, "24Gi", 7200, [([MT, "--tag", TAG, "fit", "--models", SSL[0], "--parts", "jc1"], "")]),
    "stage-jc1": (False, 4, "16Gi", 3600, []),
    "stage-large": (False, 4, "16Gi", 7200, []),
    "stage-untrained": (False, 4, "16Gi", 3600, []),
    "control": (True, 2, "16Gi", 3600, []),
    "large": (False, 8, "16Gi", 7200, []),
    "table": (False, 4, "24Gi", 7200, []),
}
PROBE_SETS = "mtx-l188-s1 mtx-l188-s2 mtx-l188-s3 mtx-r16q1-s1 mtx-r16q1-s2 mtx-r16q1-s3"
# steps of this rehearsal alone, run before a group's: the label sets' curves on the small test set, by the same script
SUPERVISED = "\n".join(
    ["set -euo pipefail\ncd /workspace/cache\npip install --no-cache-dir -q pyarrow==25.0.1 scikit-learn"]
    + [f"python3 experiments/FT/roc_points.py pairs188 --mode {mode} --models {models} --out-dir /data/results/ft_v2/curves_v2/{d}"
       for mode, d, models in (("probe", "pairs188_probe_rwc", PROBE_SETS), ("pooled", "pairs188_pooled", PROBE_SETS),
                               ("attn", "pairs188_attn", PROBE_SETS + " initbn-s1 initbn-s2 initbn-s3"),
                               ("ft", "pairs188_ft_rwc", PROBE_SETS + " scratch-s1 scratch-s2 scratch-s3"))])
CONTROL = "set -euo pipefail\ncd /workspace/cache\npip install --no-cache-dir -q pyarrow==25.0.1\npython3 experiments/EVAL/ssl_path_control.py --out /data/control"
SCAN = ("set -euo pipefail\ncd /workspace/cache\npython3 - rate_search < experiments/FIGS/pull_mlst_data.py > /data/steps/rate_scan_ssl.json\n"
        "python3 experiments/FT/rate_search.py /data/steps/rate_scan_ssl.json --ssl")
# jc1-fit reads the stored results of the 188-class run 1 (STORED, read only): all jets, and the control's own
STORED = [{"name": "data", "mountPath": f"/stored/{d}", "subPath": f"results/eval/{d}", "readOnly": True} for d in ("v2_meantoken", "v2_linprobe")]
JC1 = ("set -euo pipefail\ncd /workspace/cache\nexport OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8\n"
       "python3 experiments/EVAL/pooled_jc1.py --model mtx-l188-s1 --root /stored/v2_meantoken/jc1 --class-root /stored/v2_linprobe "
       "--out /data/control/jc1_full --probs-out /data/control/jc1_full_probs\n"
       "python3 experiments/EVAL/ssl_jc1_control.py --stored /stored --full /data/control/jc1_full --out /data/control/jc1.json")
BEFORE = {"scores": [("supervised-curves", SUPERVISED)]}
AFTER = {"tokens": [("control", CONTROL)], "control": [("control-counts", CONTROL + "/counts")], "rows": [("rate-scan", SCAN)], "jc1-fit": [("jc1-known", JC1)]}
# the pull, merge and table build in a checkout of the paper's branch, with the two files that know the rehearsal's schedule
SHORT = "scripts/build_ft_budget_jobs.py experiments/FT/rate_search.py configs/arms/ssl_rehearsal.json"
TABLE = ("set -euo pipefail\ncd /workspace/cache\npip install --no-cache-dir -q pyarrow scikit-learn matplotlib==3.10.7 mplhep==0.4.1 pymupdf==1.26.7\n"
         "rm -rf /workspace/tree\n@CHECKOUT@\n"
         f"[ -f /workspace/tree/{SCHEDULE} ] || for F in {SHORT}; do cp $F /workspace/tree/$F; done\n"      # a tree that knows the switch keeps its own
         "python3 experiments/EVAL/ssl_table_rehearsal.py @WHAT@ --tree /workspace/tree --out /data/pull/@TREE@")
GPU_TEST = """gpu_ok () { timeout 300 python3 -c 'import torch; torch.ones(8, device="cuda").add_(1).sum().item()' >/dev/null 2>&1; }"""
GPU_PROBE = "python3 experiments/FT/gpu_probe.py || { sleep 120; exit 43; }"
CONTROLS = ("mtx-ctl188-s1", "mtx-ctluntr-s1")      # stage_ssl_rehearsal.py: stored networks in the self-supervised form


def built(argv: list, part: str) -> dict:
    """{spec name: document} of what a builder writes, in its own order of files; the builder's folder is put back as it
    was, so no generated spec of a real launch changes."""
    dirs = [ROOT / "experiments" / d for d in ("FT/k8s", "XBS/k8s", "STATS/k8s", "EVAL/k8s/v2/meantoken")]
    files = lambda: {p: (p.stat().st_mtime_ns, p.read_bytes()) for d in dirs for p in d.rglob("*.yaml")}      # noqa: E731
    before = files()
    r = subprocess.run([sys.executable, *argv], cwd=ROOT, env={**os.environ, "TLS_SSL_REHEARSAL": str(ROOT / SCHEDULE)},
                       capture_output=True, text=True)
    after = files()
    new = {p: v[1] for p, v in after.items() if p not in before or v[0] != before[p][0]}
    for p in new:
        if p in before:
            p.write_bytes(before[p][1])
        else:
            p.unlink()
    if r.returncode or not new:
        raise SystemExit(f"FATAL: {' '.join(argv)}: rc {r.returncode}, {len(new)} specs\n{r.stdout}{r.stderr}")
    docs = [yaml.safe_load(t) for p, t in sorted(new.items()) if part in p.name]
    return {d["metadata"]["name"]: d for d in docs}


def script_of(doc: dict) -> tuple:
    """(the container's script, {literal environment variables}, the number of indices or None)."""
    c, = doc["spec"]["template"]["spec"]["containers"]
    env = {e["name"]: e["value"] for e in c.get("env", ()) if "value" in e}
    return c["args"][0], env, doc["spec"].get("completions")


def steps(group: str, ref: str) -> list:
    """[(name, script, environment)] of a group."""
    if group == "large":
        return [(n, f"set -euo pipefail\ncd /workspace/cache\npip install --no-cache-dir -q pyarrow==25.0.1\nexport OMP_NUM_THREADS=8\n{c}", {})
                for n, c in LARGE]
    out = [(n, s, {}) for n, s in BEFORE.get(group, ())]
    for argv, part in GROUPS[group][4]:
        for name, doc in built(argv, part).items():
            text, env, n = script_of(doc)
            if argv[0] == FT:
                for old, new in FULL_LINES:
                    if text.count(old) != 1:
                        raise SystemExit(f"FATAL: {name} no longer holds once: {old}")
                    text = text.replace(old, new)
            text, env = text.replace(TAG, ref), {k: v.replace(TAG, ref) for k, v in env.items()}
            short = name.removesuffix("-raunav")
            if argv[0] == MT:
                text, hits = re.subn(*JC1_LINE, text)
                if not hits:
                    raise SystemExit(f"FATAL: {name} no longer names the training split")
                out.append((short.replace(RUNS[0], "ctl188-s1"), text.replace(SSL[0], CONTROLS[0]), {**env, "JOB_COMPLETION_INDEX": "0"}))
            out += [(f"{short}.{i}", text, {**env, "JOB_COMPLETION_INDEX": str(i)}) for i in range(n)] if n else [(short, text, env)]
    if group in ("tokens", "control"):
        out += control_tokens(ref)
    return out + [(n, s, {}) for n, s in AFTER.get(group, ())]


# step 13b: the rejection on the large pair samples. No builder writes this job yet; the lines are those of its supervised twin
# (experiments/EVAL/k8s/v2/job-large-pairs-raunav.yaml) with the group of the self-supervised runs, in one shard
BIG = "/data/results/eval/large_pairs"
LARGE = [("pairs-scores", f"python3 experiments/EVAL/large_pair_scores.py --out {BIG} --group ssl --shard 0 1"),
         ("pairs-rejection", f"python3 experiments/EVAL/large_pair_rejection.py --scores {BIG} --ssl --out {BIG}/rejection_ssl.json"),
         ("pairs-jets", f"python3 experiments/EVAL/large_pair_jets.py --scores {BIG} --out {BIG}/jets_ssl.json")]
LARGE_MOUNTS = [{"name": "data", "mountPath": f"/data/{at}", "subPath": f"{SCRATCH}/large_b/{of}"} for at, of in (
    ("results/eval/large_pairs", "scores"), ("finetune/jc2_bal/pairs_index.npz", "pairs_index.npz"),
    ("finetune/jc2_bal/pairs_test_part0.parquet", "pairs_test_part0.parquet"))]      # the table's pod reads the first alone


def node_rules(group: str) -> list:
    """Every node expression of the specs the group's builders write."""
    return [e for argv, part in GROUPS[group][4] for d in built(argv, part).values()
            for t in d["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
            for e in t["matchExpressions"]]


# --again: the groups whose writers changed run a second time, their outputs in fresh folders over the first ones, which stay
FT_SSL = "results/ft_v2/ssl"
AGAIN = [{"name": "data", "mountPath": f"/data/{p}", "subPath": f"{SCRATCH}/again/{p}"} for p in (
    "steps", "results/ft_v2/best70_ssl", "results/ft_v2/curves_v2", "results/bootstrap_ssl", "results/eval/readout_table_ssl",
    "results/eval/v2_pooled_bal/fits", *(f"results/eval/{d}/{m}" for d in ("v2_attn", "v2_pooled_bal/fits_probs") for m in SSL), FT_SSL)] + \
    [{"name": "data", "mountPath": f"/data/{FT_SSL}/{leg}", "subPath": f"{SCRATCH}/{FT_SSL}/{leg}"} for leg in ("leg_jc2b", "leg2")]


def pins(group: str) -> list:
    """The node expressions by which the group's builders pin a job to one CPU model (the bootstraps) or to a list of GPUs
    (fine-tuning: an 11 GB card runs out of memory), for the pod."""
    out = []
    for e in node_rules(group):
        if (e["key"].startswith("feature.node") or e["operator"] == "In" and e["key"] in ("kubernetes.io/hostname", "nvidia.com/gpu.product")) and e not in out:
            out.append(e)
    return out


def bad_nodes(group: str) -> list:
    """The nodes any of the group's builders keeps off: one pod runs all their jobs."""
    return list(dict.fromkeys(v for e in node_rules(group) if (e["key"], e["operator"]) == ("kubernetes.io/hostname", "NotIn") for v in e["values"]))


def table_steps(tree: str) -> list:
    """The pull with that commit's own script, then its tables."""
    here = at_commit("/workspace/tree", "tree", tree).replace(REPO, REPO.removesuffix(".git"))      # not the pod's own clone
    text = TABLE.replace("@CHECKOUT@", here).replace("@TREE@", tree[:8])
    return [(f"{what}-{tree[:8]}", text.replace("@WHAT@", what), {}) for what in ("pull", "build")]


def control_tokens(ref: str) -> list:
    """The pooled-ssl job of the two controls: its builder, told that they are the self-supervised runs."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_jc2bal_jobs as jb
    jb.SSL_RUNS, kept = CONTROLS, jb.SSL_RUNS
    try:
        text, env, n = script_of(yaml.safe_load(jb.pooled_ssl_spec(ref, 1, "48Gi", CONTROLS)[1]))
    finally:
        jb.SSL_RUNS = kept
    return [(f"control-pooled-x.{i}", text, {**env, "JOB_COMPLETION_INDEX": str(i)}) for i in range(n)]


def at_commit(where: str, ref: str, commit: str) -> str:
    """Shell: the pushed commit in where, on a local branch ref (a pod that waited for a GPU gets the same code)."""
    return (f"mkdir -p {where}; git -C {where} init -q; for T in 1 2 3 4 5; do git -C {where} fetch -q --depth 1 {REPO} {commit} "
            f"&& break; sleep 30; done\ngit -C {where} checkout -q -b {ref} FETCH_HEAD && "
            f'[ "$(git -C {where} rev-parse HEAD)" = "{commit}" ] || {{ echo "FATAL: no {commit}"; exit 42; }}')


def pod_script(group: str, ref: str, commit: str, todo: list) -> str:
    """The pod's script: one clone (every step's own clone reads it), then the steps."""
    head = f"""set -uo pipefail
{at_commit("/workspace/cache", ref, commit)}
[ -f /data/stage_runs.json ] || {{ echo "FATAL: /data is not the rehearsal's folder"; exit 42; }}
git config --global url."/workspace/cache".insteadOf {REPO}
export TLS_SSL_REHEARSAL=/workspace/cache/{SCHEDULE} PYTHONUNBUFFERED=1
L=/data/steps; mkdir -p $L /tmp/steps; FAILED=""
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
step () {{
  local n=$1 f=$2 t=$(date +%s) rc; shift 2
  [ -f $L/$n.ok ] && {{ echo "STEP $n done before"; return; }}
  rm -rf /workspace/tls /workspace/transferlearningsophon /workspace/repo /workspace/ckpt /workspace/run
  (cd /workspace && env "$@" bash $f) > /tmp/steps/$n.log 2>&1; rc=$?
  cp /tmp/steps/$n.log $L/$n.log
  echo "STEP $n rc=$rc seconds=$(( $(date +%s) - t ))" | tee -a $L/{group}.txt
  if [ $rc -eq 0 ]; then touch $L/$n.ok; else FAILED="$FAILED $n"; tail -25 /tmp/steps/$n.log; fi
}}
"""
    texts, body = {}, []
    for name, text, env in todo:
        if text not in texts:
            texts[text] = f"/tmp/steps/{len(texts):02d}.sh"
            body.append(f"cat > {texts[text]} <<'REHEARSAL_STEP_END'\n{text.rstrip(chr(10))}\nREHEARSAL_STEP_END")
        body.append(" ".join([f"step {name} {texts[text]}"] + [f"'{k}={v}'" for k, v in env.items()]))
    return head + "\n".join(body) + \
        f'\necho "REHEARSAL {group} COMPLETE; failed:${{FAILED:- none}}"\n'


def spec(group: str, commit: str, script: str, gpu: bool, cpu: int, mem: str, deadline: int, whole: bool = False,
         pin: list = (), off: list = (), more: list = ()) -> str:
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_mtx_launch as launch
    res = {"memory": mem, "cpu": str(cpu), "ephemeral-storage": "20Gi", **({"nvidia.com/gpu": "1"} if gpu else {})}
    where = [{"key": "topology.kubernetes.io/region", "operator": "In", "values": ["us-west"]}, *pin]
    if gpu:
        where += [{"key": "kubernetes.io/hostname", "operator": "NotIn", "values": list(dict.fromkeys((*launch.V2_BAD_NODES, *launch.V2_LATER_BAD_NODES, *off)))}]
    field = lambda n, p: {"name": n, "valueFrom": {"fieldRef": {"fieldPath": p}}}      # noqa: E731
    mount = {"name": "data", "mountPath": "/data", **({} if whole else {"subPath": SCRATCH})}
    name = f"ssl-proof-{group}-raunav"
    doc = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "namespace": "cms-ml"},
           "spec": {"backoffLimit": 1, "activeDeadlineSeconds": deadline, "template": {"spec": {
               "restartPolicy": "Never",
               "containers": [{"name": "main", "image": IMAGE, "command": ["/bin/bash", "-c"], "args": [script],
                               "env": [field("NODE_NAME", "spec.nodeName"), field("POD_NAME", "metadata.name")],
                               "resources": {"requests": res, "limits": res},
                               "volumeMounts": [mount, *{"large": LARGE_MOUNTS, "table": LARGE_MOUNTS[:1], "jc1-fit": STORED}.get(group, []), *more, {"name": "dshm", "mountPath": "/dev/shm"}]}],
               **({"tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "PreferNoSchedule"}]} if gpu else {}),
               "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                   "nodeSelectorTerms": [{"matchExpressions": where}]}}},
               "volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": "transfer-learning-vol"}},
                           {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"}}]}}}}

    class Dumper(yaml.SafeDumper):
        ignore_aliases = lambda *_: True      # noqa: E731
    Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))
    return (f"# GENERATED by scripts/ssl_rehearsal.py {group} at {commit}: the self-supervised evaluation on small samples.\n"
            f"# Reads and writes {'/data/' + SCRATCH} alone{' (reads the real samples)' if whole else ', mounted as /data'}.\n"
            + yaml.dump(doc, Dumper=Dumper, sort_keys=False, width=10 ** 6))


def stage_spec(ref: str, commit: str, parts: str = "runs samples supervised", group: str = "stage") -> str:
    script = f"""set -euo pipefail
{at_commit("/workspace/repo", ref, commit)}
cd /workspace/repo
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "$USED" -le 90 ] || {{ echo "FATAL: /data is $USED% full"; exit 42; }}
pip install --no-cache-dir -q pyarrow==25.0.1 scikit-learn
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
python3 experiments/EVAL/stage_ssl_rehearsal.py --root /data/{SCRATCH} {parts}
"""
    return spec(group, commit, script, False, 4, "24Gi", 7200, whole=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--commit", required=True, help="the full sha, pushed, the pods run")
    ap.add_argument("--ref", default="ssl-proof", help="the branch name the pods make at that commit")
    ap.add_argument("--no-gpu", action="store_true", help="tokens, jc1-x: on 16 CPUs (the networks fall back to the CPU); the steps' "
                    "tests for a working GPU are answered yes, 16 threads for 4")
    ap.add_argument("--again", action="store_true", help="a second time, into fresh folders (AGAIN)")
    ap.add_argument("--tree", help="table: the full sha, pushed, whose pull script and tables are built")
    ap.add_argument("groups", nargs="+", choices=("stage", *GROUPS))
    a = ap.parse_args(argv)
    if gone := ssl_guards.missing(a.commit):
        raise SystemExit("FATAL: the commit lacks checks of the self-supervised evaluation:\n  " + "\n  ".join(gone))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for g in a.groups:
        if g == "stage":
            text = stage_spec(a.ref, a.commit)
        elif g.startswith("stage-"):
            text = stage_spec(a.ref, a.commit, g.removeprefix("stage-"), g)
        else:
            gpu, cpu, mem, deadline, _ = GROUPS[g]
            if a.no_gpu:
                if g not in ("tokens", "jc1-x"):
                    ap.error("--no-gpu is for tokens and jc1-x; the fine-tuning needs a GPU")
                gpu, cpu, mem, deadline = False, 16, "32Gi", 14400
            if g == "table" and len(a.tree or "") != 40:
                ap.error("table needs --tree SHA")
            todo = table_steps(a.tree) if g == "table" else steps(g, a.ref)
            if a.no_gpu:
                todo = [(n, s.replace(GPU_TEST, "gpu_ok () { true; }").replace(GPU_PROBE, "true")
                         .replace("NUM_THREADS=4", "NUM_THREADS=16"), e) for n, s, e in todo]
            text = spec(g, a.commit, pod_script(g, a.ref, a.commit, todo), gpu, cpu, mem, deadline, pin=pins(g),
                        off=bad_nodes("tokens") if gpu else (), more=AGAIN if a.again else ())
            print(f"{g}: {len(todo)} steps")
        p = OUT_DIR / f"job-ssl-proof-{g}-raunav.yaml"
        p.write_text(text)
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

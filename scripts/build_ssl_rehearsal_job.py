#!/usr/bin/env python3
"""Dress rehearsal of the self-supervised downstream pipeline (user 20 Dec, item 5): every step at its smallest size, on
the first flow-matching smoke's epoch-1 checkpoint (MPM_CFM_SMOKE1_DIR, the record of the gates: read, never written).
It tests the pipeline, not the model. One Job, one GPU of SSL_GPUS; each step runs in its own subshell, a failed step
does not stop the next, and each prints "STEP <name> rc=<n> seconds=<s>".

  extract    extract_v2.py (pooled_spec's command, epoch 1, no output layer): train_N100000_s1, val, the first 102,400
             test jets; features on the pod's disk
  meantoken  pooled_probe.jc2bal (the mean-token linear probe, grid v5) on those splits: 1e5 training jets, not 1e6
  attn       attentive_probe.py at the smoke size (train_N100000_s1, two epochs, the whole test set, labels checked)
  convert    mpm_init.py on epoch 1, then the fresh-tensor check: the converted trunk loaded into the fine-tuning network
             (strict=False) misses exactly the 39 class-attention tensors and the head, nothing unexpected
  finetune   one JetClass-II cell at 10^3 jets (ssl_cell at the first search rate): build_ft_budget_jobs.cell_script,
             the self-supervised init lines included, from a pod-local view of the run with a DONE marker, resolved by
             bestval over the 2 epochs (best_epoch.json: epoch 1) in place of best70

Outputs (small) under REH; the smoke folder's files are hashed before and after (a change fails the rehearsal).

    python3 scripts/build_ssl_rehearsal_job.py --tag <tag>   -> experiments/MTX/k8s/v2/job-mtx2-ssl-rehearsal-raunav.yaml
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "experiments" / "MTX" / "k8s" / "v2"
NAME = "mtx2-ssl-rehearsal-raunav"
REH = "/data/results/eval/ssl_rehearsal_1220"
LOCAL = "/workspace/reh"
SHIM = "/workspace/reh_run"          # the pod's view of the run for the fine-tuning resolver (symlinks + DONE)
EPOCH = 1
TEST_JETS = 102_400                  # 200 batches of 512
FT_N = 1_000
# the cell script applies its self-supervised lines to an init named mpm-*; the flow-matching runs are mtx-mpmcfm-s<k>
FT_INIT = "mpm-cfmsmoke1"
LINE = 90
MEM, CPU = "48Gi", "4"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def step(name: str, body: str) -> str:
    return (f"T0=$(date +%s)\n(\nset -euo pipefail\n{body.strip(chr(10))}\n)\nRC=$?\nDT=$(( $(date +%s) - T0 ))\n"
            f'echo "STEP {name} rc=${{RC}} seconds=${{DT}}"\necho "{name} ${{RC}} ${{DT}}" >> {REH}/steps.txt\n'
            f'[ "${{RC}}" -eq 0 ] || FAILED="${{FAILED}} {name}"\n')


def ft_cell(bf) -> dict:
    lr = bf.SSL_SEARCH_START[("jc2b", FT_N)][0]
    return {**bf.ssl_cell("jc2b", FT_INIT, FT_N, lr, root=f"{REH}/ft"), "run_dir": SHIM}


# the rehearsal's two departures from the cell script: the run has 2 epochs, not 80, so best70 cannot resolve
FT_REHEARSAL_LINES = (
    ("--rule best70 --link", f"--rule bestval --n-epochs {EPOCH + 1} --link"),
    ("ckpt_rule=best70", "ckpt_rule=bestval-epoch1-rehearsal"))


def ft_script(bf) -> str:
    script = bf.cell_script([ft_cell(bf)], LINE)
    for old, new in FT_REHEARSAL_LINES:
        if script.count(old) != 1:
            raise SystemExit(f"FATAL: the cell script no longer holds {old!r} once")
        script = script.replace(old, new)
    return script


def steps(launch, bf, jb) -> list:
    src, model = launch.MPM_CFM_SMOKE1_DIR, pathlib.PurePath(launch.MPM_CFM_SMOKE1_DIR).name
    bal, cfg, x = jb.BAL, jb.CFG, f"{LOCAL}/pooled/{model}"
    extract = f"""
extract () {{
  python3 experiments/EVAL/extract_v2.py --run-dir {src} --rung none --num-classes 0 --checkpoints {EPOCH} \\
    --data-config {cfg} --max-jets $3 --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 \\
    --no-anomaly-rows --diag-stride 0 --data-test $2 --out {x}/jc2bal/$1
  [ -f {x}/jc2bal/$1/e{EPOCH:03d}/pooled.npy ] || {{ echo "FATAL: no pooled.npy for $1"; exit 42; }}
  mkdir -p {REH}/extract; cp {x}/jc2bal/$1/e{EPOCH:03d}/manifest.json {REH}/extract/$1.manifest.json
}}
extract train_N100000 {bal}/train_N100000_s1.parquet 0
extract val {bal}/val.parquet 0
extract test {bal}/test.parquet {TEST_JETS}
"""
    meantoken = f"""
pip install --no-cache-dir -q scikit-learn
# pooled_probe.jc2bal reads train_N1000000/<CKPT>: here that name points at the 1e5 split (n_train records 1e5)
ln -sfn train_N100000 {x}/jc2bal/train_N1000000
python3 - <<'PY'
import importlib.util, json, pathlib
def load(name, rel):
    s = importlib.util.spec_from_file_location(name, pathlib.Path(rel).resolve())
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
pp = load("pooled_probe", "experiments/EVAL/pooled_probe.py")
pp.CKPT = "e{EPOCH:03d}"
pb = pp._load("probe_bal", "experiments/EVAL/probe_bal.py")
pb.set_grid("v5")
save = pb.lp.saver(pathlib.Path("{LOCAL}/pooled_probs"), "{model}", pp.CKPT)
cell = pp.jc2bal(pb, pathlib.Path("{LOCAL}/pooled"), "{model}", save)
out = pathlib.Path("{REH}/meantoken/{model}.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(model="{model}", checkpoint=pp.CKPT, rehearsal=True, **pb.grid_record("v5"), jc2bal=cell), indent=1))
print("MEAN-TOKEN PROBE accuracy", cell["accuracy"], "n_train", cell["n_train"], "C", cell["C"])
PY
"""
    attn = f"""
python3 experiments/EVAL/attentive_probe.py --model {model} --run-dir {src} --num-classes 0 --num-reg 0 \\
  --checkpoint {EPOCH} --data-config {cfg} --train {bal}/{jb.ATTN_SMOKE_TRAIN}.parquet --test {bal}/test.parquet \\
  --epochs {jb.ATTN_SMOKE_EPOCHS} --check-labels {jb.ATTN_LABELS} --out {LOCAL}/attn/{model}
mkdir -p {REH}/attn/{model}
cp {LOCAL}/attn/{model}/metrics.json {LOCAL}/attn/{model}/probe.pt {REH}/attn/{model}/
"""
    ft_cfg = bf.TASKS["jc2b"][1]
    convert = f"""
mkdir -p {LOCAL}/convert {REH}/convert
python3 experiments/FT/mpm_init.py --src {src}/net_epoch-{EPOCH}_state.pt --out {LOCAL}/convert/init.trunk.pt
cp {LOCAL}/convert/init.trunk.pt.json {REH}/convert/mpm_init.json
python3 - <<'PY'
import importlib.util, json, pathlib, sys
import torch
from weaver.utils.data.config import DataConfig
s = importlib.util.spec_from_file_location("extract_features", pathlib.Path("experiments/EVAL/extract_features.py").resolve())
ex = importlib.util.module_from_spec(s)
s.loader.exec_module(ex)
model = ex.build_model(DataConfig.load("{ft_cfg}"), 188)          # the fine-tuning network: 188 classes, fc (512, 0.1)
state = torch.load("{LOCAL}/convert/init.trunk.pt", map_location="cpu", weights_only=True)
src = torch.load("{src}/net_epoch-{EPOCH}_state.pt", map_location="cpu", weights_only=True)
missing, unexpected = model.load_state_dict(state, strict=False)
fresh = sorted(k for k in missing if k.startswith(("mod.cls_token", "mod.cls_blocks.", "mod.norm.")))
head = sorted(k for k in missing if k.startswith("mod.fc."))
other = sorted(set(missing) - set(fresh) - set(head))
now = model.state_dict()
loaded = all(torch.equal(now[k], v) for k, v in state.items())
same = all(torch.equal(src["trunk." + k], v) for k, v in state.items())
doc = dict(converted=len(state), fresh=len(fresh), head=len(head), other_missing=other, unexpected=sorted(unexpected),
           values_loaded=loaded, values_equal_source=same)
pathlib.Path("{REH}/convert/fresh_check.json").write_text(json.dumps(doc, indent=1))
print(json.dumps(doc))
ok = len(fresh) == 39 and head and not other and not unexpected and loaded and same
sys.exit(0 if ok else "FAIL fresh-tensor check: " + json.dumps(doc))
PY
"""
    finetune = f"""
rm -rf {SHIM}; mkdir -p {SHIM}
for f in metrics best_epoch.json net_epoch-0_state.pt net_epoch-{EPOCH}_state.pt; do ln -s {src}/$f {SHIM}/$f; done
touch {SHIM}/DONE
python3 -c "import json, sys; e = json.load(open(sys.argv[1]))['epoch']; sys.exit(0 if e == {EPOCH} else 'FATAL: bestval is epoch %s' % e)" {src}/best_epoch.json
export JOB_COMPLETION_INDEX=0
{ft_script(bf)}
"""
    return [("extract", extract), ("meantoken", meantoken), ("attn", attn), ("convert", convert),
            ("finetune", finetune)]


def rehearsal_spec(tag: str) -> tuple:
    launch = _load("_reh_launch", "scripts/build_mtx_launch.py")
    bf = _load("_reh_budget", "scripts/build_ft_budget_jobs.py")
    jb = _load("_reh_jc2bal", "scripts/build_jc2bal_jobs.py")
    src = launch.MPM_CFM_SMOKE1_DIR
    pre = f"""USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le {LINE} ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
[ -f {src}/net_epoch-{EPOCH}_state.pt ] || {{ echo "FATAL: {src} has no epoch {EPOCH}"; exit 42; }}
[ -f {REH}/summary.json ] && {{ echo "{REH}/summary.json exists: the rehearsal ran"; exit 0; }}
python3 experiments/FT/gpu_probe.py || {{ sleep 120; exit 43; }}
mkdir -p {REH} {LOCAL}
: > {REH}/steps.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee {REH}/gpu_name.txt
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv -l 60 > {REH}/gpu.csv 2>&1 &
echo "$(date -u +%FT%TZ) pod=${{POD_NAME}} node=${{NODE_NAME}} ref=${{REPO_REF}}" >> {REH}/ATTEMPTS
(cd {src} && find . -type f | sort | xargs sha256sum) > {REH}/src_sha256_before.txt
set +e
FAILED=""
T_ALL=$(date +%s)
"""
    body = "".join(step(n, b) for n, b in steps(launch, bf, jb))
    end = f"""TOTAL=$(( $(date +%s) - T_ALL ))
(cd {src} && find . -type f | sort | xargs sha256sum) > {REH}/src_sha256_after.txt
cmp -s {REH}/src_sha256_before.txt {REH}/src_sha256_after.txt || FAILED="${{FAILED}} smoke-folder-changed"
python3 -c "import json, sys; r = [l.split() for l in open(sys.argv[1])]; json.dump(dict(gpu=open(sys.argv[2]).read().strip(), total_seconds=int(sys.argv[3]), gpu_h=round(int(sys.argv[3]) / 3600, 3), steps={{n: dict(rc=int(c), seconds=int(s)) for n, c, s in r}}, failed=sys.argv[4].split()), open(sys.argv[5], 'w'), indent=1)" {REH}/steps.txt {REH}/gpu_name.txt ${{TOTAL}} "${{FAILED}}" {REH}/summary.json
cat {REH}/summary.json
echo "REHEARSAL DONE total=${{TOTAL}}s failed=[${{FAILED}} ]"
[ -z "${{FAILED}}" ] || exit 42
"""
    text = launch.v2_job(NAME, [body, end], launch.SSL_GPUS, tag,
                         "DRESS REHEARSAL of the self-supervised downstream pipeline on the first flow-matching smoke's "
                         "epoch 1 (scripts/build_ssl_rehearsal_job.py).", cpu=CPU, mem=MEM, pre=pre)
    bad = ", ".join(f'"{n}"' for n in launch.V2_BAD_NODES)
    later = ", ".join(f'"{n}"' for n in launch.V2_BAD_NODES + launch.V2_LATER_BAD_NODES)
    for old, new in ((f"backoffLimit: {launch.V2_BACKOFF}\n", "backoffLimit: 1\n"),
                     (f"values: [{bad}]\n", f"values: [{later}]\n"),
                     ("  # GENERATED by scripts/build_mtx_launch.py (v2_job) -- do not hand-edit.\n"
                      "  # experiments/MTX/pretrain_v2.py: Sophon loader, epoch-seeded streams, fixed\n"
                      "  # validation sample, full-state auto-resume, per-epoch metrics and stream records.\n",
                      "  # GENERATED by scripts/build_ssl_rehearsal_job.py (through build_mtx_launch.v2_job) -- do not "
                      "hand-edit.\n")):
        if text.count(old) != 1:
            raise SystemExit(f"FATAL: the v2_job text no longer holds {old!r} once")
        text = text.replace(old, new)
    return NAME, text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    name, text = rehearsal_spec(a.tag)
    p = OUT_DIR / f"job-{name}.yaml"
    p.write_text(text)
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

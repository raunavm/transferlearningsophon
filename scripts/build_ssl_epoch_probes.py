#!/usr/bin/env python3
"""Frozen mean-token probes at epochs 10, 20 and 40 of self-supervised run 1 (user 21 Dec; states 9, 19, 39 of
mtx-mpmcfm-s1). Never a paper row. One CPU Job per state; each waits (polls every POLL_S seconds) until the state file
exists, so it can be launched early, then:

  subset    the X->bb and X->cc jets of the balanced test set (mpm_ip_check.py subset, the gate's Rej90 test jets)
  extract   extract_v2.py with the dress rehearsal's flags on train_N100000_s1, val, the first 102,400 test jets and the
            subset: the state (and, if <out>/reference.json is missing, the untrained start and the 188-class model)
  probe     experiments/EVAL/ssl_epoch_probe.py -> <out>/eNNN.json: the rehearsal's mean-token 188-class accuracy, gate
            g4's Rej90, gate g1's |d0| gain from the epoch's metrics, the references, and the epoch-20 stop rule

The states are kept for good by pretrain_v2 --keep-checkpoints window (EARLY_KEEP; checked here against the source and
in the pod against the run's recipe.json). /data is mounted read-only; the only writable path is OUT_SUB, at /out.

    python3 scripts/build_ssl_epoch_probes.py --ref <pushed tag or sha> [--storage-line 90] [--states 9 19 39]

Writes experiments/EVAL/k8s/job-ssl-epprobe-e<NNN>-raunav.yaml.
"""
import argparse
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import storage_line  # noqa: E402

OUT_DIR = ROOT / "experiments" / "EVAL" / "k8s"
IMAGE = ("gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning@"
         "sha256:db235b515a278198ebc6dc2c607c9c38cfb10e6b46e29ed2847ec9f4af6191e7")
RUN = "mtx-mpmcfm-s1"
RUN_DIR = f"/data/results/mtx_v2/{RUN}"
L188_DIR = "/data/results/mtx_v2/mtx-l188-s1"
GATE_JSON = "/data/results/mtx_v2/mtx-mpmcfm-s1-smoke1/smoke_gate.json"          # g4's values on the first smoke
REHEARSAL_EXTRACT = "/data/results/eval/ssl_rehearsal_1220/extract"               # its splits' manifests
OUT_SUB = f"results/eval/ssl_epoch_probes/{RUN}"
BAL = "/data/finetune/jc2_bal"
STATES = (9, 19, 39)
NUM_EPOCHS = 80
TEST_JETS = 102_400                     # the rehearsal's test prefix (build_ssl_rehearsal_job.TEST_JETS)
POLL_S = 600
DEADLINE_S = 10 * 24 * 3600             # the wait for state 39 included (~2.3 h an epoch)
CPU, MEM = "8", "48Gi"                  # 48Gi: the rehearsal's pod (extract_v2 loads test.parquet whole)
F = "/workspace/feat"
EXTRACT = ("python3 experiments/EVAL/extract_v2.py --run-dir $1 --rung $2 --num-classes $3 --checkpoints $4 "
           "--data-config configs/data/JetClassII_massreg.yaml --max-jets $6 --observers --feature-classes "
           "--prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows --diag-stride 0 --data-test $5 "
           f"--out {F}/$7/jc2bal/$8")


def kept_states() -> set:
    """pretrain_v2's EARLY_KEEP (read from the source: the run code is tagged and running) plus the last ten epochs."""
    tree = ast.parse((ROOT / "experiments" / "MTX" / "pretrain_v2.py").read_text())
    keep = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "EARLY_KEEP")
    return set(keep) | set(range(NUM_EPOCHS - 10, NUM_EPOCHS))


def name(state: int) -> str:
    return f"ssl-epprobe-e{state:03d}-raunav"


def script(state: int, line: int) -> list:
    st = f"{RUN_DIR}/net_epoch-{state}_state.pt"
    return [
        "exec > >(tee -a /out/e%03d.log) 2>&1" % state,
        f'[ -f /out/e{state:03d}.json ] && {{ echo "/out/e{state:03d}.json exists"; exit 0; }}',
        f"python3 -c \"import json, sys; r = json.load(open('{RUN_DIR}/recipe.json')); "
        f"sys.exit(0 if r['keep_checkpoints'] == 'window' and {state} in r['keep_epochs'] else 1)\" "
        f'|| {{ echo "FATAL: {RUN} does not keep state {state}"; exit 42; }}',
        "# wait for the state (written last of the epoch's metrics and state, by an atomic rename)",
        f"until [ -f {st} ]; do",
        f"  LAST=$(ls {RUN_DIR}/metrics | sed -n 's/^epoch-\\([0-9]*\\)\\.json$/\\1/p' | sort -n | tail -1)",
        f'  [ -n "${{LAST}}" ] && [ $((10#${{LAST}})) -gt {state} ] && '
        f'{{ echo "FATAL: epoch ${{LAST}} written, no state {state}"; exit 42; }}',
        f'  echo "$(date -u +%FT%TZ) waiting for state {state} (last epoch ${{LAST:-none}})"; sleep {POLL_S}',
        "done",
        "USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)",
        f'[ "${{USED}}" -le {line} ] || {{ echo "FATAL: /data is ${{USED}}% full"; exit 42; }}',
        "pip install --no-cache-dir -q scikit-learn pyarrow",
        f"python3 experiments/EVAL/mpm_ip_check.py subset --src {BAL}/test.parquet --dst /workspace/test_bbcc.parquet "
        "--out /workspace/test_bbcc.json",
        f"extract () {{ {EXTRACT}; }}",
        "sets () {",
        f"  extract $1 $2 $3 \"$4\" {BAL}/train_N100000_s1.parquet 0 $5 train_N100000",
        f"  extract $1 $2 $3 \"$4\" {BAL}/val.parquet 0 $5 val",
        f"  extract $1 $2 $3 \"$4\" {BAL}/test.parquet {TEST_JETS} $5 test",
        "  extract $1 $2 $3 \"$4\" /workspace/test_bbcc.parquet 0 $5 test_bbcc",
        "}",
        "if [ -f /out/reference.json ]; then",
        f"  sets {RUN_DIR} none 0 {state} {RUN}",
        "else",
        f'  sets {RUN_DIR} none 0 "{state} init" {RUN}',
        f"  sets {L188_DIR} L188 188 best70 mtx-l188-s1",
        "fi",
        f"python3 experiments/EVAL/ssl_epoch_probe.py --run-dir {RUN_DIR} --state {state} --features {F} --out-dir /out "
        f"--gate-json {GATE_JSON} --rehearsal-extract {REHEARSAL_EXTRACT}",
        f'echo "SSL EPOCH PROBE e{state:03d} COMPLETE"']


def job(state: int, ref: str, line: int) -> tuple:
    n = name(state)
    body = "\n".join("          " + x for x in script(state, line))
    return n, f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_ssl_epoch_probes.py -- frozen mean-token probe at state {state} (epoch {state + 1}) of
  # {RUN}: waits for the state, then CPU only. Never a paper row.
  name: {n}
  namespace: cms-ml
spec:
  backoffLimit: 1
  activeDeadlineSeconds: {DEADLINE_S}
  podFailurePolicy:
    rules:
    - action: FailJob
      onExitCodes: {{ containerName: main, operator: In, values: [42] }}
    - action: Ignore
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {IMAGE}
        command: ["/bin/bash", "-c"]
        env:
        - {{ name: REPO_REF, value: "{ref}" }}
        - {{ name: OMP_NUM_THREADS, value: "{CPU}" }}
        - {{ name: MKL_NUM_THREADS, value: "{CPU}" }}
        - name: NODE_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: spec.nodeName }} }}
        args:
        - |
          set -euo pipefail
          USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
          echo "PVC used: ${{USED}}%  node: ${{NODE_NAME}}"
          [ "${{USED}}" -le {line} ] || {{ echo "FATAL: /data is ${{USED}}% full"; exit 42; }}
          git clone -q https://github.com/raunavm/transferlearningsophon.git /workspace/repo
          cd /workspace/repo && git checkout -q "${{REPO_REF}}" && git rev-parse HEAD
{body}
        resources:
          requests: {{ memory: "{MEM}", cpu: "{CPU}", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "{MEM}", cpu: "{CPU}", ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data, readOnly: true }}
        - {{ name: data, mountPath: /out, subPath: {OUT_SUB} }}
        - {{ name: dshm, mountPath: /dev/shm }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
              # cannot resolve github.com (two test pods, 2026-10-31)
              - key: kubernetes.io/hostname
                operator: NotIn
                values: ["cph-dgx-node6.humboldt.edu"]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "4Gi" }}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="a pushed tag or commit of this repository")
    ap.add_argument("--states", type=int, nargs="+", default=list(STATES))
    storage_line.add_argument(ap)
    a = ap.parse_args(argv)
    line = storage_line.check(a.storage_line)
    gone = sorted(set(a.states) - kept_states())
    if gone:
        raise SystemExit(f"FATAL: pretrain_v2 --keep-checkpoints window deletes states {gone}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for s in a.states:
        n, text = job(s, a.ref, line)
        path = OUT_DIR / f"job-{n}.yaml"
        path.write_text(text)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

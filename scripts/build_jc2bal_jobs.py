#!/usr/bin/env python3
"""Jobs of the class-balanced JetClass-II sets (plan 3.4, 2026-10-31).

  stage    CPU: experiments/FT/stage_jc2_balanced.py -> /data/finetune/jc2_bal (census, balanced test,
           nested balanced training sets, validation, the pair sets)
  ref      CPU: the imputation reference of the missing-feature control (input_variants.py ref) from
           the balanced 1e5 training set -> /data/finetune/jc2_bal/impute_ref.npz
  extract  GPU (any but V100), one Indexed Job, one model per index (the 27 paper runs and the three
           untrained trunks): extract_v2.py on every balanced split (configs/data/JetClassII_massreg.yaml,
           native labels, every row kept); at the 1e6 training set, validation and test also the input
           variants mtop and mqg, and for the 188- and 17-class runs itop and iqg (plan 3.2) ->
           /data/results/eval/v2_linprobe_bal/<model>/{jc2bal,jc2bal_pairs}/<split>/<checkpoint>[.<variant>]
  fit      GPU (any but V100), one model per index: experiments/EVAL/probe_bal.py, the v4 linear probes
           (balanced JetClass-II at every size, the pairs, the variants; JetClass, top and quark/gluon
           refit on the v4 grid; the 512-unit hidden layer for the 188-class runs) -> .../fits_v4
  mlp      CPU, one model per index: the nonlinear probe on the balanced JetClass-II task and pairs, for
           the hierarchy levels, the three controlled partitions and the untrained trunks (PI scope;
           JetClass, top and quark/gluon are linprobe-mlp4's) -> .../fits_v4_mlp
  ref2     CPU: the version-2 imputation reference, with the displacement pools of each particle species
           (input_variants.py, itop4/iqg4) -> /data/finetune/jc2_bal/impute_ref_v2.npz
  xfill    GPU, one model per index (all 30): the fills of the absent inputs (PI 2026-11-01), extract_v2.py
           with the zero fill of the downstream configs plus mean fill and four-draw imputation, on every
           top and quark/gluon split the downstream probes read (configs, files and sizes from
           build_linprobe_jobs.DATASETS) and on the balanced JetClass-II 1e6 / validation / test sets
           -> /data/results/eval/v2_linprobe_fill/<model>/{top,qg,jc2bal}/<split>/<tag>[.<variant>]
  fitfill  GPU, one model per index: probe_bal.py --fill (zero / mean / imputed side by side, and the
           re-extracted zero fill checked against the stored features) -> .../fits_v4_fill
  kin      GPU (any but V100), one kinematic-only model per index (plan 3.7): top tagging only, its
           splits extracted with configs/finetune/TopReference_kin.yaml into the downstream probes'
           tree, the v4 linear probe (probe_bal.py --old-only top) and the nonlinear probe at the
           largest training set -> .../fits_v4, .../fits_v4_mlp. Refuses a run without DONE.
  sib      CPU, one model per index (all 30), off the bad nodes: probe_bal.py --sibling-pairs, the
           X->ee vs X->mumu linear probe on the stored balanced features -> .../fits_v4_sib,
           .../fits_v4_sib_probs (new folders)
  sibstage CPU: experiments/FT/stage_jc2_siblings.py -> /data/finetune/jc2_sib (every test jet of X->ee and
           X->mumu, PI 2026-11-05: the balanced test set's 5,000 each stop the ROC at 250)
  sibx     GPU, one model per index (all 30): their features (dataset jc2sib) and probe_bal.py
           --sibling-pairs --sibling-test -> .../fits_v4_sib2, .../fits_v4_sib2_probs (new folders)
  coarse   GPU, one model per index (all 30): probe_bal.py --coarse, the balanced JetClass-II probe on the
           43- and 17-class levels and the partition with no flavor boundary (PI 2026-11-07)
           -> .../fits_v4_coarse, .../fits_v4_coarse_probs (new folders)
  qcdhf    CPU, one pod: experiments/EVAL/qcd_hf_rejection.py, the X->bb discriminant's rejection of each
           QCD heavy-flavor subclass from the stored probes -> .../fits_v4_qcdhf (new folder)
  ckptid   CPU, one pod: experiments/EVAL/checkpoint_identity.py, whether each paper run's bestval is its
           best70 file -> /data/results/eval/v2_ckpt_identity/identity.json
  sophon   GPU, one pod: the released Sophon model's features on the frozen probes' splits, probe_released.py
           and qcd_hf_rejection.py -> /data/results/eval/v2_linprobe_sophon (new folder)
  attn     GPU (RTX 3090), one model per index (--models, default 27 paper runs + initbn-s1..3 + the SSL runs):
           experiments/EVAL/attentive_probe.py, the attentive probe on the frozen particle tokens, 188 classes,
           balanced train 1e6 / test -> /data/results/eval/v2_attn/<model>/; --smoke: one model, 1e5, two epochs
  extract / attn --models mtx-flavf0-s3: the flavor-boundary third runs (configs/arms/v2_flav_runs.txt, LEDGER
           2026-12-21; flav_models: best70, no input variants), each job named after its runs (jc2bal-x-flavf0-s3-raunav,
           jc2bal-attn-flavf0-s3-raunav); the paper runs' jobs and indices do not change
  pooled-ssl, pooledfit-ssl [--models mtx-mpmcfm-s<k> ...]: pooled and pooledfit for the self-supervised runs
           (configs/arms/v2_ssl_runs.txt; ssl_models: rung none, no output layer, best70), a job of their own
           (jc2bal-pooled-x-ssl-raunav, or named after the runs given); the 17 models' jobs do not change.
           attn --models of SSL runs alone: a job named after them (jc2bal-attn-mpmcfm-s1-raunav)
  attn-small-first, attn-small, attn-small-43: GPU (24 GB+), one model per index: experiments/EVAL/attentive_small.py, the
           attentive probe on 1e3, 1e4 and 1e5 labeled jets (ledger 2026-12-22): 17-class run 1 alone, the other 188- and
           17-class runs and the untrained networks, the 43-class runs -> /data/results/eval/v2_attn_small/N<N>/<model>/
  points-attn-small, points-fresh-cls: CPU, experiments/EVAL/gpu_check_points.py, their numbers and those of the fine-tuning
           with fresh class-attention layers (build_ft_budget_jobs.py fixed-fresh-cls)

    python3 scripts/build_jc2bal_jobs.py --tag mtx-s2.24 stage
"""
import argparse
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ssl_guards  # noqa: E402

OUT_DIR = ROOT / "experiments" / "FT" / "k8s" / "jc2bal"
BAL = "/data/finetune/jc2_bal"


def _launch():
    spec = importlib.util.spec_from_file_location("build_mtx_launch", ROOT / "scripts" / "build_mtx_launch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stage_val200k_spec(tag: str) -> tuple:
    """CPU: val_200k.parquet into the complete staging (stage_jc2_balanced.py --val-200k, PI 2026-11-15: one 200,000-jet
    validation set for every fine-tuning); nothing else in jc2_bal is written. Under 1 GB, so the finishing line."""
    name, text = stage_spec(tag, "jc2bal-val200k-raunav")
    text = text.replace('[ "${USED}" -le 85 ]', '[ "${USED}" -le 90 ]')
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.strip() == f"rm -rf {BAL}.staging")
    pad = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    assert lines[i + 4].strip() == 'echo "JC2BAL STAGE COMPLETE"', "stage_spec changed"
    lines[i:i + 5] = [pad + f"python3 experiments/FT/stage_jc2_balanced.py --out {BAL} --val-200k --workers 8",
                      pad + f"ls -la {BAL}; head -c 2000 {BAL}/manifest_val_200k.json",
                      pad + 'echo "JC2BAL VAL200K COMPLETE"']
    return name, "\n".join(lines) + "\n"


VAL_FIXED = (("/data/finetune/top_sub", "label"), ("/data/finetune/qg_v2_sub", "label"),
             ("/data/finetune/jc1", "onehot:label_QCD,label_Hbb,label_Hcc,label_Hgg,label_H4q,label_Hqql,label_Zqq,"
                                    "label_Wqq,label_Tbqq,label_Tbl"),
             ("/data/finetune/jc2_bal", "jet_label"))


def valfixed_spec(tag: str) -> tuple:
    """CPU: val_fixed.parquet (199,680 jets) beside every fine-tuning subset (experiments/FT/stage_val_fixed.py; PI
    2026-11-15); JetClass-II's from val_200k.parquet (stage_val200k_spec), the others from their val.parquet."""
    name, text = stage_val200k_spec(tag)
    text = text.replace("jc2bal-val200k-raunav", "valfixed-raunav")
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if "--val-200k" in ln)
    pad = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    cmds = []
    for d, lab in VAL_FIXED:
        src = f"{d}/val_200k.parquet" if d.endswith("jc2_bal") else f"{d}/val.parquet"
        cmds.append(pad + f"python3 experiments/FT/stage_val_fixed.py --src {src} --label {lab} --out {d}/val_fixed.parquet")
    lines[i:i + 3] = cmds + [pad + 'echo "VALFIXED COMPLETE"']
    return "valfixed-raunav", "\n".join(lines) + "\n"


def stage_spec(tag: str, name: str = "jc2bal-stage-raunav", out: str = BAL,
               stager: str = "experiments/FT/stage_jc2_balanced.py") -> tuple:
    launch = _launch()
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
pip install --no-cache-dir -q pyarrow==25.0.1 || exit 1
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 85 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
rm -rf {out}.staging
python3 {stager} --out {out}.staging --workers 8
mv {out}.staging {out}
du -sh {out}; ls -la {out}
echo "JC2BAL STAGE COMPLETE"
"""
    body = "\n".join(("          " + ln) if ln else "" for ln in script.splitlines())
    return name, f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_jc2bal_jobs.py -- class-balanced JetClass-II sets (plan 3.4). CPU.
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 1
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {launch.V2_IMAGE}
        command: ["/bin/bash", "-c"]
        args:
        - |
{body}
        resources:
          requests: {{ memory: "96Gi", cpu: "8", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "96Gi", cpu: "8", ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: jc2, mountPath: /jc2, readOnly: true }}
        - {{ name: data, mountPath: /data }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
      volumes:
      - name: jc2
        persistentVolumeClaim:
          claimName: tn-pvc-base-jetclass2
          readOnly: true
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
"""


LP_BAL = "/data/results/eval/v2_linprobe_bal"
PAPER_RUNS = ROOT / "configs" / "arms" / "v2_paper_runs.txt"
IMPUTE_ARMS = ("mtx-l188-", "mtx-r16q1-")          # imputed variants: 188- and 17-class runs only (PI)
CFG = "configs/data/JetClassII_massreg.yaml"
# Any GPU product (us-west, minus V2_BAD_NODES) for the extraction and probe jobs: the extraction left an
# L40 at 0% with one loader core at 100% (2026-11-01), so the GPU type does not set the speed; every
# product on the cluster (Pascal and newer) is supported by the image's torch 2.5.1. Manifests record it.
# pairs_test (2.1 M jets) read whole OOM-kills a 48Gi extraction pod; its three parts (split_spec) fit
PAIRS_TEST_PARTS = tuple(f"pairs_test_part{i}.parquet" for i in range(3))


# Start-up of the jobs that run on any GPU node. A node whose network or GPU is broken fails a pod in
# seconds and takes the next one: 70 attempts in 16 minutes burned indices 1-13 of jc2bal-x (2026-11-01).
# Clone and pip retry with pauses; a GPU that does not answer holds the pod two minutes before exit 43.
def _start(tag: str) -> str:
    return f"""retry () {{ for T in 1 2 3 4 5; do "$@" && return 0; echo "attempt $T failed: $1"; sleep 30; done; return 1; }}
clone () {{ mkdir -p /workspace && cd /workspace && rm -rf tls && git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git tls; }}
retry clone || exit 1
cd /workspace/tls
retry pip install --no-cache-dir -q pyarrow==25.0.1 || exit 1"""


GPU_CHECK = "python3 experiments/FT/gpu_probe.py || { sleep 120; exit 43; }"


def _probe_builder():
    spec = importlib.util.spec_from_file_location("build_linprobe_jobs", ROOT / "scripts" / "build_linprobe_jobs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def models() -> list:
    """(model, run directory, rung, classes, regression outputs, checkpoints, variants): the paper runs
    and the untrained trunks (with their BatchNorm twin)."""
    paper = {l.strip() for l in PAPER_RUNS.read_text().splitlines() if l.strip() and not l.startswith("#")}
    out = []
    for model, run, rung, k, reg, ckpts in _probe_builder().models():
        if model.startswith("init-"):
            out.append((model, run, rung, k, reg, ("init", "init_bn"), ("mtop", "mqg")))
        elif model in paper:
            v = ("mtop", "mqg", "itop", "iqg") if model.startswith(IMPUTE_ARMS) and "mass" not in model \
                else ("mtop", "mqg")
            out.append((model, run, rung, k, reg, ("best70",), v))
    return out


FLAV_RUNS = ROOT / "configs" / "arms" / "v2_flav_runs.txt"


def flav_models(names=()) -> list:
    """models()' rows of the flavor-boundary third runs (FLAV_RUNS, LEDGER 2026-12-21), outside models() so that no
    paper job's index moves: best70 only (no BatchNorm twin), no input variants (Fig. 3(b), Table A3 and check_claims
    read the pairs and the balanced task). names: these runs, in this order; all when empty."""
    flav = [l.strip() for l in FLAV_RUNS.read_text().splitlines() if l.strip() and not l.startswith("#")]
    rows = {m: (m, run, rung, k, reg, ("best70",), ()) for m, run, rung, k, reg, _c in _probe_builder().models()
            if m in flav}
    bad = [m for m in (names or flav) if m not in rows]
    if bad:
        raise SystemExit(f"FATAL: {bad} not flavor-boundary third runs of {FLAV_RUNS.name} with a run directory")
    return [rows[m] for m in (names or flav)]


def flav_job(prefix: str, names) -> str:
    """The job of these third runs alone, named after them (the paper runs' jobs keep their names)."""
    return f"{prefix}-" + "-".join(m.removeprefix("mtx-") for m in names) + "-raunav"


def ref_spec(tag: str, out: str = "impute_ref.npz", name: str = "jc2bal-ref-raunav") -> tuple:
    launch = _launch()
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
pip install --no-cache-dir -q pyarrow==25.0.1 || exit 1
[ -f {BAL}/DONE ] || {{ echo "FATAL: {BAL} is not staged"; exit 42; }}
[ ! -f {BAL}/{out} ] || {{ echo "{BAL}/{out} exists"; exit 0; }}
python3 experiments/EVAL/input_variants.py ref --data {BAL}/train_N100000_s1.parquet \\
  --data-config configs/data/JetClassII_base.yaml --max-jets 100000 --out {BAL}/{out}
echo "JC2BAL REF COMPLETE"
"""
    return name, _cpu_job(name, script, launch, "32Gi", "4", "the imputation reference (plan 3.2)")


def extract_spec(tag: str, parallelism: int, only: tuple = (), name: str = "jc2bal-x-raunav", names=()) -> tuple:
    """only: the models (indices into models()) of this job, in order; all when empty. names: the flavor-boundary
    third runs instead (flav_models), job flav_job("jc2bal-x", names) unless name is given."""
    launch = _launch()
    if names and only:
        raise SystemExit("FATAL: --only indexes the paper runs; give --models or --only")
    if names:
        ms = flav_models(names)
        name = flav_job("jc2bal-x", names) if name == "jc2bal-x-raunav" else name
    else:
        ms = models()
        ms = [ms[i] for i in only] if only else ms
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={launch.V2_ROOT}/{run}; RUNG={rung}; K={k}; REG={reg}; "
                    f'CKPTS="{" ".join(c)}"; VARIANTS="{" ".join(v)}";;\n'
                    for i, (m, run, rung, k, reg, c, v) in enumerate(ms))
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {LP_BAL}/${{MODEL}}/DONE ] && {{ echo "${{MODEL}} done"; exit 0; }}
[ -f {BAL}/DONE ] && [ -f {BAL}/impute_ref.npz ] && [ -f {BAL}/{PAIRS_TEST_PARTS[-1]} ] || {{ echo "FATAL: {BAL} not staged"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 85 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
# extract DATASET SPLIT "FILES" [variants]: one pass over the files, every checkpoint (and variant);
# a set whose every checkpoint directory has its manifest (written last) is done
extract () {{
  OUT={LP_BAL}/${{MODEL}}/$1/$2; FILES=$3; shift 3
  TAGS=""; for C in ${{CKPTS}}; do TAGS="${{TAGS}} ${{C}}"; [ "${{1:-}}" != --variants ] || for V in ${{VARIANTS}}; do TAGS="${{TAGS}} ${{C}}.${{V}}"; done; done
  ALL=1; for T in ${{TAGS}}; do [ -f ${{OUT}}/${{T}}/manifest.json ] || ALL=0; done
  [ ${{ALL}} = 0 ] || {{ echo "${{OUT}} done"; return 0; }}
  python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} --num-classes ${{K}} \\
    --num-reg ${{REG}} --checkpoints ${{CKPTS}} --data-config {CFG} --max-jets 0 \\
    --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
    --diag-stride 0 --no-pooled --data-test ${{FILES}} "$@" --out ${{OUT}} || exit 1
}}
for N in 1000 10000 100000; do extract jc2bal train_N${{N}} {BAL}/train_N${{N}}_s1.parquet; done
for S in train_N1000000:train_N1000000_s1 val:val test:test; do
  extract jc2bal ${{S%%:*}} {BAL}/${{S##*:}}.parquet --variants ${{VARIANTS}} --impute-ref {BAL}/impute_ref.npz
done
extract jc2bal_pairs train {BAL}/pairs_train.parquet
extract jc2bal_pairs test "{" ".join(f"{BAL}/{p}" for p in PAIRS_TEST_PARTS)}"
touch {LP_BAL}/${{MODEL}}/DONE
echo "JC2BAL X ${{MODEL}} COMPLETE"
"""
    body = "\n".join(("          " + ln) if ln else "" for ln in script.splitlines())
    exclude = ", ".join(f'"{n}"' for n in launch.V2_BAD_NODES + launch.V2_LATER_BAD_NODES)
    return name, f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_jc2bal_jobs.py -- features on the class-balanced JetClass-II sets (plan 3.2, 3.4).
  name: {name}
  namespace: cms-ml
spec:
  completionMode: Indexed
  completions: {len(ms)}
  parallelism: {parallelism}
  backoffLimitPerIndex: 6
  podFailurePolicy:
    rules:
    - action: FailIndex
      onExitCodes: {{ containerName: main, operator: In, values: [42] }}
    - action: Ignore
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {launch.V2_IMAGE}
        command: ["/bin/bash", "-c"]
        args:
        - |
{body}
        resources:
          requests: {{ memory: "48Gi", cpu: "2", nvidia.com/gpu: "1", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "48Gi", cpu: "2", nvidia.com/gpu: "1", ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
        - {{ name: dshm, mountPath: /dev/shm }}
      tolerations:
      - {{ key: "nvidia.com/gpu", operator: "Exists", effect: "PreferNoSchedule" }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
              - key: kubernetes.io/hostname
                operator: NotIn
                values: [{exclude}]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "8Gi" }}
"""


MLP_SCOPE = ("mtx-l188-", "mtx-l162-", "mtx-r42q1-", "mtx-r16q1-s", "mtx-flavf", "init-")
HIDDEN = ("mtx-l188-",)


def _indexed(name: str, script_body: str, n: int, parallelism: int, gpu: bool, mem: str, cpu: str, what: str,
             exclude=None, products=()) -> str:
    """exclude: keep off V2_BAD_NODES + V2_LATER_BAD_NODES (default: GPU jobs only, as launched). products: the
    nvidia.com/gpu.product labels allowed (default: any)."""
    launch = _launch()
    body = "\n".join(("          " + ln) if ln else "" for ln in script_body.splitlines())
    nodes = ", ".join(f'"{x}"' for x in launch.V2_BAD_NODES + launch.V2_LATER_BAD_NODES)
    gpu_req = ', nvidia.com/gpu: "1"' if gpu else ""
    gpu_aff = (f"""
              - key: kubernetes.io/hostname
                operator: NotIn
                values: [{nodes}]""" if (gpu if exclude is None else exclude) else "")
    if products:
        gpu_aff += f"""
              - key: nvidia.com/gpu.product
                operator: In
                values: [{", ".join(f'"{g}"' for g in products)}]"""
    tol = ("""      tolerations:
      - { key: "nvidia.com/gpu", operator: "Exists", effect: "PreferNoSchedule" }
""" if gpu else "")
    return f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_jc2bal_jobs.py -- {what}.
  name: {name}
  namespace: cms-ml
spec:
  completionMode: Indexed
  completions: {n}
  parallelism: {parallelism}
  backoffLimitPerIndex: 6
  podFailurePolicy:
    rules:
    - action: FailIndex
      onExitCodes: {{ containerName: main, operator: In, values: [42] }}
    - action: Ignore
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {launch.V2_IMAGE}
        command: ["/bin/bash", "-c"]
        args:
        - |
{body}
        resources:
          requests: {{ memory: "{mem}", cpu: "{cpu}"{gpu_req}, ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "{mem}", cpu: "{cpu}"{gpu_req}, ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
        - {{ name: dshm, mountPath: /dev/shm }}
{tol}      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]{gpu_aff}
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "8Gi" }}
"""


def fit_spec(tag: str, parallelism: int, mlp: bool, only: tuple = (), name: str = "") -> tuple:
    """only: the models (indices into the job's model list) of this job, in order; all when empty."""
    ms = [m for m in models() if not mlp or m[0].startswith(MLP_SCOPE)]
    ms = [ms[i] for i in only] if only else ms
    out = "fits_v4_mlp" if mlp else "fits_v4"
    cases = ""
    for i, (m, run, rung, k, reg, c, v) in enumerate(ms):
        extra = "--mlp --mlp-datasets jc2bal" if mlp else (
            f"--variants {' '.join(v)} --probs-out {LP_BAL}/fits_v4_probs"
            + (" --hidden" if m.startswith(HIDDEN) else ""))
        cases += f'  {i}) MODEL={m}; CKPTS="{" ".join(c)}"; EXTRA="{extra}";;\n'
    name = name or f"jc2bal-{'mlp' if mlp else 'fit'}-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {LP_BAL}/${{MODEL}}/DONE ] || {{ echo "FATAL: ${{MODEL}} is not extracted"; exit 42; }}
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints ${{CKPTS}} ${{EXTRA}} --out {LP_BAL}/{out}
echo "JC2BAL {'MLP' if mlp else 'FIT'} ${{MODEL}} COMPLETE"
"""
    what = ("nonlinear probes on the balanced JetClass-II task and pairs (plan 3.3). CPU" if mlp
            else "v4 linear probes (plan 2.3, 3.2, 3.4, 3.5). GPU")
    return name, _indexed(name, script, len(ms), parallelism, not mlp, "64Gi" if mlp else "48Gi",
                          "8" if mlp else "4", what)


def sib_spec(tag: str, parallelism: int) -> tuple:
    """CPU, one model per index (all 30): probe_bal.py --sibling-pairs (X->ee vs X->mumu on the stored
    balanced features) -> new folders fits_v4_sib, fits_v4_sib_probs. Kept off the bad nodes."""
    ms = models()
    cases = "".join(f'  {i}) MODEL={m}; CKPTS="{" ".join(c)}";;\n' for i, (m, _r, _g, _k, _e, c, _v) in enumerate(ms))
    name = "jc2bal-sib-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {LP_BAL}/${{MODEL}}/DONE ] || {{ echo "FATAL: ${{MODEL}} is not extracted"; exit 42; }}
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints ${{CKPTS}} --sibling-pairs \\
  --out {LP_BAL}/fits_v4_sib --probs-out {LP_BAL}/fits_v4_sib_probs
echo "JC2BAL SIB ${{MODEL}} COMPLETE"
"""
    return name, _indexed(name, script, len(ms), parallelism, False, "16Gi", "4",
                          "linear probe on X->ee vs X->mumu, the balanced sets (ROC redesign 2026-11-02). CPU",
                          exclude=True)


SIB = "/data/finetune/jc2_sib"      # every test jet of X->ee and X->mumu (stage_jc2_siblings.py)


def sibstage_spec(tag: str) -> tuple:
    return stage_spec(tag, "jc2sib-stage-raunav", SIB, "experiments/FT/stage_jc2_siblings.py")


def sibx_spec(tag: str, parallelism: int) -> tuple:
    """GPU, one model per index (all 30): the features of every test jet of X->ee and X->mumu, then
    probe_bal.py --sibling-pairs --sibling-test -> new folders fits_v4_sib2, fits_v4_sib2_probs."""
    launch = _launch()
    ms = models()
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={launch.V2_ROOT}/{run}; RUNG={rung}; K={k}; REG={reg}; "
                    f'CKPTS="{" ".join(c)}";;\n' for i, (m, run, rung, k, reg, c, _v) in enumerate(ms))
    name = "jc2sib-x-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {LP_BAL}/fits_v4_sib2/${{MODEL}}.json ] && {{ echo "${{MODEL}} done"; exit 0; }}
[ -f {SIB}/DONE ] && [ -f {LP_BAL}/${{MODEL}}/DONE ] || {{ echo "FATAL: {SIB} or ${{MODEL}}'s balanced features missing"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 85 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
OUT={LP_BAL}/${{MODEL}}/jc2sib/test
ALL=1; for C in ${{CKPTS}}; do [ -f ${{OUT}}/${{C}}/manifest.json ] || ALL=0; done
[ ${{ALL}} = 1 ] || python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} --num-classes ${{K}} \\
  --num-reg ${{REG}} --checkpoints ${{CKPTS}} --data-config {CFG} --max-jets 0 \\
  --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
  --diag-stride 0 --no-pooled --data-test {SIB}/test.parquet --out ${{OUT}} || exit 1
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints ${{CKPTS}} --sibling-pairs --sibling-test \\
  --out {LP_BAL}/fits_v4_sib2 --probs-out {LP_BAL}/fits_v4_sib2_probs
echo "JC2SIB ${{MODEL}} COMPLETE"
"""
    return name, _indexed(name, script, len(ms), parallelism, True, "48Gi", "4",
                          "every test jet of X->ee and X->mumu: features and the linear probe (PI 2026-11-05)")


FILL_ROOT = "/data/results/eval/v2_linprobe_fill"           # experiments/EVAL/probe_bal.py FILL_ROOT
REF2 = f"{BAL}/impute_ref_v2.npz"
FILL_VARIANTS = {"top": "ntop itop4", "qg": "nqg iqg4", "jc2bal": "ntop nqg itop4 iqg4"}   # probe_bal.FILLS


def xfill_spec(tag: str, parallelism: int) -> tuple:
    """Every model's fills of the absent inputs: the downstream probes' top and quark/gluon splits
    (build_linprobe_jobs.DATASETS: same configs, files and sizes, so the zero fill reproduces the
    stored features) and the balanced JetClass-II sets the missing-feature table reads."""
    pb = _probe_builder()
    ms = models()
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={_launch().V2_ROOT}/{run}; RUNG={rung}; K={k}; REG={reg}; "
                    f'CKPTS="{" ".join(c)}";;\n' for i, (m, run, rung, k, reg, c, _v) in enumerate(ms))
    calls = ""
    for ds in ("top", "qg"):
        sizes, cfg, extra = pb.DATASETS[ds]
        for n in sizes:
            calls += f'extract {ds} train_N{n} {cfg} "{FILL_VARIANTS[ds]}" "{pb.TRAIN_DIR[ds]}/train_N{n}_s1.parquet"\n'
        for split, (maxj, files) in extra.items():
            if maxj:
                raise SystemExit(f"FATAL: {ds}/{split} is read with --max-jets {maxj}")
            calls += f'extract {ds} {split} {cfg} "{FILL_VARIANTS[ds]}" "{files}"\n'
    for split, f in (("train_N1000000", "train_N1000000_s1"), ("val", "val"), ("test", "test")):
        calls += f'extract jc2bal {split} {CFG} "{FILL_VARIANTS["jc2bal"]}" "{BAL}/{f}.parquet"\n'
    name = "jc2bal-xfill-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {FILL_ROOT}/${{MODEL}}/DONE ] && {{ echo "${{MODEL}} done"; exit 0; }}
[ -f {REF2} ] || {{ echo "FATAL: {REF2} missing (ref2 job)"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 85 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
# extract DATASET SPLIT CONFIG "VARIANTS" "FILES": one pass, every checkpoint and its fills; a set whose
# every directory has its manifest (written last) is done
extract () {{
  OUT={FILL_ROOT}/${{MODEL}}/$1/$2; CFGX=$3; VARS=$4; FILES=$5
  ALL=1; for C in ${{CKPTS}}; do for T in ${{C}} $(for V in ${{VARS}}; do echo ${{C}}.${{V}}; done); do
    [ -f ${{OUT}}/${{T}}/manifest.json ] || ALL=0; done; done
  [ ${{ALL}} = 0 ] || {{ echo "${{OUT}} done"; return 0; }}
  python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} --num-classes ${{K}} \\
    --num-reg ${{REG}} --checkpoints ${{CKPTS}} --data-config ${{CFGX}} --max-jets 0 \\
    --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
    --diag-stride 0 --no-pooled --data-test ${{FILES}} --variants ${{VARS}} --impute-ref {REF2} \\
    --out ${{OUT}} || exit 1
}}
{calls}touch {FILL_ROOT}/${{MODEL}}/DONE
echo "JC2BAL XFILL ${{MODEL}} COMPLETE"
"""
    # weaver holds a whole file per fetch: the 1.6M-jet quark/gluon training file OOM-killed a 48Gi pod
    # (2026-11-01); the downstream extraction it reproduces ran at build_linprobe_jobs.X_MEM
    return name, _indexed(name, script, len(ms), parallelism, True, _probe_builder().X_MEM, "2",
                          "the fills of the absent inputs, every model (PI 2026-11-01). GPU")


def fitfill_spec(tag: str, parallelism: int) -> tuple:
    ms = models()
    cases = "".join(f'  {i}) MODEL={m}; CKPTS="{" ".join(c)}";;\n' for i, (m, _r, _g, _k, _e, c, _v) in enumerate(ms))
    name = "jc2bal-fitfill-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {FILL_ROOT}/${{MODEL}}/DONE ] || {{ echo "FATAL: ${{MODEL}}'s fills are not extracted"; exit 42; }}
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints ${{CKPTS}} --fill \\
  --out {LP_BAL}/fits_v4_fill --probs-out {LP_BAL}/fits_v4_fill_probs
echo "JC2BAL FITFILL ${{MODEL}} COMPLETE"
"""
    return name, _indexed(name, script, len(ms), parallelism, True, "48Gi", "4",
                          "linear probes on the fills of the absent inputs (PI 2026-11-01). GPU")


HEAD_ROOT = "/data/results/eval/v2_head"
HEAD_MODELS = ("l188", "l162", "r42q1", "r16q1", "l162mass", "r16q1mass")


def masscurves_spec(tag: str) -> tuple:
    """CPU: the mass-response histograms and the sculpting curve (JS distance on a grid of QCD
    efficiencies) of every model with head outputs (the hierarchy and the mass-output runs)."""
    launch = _launch()
    name = "masscurves-raunav"
    paper = [l.strip() for l in PAPER_RUNS.read_text().splitlines() if l.strip() and not l.startswith("#")]
    models = [m for m in paper if m[len("mtx-"):].split("-")[0] in HEAD_MODELS]
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
OUT={HEAD_ROOT}/curves_v2
mkdir -p ${{OUT}}
for M in {' '.join(models)}; do
  H={HEAD_ROOT}/${{M}}/test/best70
  [ -f ${{H}}/head_outputs.npz ] || {{ echo "FATAL: no head outputs for ${{M}}"; exit 42; }}
  [ -f ${{OUT}}/${{M}}_sculpting_v2.json ] || python3 experiments/EVAL/mass_sculpting.py --head ${{H}} --out ${{OUT}}/${{M}}_sculpting_v2.json
  [ -f ${{OUT}}/${{M}}_response.json ] || python3 experiments/EVAL/mass_response_hist.py --head ${{H}} --out ${{OUT}}/${{M}}_response.json
done
echo "MASSCURVES COMPLETE"
"""
    return name, _cpu_job(name, script, launch, "32Gi", "4", "mass-response histograms and sculpting curves")


def _cpu_job(name: str, script: str, launch, mem: str, cpu: str, what: str) -> str:
    body = "\n".join(("          " + ln) if ln else "" for ln in script.splitlines())
    return f"""apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_jc2bal_jobs.py -- {what}. CPU.
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 1
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {launch.V2_IMAGE}
        command: ["/bin/bash", "-c"]
        args:
        - |
{body}
        resources:
          requests: {{ memory: "{mem}", cpu: "{cpu}", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "{mem}", cpu: "{cpu}", ephemeral-storage: "20Gi" }}
        volumeMounts:
        - {{ name: data, mountPath: /data }}
        - {{ name: dshm, mountPath: /dev/shm }}
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: topology.kubernetes.io/region
                operator: In
                values: ["us-west"]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      # weaver's DataLoader workers need more than the pod's default 64 MB of shared memory
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "8Gi" }}
"""


KIN_MODELS = (("mtx-l188kin-s1", "L188", 188),)      # the 17-class kinematic-only run was stopped for good (2026-11-01)
TOP_SIZES = (1_000, 10_000, 100_000, 1_200_000)     # scripts/build_ft_jobs.py BENCH_SIZES["top"]
LP_OLD = "/data/results/eval/v2_linprobe"           # experiments/EVAL/probe_bal.py OLD_ROOT


def split_spec(tag: str) -> tuple:
    launch = _launch()
    name = "jc2bal-split-raunav"
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
pip install --no-cache-dir -q pyarrow==25.0.1 || exit 1
[ -f {BAL}/DONE ] || {{ echo "FATAL: {BAL} is not staged"; exit 42; }}
[ ! -f {BAL}/{PAIRS_TEST_PARTS[-1]} ] || {{ echo "{BAL}/{PAIRS_TEST_PARTS[-1]} exists"; exit 0; }}
python3 experiments/FT/split_parquet.py {BAL}/pairs_test.parquet --parts {len(PAIRS_TEST_PARTS)}
echo "JC2BAL SPLIT COMPLETE"
"""
    return name, _cpu_job(name, script, launch, "16Gi", "2", "pairs_test in three parts for the extraction")


def kin_spec(tag: str) -> tuple:
    launch = _launch()
    name = "jc2bal-kin-raunav"
    cases = "".join(f"  {i}) MODEL={m}; RUNG={rung}; K={k};;\n" for i, (m, rung, k) in enumerate(KIN_MODELS))
    top = "/data/finetune/top_sub"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
RUN_DIR={launch.V2_ROOT}/${{MODEL}}
[ -f ${{RUN_DIR}}/DONE ] || {{ echo "FATAL: ${{RUN_DIR}} has not finished"; exit 42; }}
[ ! -f {LP_BAL}/fits_v4_mlp/${{MODEL}}.json ] || {{ echo "${{MODEL}} done"; exit 0; }}
{GPU_CHECK}
extract () {{
  OUT={LP_OLD}/${{MODEL}}/top/$1; FILE=$2
  [ -f ${{OUT}}/best70/manifest.json ] && return 0
  python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} --num-classes ${{K}} \\
    --num-reg 0 --checkpoints best70 --data-config configs/finetune/TopReference_kin.yaml --max-jets 0 \\
    --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
    --diag-stride 0 --no-pooled --data-test ${{FILE}} --out ${{OUT}} || exit 1
}}
for N in {" ".join(map(str, TOP_SIZES))}; do extract train_N${{N}} {top}/train_N${{N}}_s1.parquet; done
extract val {top}/val.parquet
extract test /data/finetune/top/top_test.parquet
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints best70 --old-only top \\
  --out {LP_BAL}/fits_v4 --probs-out {LP_BAL}/fits_v4_probs
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints best70 --mlp --mlp-datasets top \\
  --out {LP_BAL}/fits_v4_mlp
echo "JC2BAL KIN ${{MODEL}} COMPLETE"
"""
    return name, _indexed(name, script, len(KIN_MODELS), len(KIN_MODELS), True, "48Gi", "4",
                          "top-tagging probes of the kinematic-only models (plan 3.7)")


COARSE = ("R42_Q1", "R16_Q1", "FLAV_F0")       # experiments/EVAL/probe_bal.py COARSE_MAPS


def coarse_spec(tag: str, parallelism: int) -> tuple:
    """GPU, one model per index (all 30): probe_bal.py --coarse, the balanced JetClass-II probe on the
    43- and 17-class levels and the partition with no flavor boundary (PI 2026-11-07) -> new folders
    fits_v4_coarse, fits_v4_coarse_probs."""
    ms = models()
    cases = "".join(f'  {i}) MODEL={m}; CKPTS="{" ".join(c)}";;\n' for i, (m, _r, _g, _k, _e, c, _v) in enumerate(ms))
    name = "jc2bal-coarse-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {LP_BAL}/${{MODEL}}/DONE ] || {{ echo "FATAL: ${{MODEL}} is not extracted"; exit 42; }}
python3 experiments/EVAL/probe_bal.py --model ${{MODEL}} --checkpoints ${{CKPTS}} --coarse {" ".join(COARSE)} \\
  --out {LP_BAL}/fits_v4_coarse --probs-out {LP_BAL}/fits_v4_coarse_probs
echo "JC2BAL COARSE ${{MODEL}} COMPLETE"
"""
    return name, _indexed(name, script, len(ms), parallelism, True, "48Gi", "4",
                          "linear probes on the coarse label sets, balanced JetClass-II (PI 2026-11-07). GPU")


def qcdhf_spec(tag: str) -> tuple:
    """CPU, one pod: experiments/EVAL/qcd_hf_rejection.py for every model from the stored probes
    (fits_v4_probs) and test features -> new folder fits_v4_qcdhf."""
    launch = _launch()
    loop = "".join(f"[ -f {LP_BAL}/fits_v4_qcdhf/{m}.json ] || python3 experiments/EVAL/qcd_hf_rejection.py "
                   f"--model {m} --checkpoints {' '.join(c)} --probs-root {LP_BAL}/fits_v4_probs "
                   f"--features-root {LP_BAL} --out {LP_BAL}/fits_v4_qcdhf\n"
                   for m, _r, _g, _k, _e, c, _v in models())
    name = "jc2bal-qcdhf-raunav"
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
{loop}echo "JC2BAL QCDHF COMPLETE"
"""
    return name, _cpu_job(name, script, launch, "24Gi", "4", "QCD heavy-flavor rejection by the X->bb discriminant")


CKPT_ID = "/data/results/eval/v2_ckpt_identity/identity.json"


def ckptid_spec(tag: str) -> tuple:
    """CPU, one pod: experiments/EVAL/checkpoint_identity.py, which paper runs' bestval is best70's file."""
    launch = _launch()
    name = "ckpt-identity-raunav"
    script = f"""set -euo pipefail
git clone -q --depth 1 --branch {tag} https://github.com/raunavm/transferlearningsophon.git /workspace/tls
cd /workspace/tls
python3 experiments/EVAL/checkpoint_identity.py --runs {PAPER_RUNS.relative_to(ROOT)} --root {launch.V2_ROOT} --out {CKPT_ID}
echo "CKPT IDENTITY COMPLETE"
"""
    return name, _cpu_job(name, script, launch, "4Gi", "1", "bestval against best70 for every paper run")


# The released Sophon model (arXiv:2405.12972; massreg-e0b-extract, RUNS.csv), pinned by its sha256
SOPHON_URL = "https://huggingface.co/jet-universe/sophon/resolve/main/models/JetClassII_Sophon/model.pt"
SOPHON_SHA256 = "cc7c33b522e796b5bbf0aa9bb5b01361c964f4ef3acebdd9682d7519c095b824"
SOPHON_ROOT = "/data/results/eval/v2_linprobe_sophon"
SOPHON_MODEL, SOPHON_TAG = "sophon-released", "released"


def sophon_spec(tag: str) -> tuple:
    """GPU, one pod: the released Sophon model's class-token features on every split our models' frozen
    probes read (balanced JetClass-II with its config; JetClass, top and quark/gluon with Herwig with the
    downstream configs and files of build_linprobe_jobs.DATASETS, so the same inputs are zero-filled),
    then probe_released.py (the fits_v4 probes and the coarse label sets) and qcd_hf_rejection.py."""
    pb = _probe_builder()
    ck = f"/workspace/sophon/{SOPHON_TAG}.pt"
    calls = "".join(f"extract jc2bal train_N{n} {CFG} 0 {BAL}/train_N{n}_s1.parquet\n" for n in (1000, 10000, 100000, 1000000))
    calls += f"extract jc2bal val {CFG} 0 {BAL}/val.parquet\nextract jc2bal test {CFG} 0 {BAL}/test.parquet\n"
    for ds in ("jc1", "top", "qg"):
        sizes, cfg, extra = pb.DATASETS[ds]
        calls += "".join(f"extract {ds} train_N{n} {cfg} 0 {pb.TRAIN_DIR[ds]}/train_N{n}_s1.parquet\n" for n in sizes)
        for split, (maxj, files) in extra.items():
            calls += f"extract {ds} {split} {cfg} {maxj} {files}\n"
    out = f"{SOPHON_ROOT}/{SOPHON_MODEL}"
    name = "sophon-probe-raunav"
    script = f"""set -euo pipefail
{_start(tag)}
[ -f {SOPHON_ROOT}/fits_v4_qcdhf/{SOPHON_MODEL}.json ] && {{ echo "{SOPHON_MODEL} done"; exit 0; }}
[ -f {BAL}/DONE ] || {{ echo "FATAL: {BAL} not staged"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 85 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
mkdir -p /workspace/sophon
retry python3 -c "import urllib.request; urllib.request.urlretrieve('{SOPHON_URL}', '{ck}')" || exit 1
GOT=$(sha256sum {ck} | cut -d' ' -f1)
[ "${{GOT}}" = "{SOPHON_SHA256}" ] || {{ echo "FATAL: {ck} sha256 ${{GOT}}"; exit 42; }}
TEST1=""
for C in {pb.BF.JC1_CLASSES}; do
  for f in $(ls /data/JetClass/Pythia/test_20M/${{C}}_*.root | sort | head -2); do TEST1="${{TEST1}} ${{f}}"; done
done
[ "$(echo ${{TEST1}} | wc -w)" -eq 20 ] || {{ echo "FATAL: expected 20 JetClass test files"; exit 42; }}
# extract DATASET SPLIT CONFIG MAX_JETS FILES...: the split's features; a split with its manifest is done
extract () {{
  OUT={out}/$1/$2; CFGX=$3; MAXJ=$4; shift 4
  [ -f ${{OUT}}/{SOPHON_TAG}/manifest.json ] && return 0
  python3 experiments/EVAL/extract_v2.py --run-dir /workspace/sophon --rung L188 --num-classes 188 \\
    --num-reg 0 --checkpoints {ck} --data-config ${{CFGX}} --max-jets ${{MAXJ}} \\
    --observers --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
    --diag-stride 0 --no-pooled --data-test "$@" --out ${{OUT}} || exit 1
}}
{calls}python3 experiments/EVAL/probe_released.py --model {SOPHON_MODEL} --checkpoints {SOPHON_TAG} --root {SOPHON_ROOT} \\
  --coarse {" ".join(COARSE)} --out {SOPHON_ROOT}/fits_v4 --probs-out {SOPHON_ROOT}/fits_v4_probs
python3 experiments/EVAL/qcd_hf_rejection.py --model {SOPHON_MODEL} --checkpoints {SOPHON_TAG} \\
  --probs-root {SOPHON_ROOT}/fits_v4_probs --features-root {SOPHON_ROOT} --out {SOPHON_ROOT}/fits_v4_qcdhf
echo "SOPHON PROBE COMPLETE"
"""
    return name, _indexed(name, script, 1, 1, True, pb.X_MEM, "4",
                          "the released Sophon model as a reference row of the frozen probes (PI 2026-11-07). GPU")


def _indices(spec: str) -> tuple:
    out = []
    for part in filter(None, spec.split(",")):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return tuple(out)


# ------------------------------------------------------------------ ledger 38 E8: pooled particle tokens
POOL_ROOT = "/data/results/eval/v2_pooled_bal"
POOL_MODELS = tuple(f"mtx-{a}-s{s}" for a in ("l188", "l162", "r42q1", "r16q1") for s in (1, 2, 3)) + (
    "mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2")


def _one_retry(text: str) -> str:
    """ledger 38: backoffLimit 1 for these jobs."""
    if text.count("backoffLimitPerIndex: 6") != 1:
        raise SystemExit("FATAL: the job text has no single backoffLimitPerIndex to set")
    return text.replace("backoffLimitPerIndex: 6", "backoffLimitPerIndex: 1")


def bbccstage_spec(tag: str) -> tuple:
    """jc2bal-bbcc-stage-raunav: the X->bb vs X->cc rows of the pair sets on their own (stage_bbcc_pairs.py). CPU."""
    script = f"""set -euo pipefail
{_start(tag)}
[ -f {BAL}/pairs_index.npz ] && [ -f {BAL}/{PAIRS_TEST_PARTS[-1]} ] || {{ echo "FATAL: {BAL} not staged"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 90 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
python3 -c 'import resource, subprocess, sys, time; t = time.time(); r = subprocess.call(sys.argv[1:]); print("PEAK_RSS_MIB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, "SECONDS", round(time.time() - t)); sys.exit(r)' python3 experiments/EVAL/stage_bbcc_pairs.py --bal {BAL}
"""
    name = "jc2bal-bbcc-stage-raunav"
    return name, _one_retry(_indexed(name, script, 1, 1, False, "8Gi", "2", "ledger 38 E8: the bb/cc pair rows staged alone"))


# the self-supervised runs (masked particle modelling, flow-matching head; LEDGER 2026-12-18): read by pooled-ssl,
# pooledfit-ssl and attn (ATTN_SSL)
SSL_RUNS = tuple(ln.strip() for ln in (ROOT / "configs" / "arms" / "v2_ssl_runs.txt").read_text().splitlines()
                 if ln.strip() and not ln.startswith("#"))


def ssl_models(names=()) -> list:
    """(model, run directory, rung, classes, regression outputs, checkpoints) of the self-supervised runs, as the dress
    rehearsal extracted them (scripts/build_ssl_rehearsal_job.py): rung none, no output layer (K = 0, REG = 0:
    extract_v2.load_headless keeps trunk.* and drops decoder.*), checkpoint best70 (ft_v2.window_best: the first
    minimum of the validation loss in epochs 70-79). names: these runs, in this order; all when empty."""
    bad = [m for m in names if m not in SSL_RUNS]
    if bad:
        raise SystemExit(f"FATAL: {bad} not self-supervised runs of configs/arms/v2_ssl_runs.txt")
    return [(m, m, "none", 0, 0, ("best70",)) for m in (names or SSL_RUNS)]


def _ssl_job(prefix: str, names) -> str:
    """The SSL runs' own job: <prefix>-ssl-raunav for all of them, else named after the runs given."""
    return f"{prefix}-ssl-raunav" if not names or tuple(names) == SSL_RUNS else flav_job(prefix, names)


def pooled_spec(tag: str, parallelism: int, mem: str, only: tuple = (), name: str = "jc2bal-pooled-x-raunav") -> tuple:
    """jc2bal-pooled-x-raunav: pooled particle tokens (extract_v2 without --no-pooled) of the 17 models on the class-
    balanced train_N1000000, val and test sets and on the staged bb/cc pair subsets. GPU, one model a pod."""
    ms = {m: (m, run, rung, k, reg, c) for m, run, rung, k, reg, c, _v in models()}
    want = [ms[m] for m in POOL_MODELS]
    want = [want[i] for i in only] if only else want
    return name, _pooled_text(tag, parallelism, mem, want, name, "")


def pooled_ssl_spec(tag: str, parallelism: int, mem: str, names=()) -> tuple:
    """pooled_spec's job for the self-supervised runs (ssl_models), each refused until its run has its DONE."""
    name = _ssl_job("jc2bal-pooled-x", names)
    guard = '[ -f ${RUN_DIR}/DONE ] || { echo "FATAL: ${RUN_DIR} has not finished"; exit 42; }\n'
    return name, _pooled_text(tag, parallelism, mem, ssl_models(names), name, guard)


def _pooled_text(tag: str, parallelism: int, mem: str, want: list, name: str, guard: str) -> str:
    launch = _launch()
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={launch.V2_ROOT}/{run}; RUNG={rung}; K={k}; REG={reg};;\n"
                    for i, (m, run, rung, k, reg, c) in enumerate(want))
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {POOL_ROOT}/${{MODEL}}/DONE ] && {{ echo "${{MODEL}} done"; exit 0; }}
{guard}[ -f {BAL}/pairs_bbcc_index.npz ] || {{ echo "FATAL: the bb/cc pair rows are not staged"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 90 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
T0=$(date +%s)
extract () {{
  OUT={POOL_ROOT}/${{MODEL}}/$1/$2; FILES=$3
  [ -f ${{OUT}}/best70/manifest.json ] && {{ echo "${{OUT}} done"; return 0; }}
  python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} --num-classes ${{K}} \\
    --num-reg ${{REG}} --checkpoints best70 --data-config {CFG} --max-jets 0 \\
    --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows \\
    --diag-stride 0 --data-test ${{FILES}} --out ${{OUT}} || exit 1
  [ -f ${{OUT}}/best70/pooled.npy ] || {{ echo "FATAL: ${{OUT}} has no pooled.npy"; exit 42; }}
  echo "SET $1/$2 DONE $(( $(date +%s) - T0 )) s"
}}
extract jc2bal train_N1000000 {BAL}/train_N1000000_s1.parquet
extract jc2bal val {BAL}/val.parquet
extract jc2bal test {BAL}/test.parquet
extract jc2bal_bbcc train {BAL}/pairs_bbcc_train.parquet
extract jc2bal_bbcc test {BAL}/pairs_bbcc_test.parquet
touch {POOL_ROOT}/${{MODEL}}/DONE
echo "POOLED X ${{MODEL}} COMPLETE $(( $(date +%s) - T0 )) s"
"""
    return _one_retry(_indexed(name, script, len(want), parallelism, True, mem, "2",
                               "ledger 38 E8: pooled particle tokens on the class-balanced and bb/cc sets"))


def pooledfit_spec(tag: str, parallelism: int, mem: str) -> tuple:
    """jc2bal-pooled-fit-raunav: pooled_probe.py for the 17 models, once each has its DONE. CPU."""
    name = "jc2bal-pooled-fit-raunav"
    return name, _pooledfit_text(tag, parallelism, mem, POOL_MODELS, name)


def pooledfit_ssl_spec(tag: str, parallelism: int, mem: str, names=()) -> tuple:
    """pooledfit_spec's job for the self-supervised runs (ssl_models), each once pooled-ssl has written its DONE."""
    name = _ssl_job("jc2bal-pooled-fit", names)
    return name, _pooledfit_text(tag, parallelism, mem, [m for m, *_ in ssl_models(names)], name, f" --check-labels {ATTN_LABELS}")


def _pooledfit_text(tag: str, parallelism: int, mem: str, models_: list, name: str, check: str = "") -> str:
    cases = "".join(f"  {i}) MODEL={m};;\n" for i, m in enumerate(models_))
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {POOL_ROOT}/${{MODEL}}/DONE ] || {{ echo "FATAL: ${{MODEL}} is not extracted"; exit 42; }}
python3 -c 'import resource, subprocess, sys, time; t = time.time(); r = subprocess.call(sys.argv[1:]); print("PEAK_RSS_MIB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, "SECONDS", round(time.time() - t)); sys.exit(r)' python3 experiments/EVAL/pooled_probe.py --model ${{MODEL}} --root {POOL_ROOT} --out {POOL_ROOT}/fits --probs-out {POOL_ROOT}/fits_probs{check}
"""
    return _one_retry(_indexed(name, script, len(models_), parallelism, False, mem, "8",
                               "ledger 38 E8: linear probes on the pooled tokens"))


# ------------------------------------------------------------------ attentive probe (ledger 2026-12-18 ~22:0x item 3)
ATTN_ROOT = "/data/results/eval/v2_attn"
# the self-supervised runs of configs/arms/v2_ssl_runs.txt (decision 2; the flow-matching runs since 19 Dec), K = 0
ATTN_SSL = SSL_RUNS
ATTN_LABELS = f"{LP_BAL}/mtx-l188-s1/jc2bal/test/best70/label188.npy"   # the linear probes' test rows
ATTN_SMOKE_TRAIN, ATTN_SMOKE_EPOCHS = "train_N100000_s1", 2


def attn_models(names=()) -> list:
    """(model, run directory, classes, regression outputs, checkpoint) of the attentive probe. Default: the 27 paper
    runs at best70, the untrained network as the paper's row reads it (initbn-s<k>: run mtx-l188-s<k>'s init at
    init_bn), the SSL runs at best70. A name may carry its checkpoint, e.g. init-s1 (init) or mtx-l188-s1:bestval."""
    known = {}
    for m, run, _rung, k, reg, ckpts, _v in models():
        known[m] = (run, k, reg, ckpts[0])
        if m.startswith("init-"):
            known["initbn-" + m[len("init-"):]] = (run, 0, 0, "init_bn")
    known.update({m: (m, 0, 0, "best70") for m in ATTN_SSL})
    if not names:
        names = [m for m in known if m.startswith("mtx-") and m not in ATTN_SSL] + \
                [m for m in known if m.startswith("initbn-")] + list(ATTN_SSL)
    # the flavor-boundary third runs (FLAV_RUNS) by name only, never in the default list
    known.update({m: (run, k, reg, ckpts[0]) for m, run, _rung, k, reg, ckpts, _v in flav_models()})
    out = []
    for n in names:
        model, _, ck = n.partition(":")
        if model not in known:
            raise SystemExit(f"FATAL: {model} is not a paper run, a flavor-boundary third run, init-s<k>, initbn-s<k> "
                             "or an SSL run")
        run, k, reg, default = known[model]
        out.append((model, run, k, reg, ck or default))
    return out


def attn_spec(tag: str, parallelism: int, mem: str, names=(), smoke: bool = False, name: str = "") -> tuple:
    """GPU (RTX 3090), one model per index: experiments/EVAL/attentive_probe.py on the class-balanced JetClass-II
    sets (train_N1000000 with a tenth held out, test) -> ATTN_ROOT/<model>/. --smoke: one model, train_N100000,
    two epochs, -> ATTN_ROOT/smoke/<model>/ (timing for the projection)."""
    launch = _launch()
    ms = attn_models(names)
    if smoke and len(ms) != 1:
        raise SystemExit(f"FATAL: the smoke takes one model, not {len(ms)}")
    root = f"{ATTN_ROOT}/smoke" if smoke else ATTN_ROOT
    train, epochs = (ATTN_SMOKE_TRAIN, ATTN_SMOKE_EPOCHS) if smoke else ("train_N1000000_s1", 10)
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={launch.V2_ROOT}/{run}; K={k}; REG={reg}; CKPT={c};;\n"
                    for i, (m, run, k, reg, c) in enumerate(ms))
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
OUT={root}/${{MODEL}}
[ -f ${{OUT}}/metrics.json ] && {{ echo "${{MODEL}} done"; exit 0; }}
[ -f {BAL}/DONE ] && [ -f {ATTN_LABELS} ] || {{ echo "FATAL: {BAL} or the probes' test labels missing"; exit 42; }}
[ -f ${{RUN_DIR}}/DONE ] || {{ echo "FATAL: ${{RUN_DIR}} has not finished"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 90 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
python3 experiments/EVAL/attentive_probe.py --model ${{MODEL}} --run-dir ${{RUN_DIR}} --num-classes ${{K}} \\
  --num-reg ${{REG}} --checkpoint ${{CKPT}} --data-config {CFG} --train {BAL}/{train}.parquet \\
  --test {BAL}/test.parquet --epochs {epochs} --check-labels {ATTN_LABELS} --out ${{OUT}} || exit 1
echo "ATTN ${{MODEL}} COMPLETE"
"""
    flav = [m for m, *_ in flav_models()]
    if not name and not smoke and ms and all(m in flav for m, *_ in ms):
        name = flav_job("jc2bal-attn", [m for m, *_ in ms])     # the third runs alone: a job of their own
    if not name and not smoke and ms and all(m in SSL_RUNS for m, *_ in ms):
        name = _ssl_job("jc2bal-attn", [m for m, *_ in ms])     # the self-supervised runs alone: likewise
    name = name or ("jc2bal-attn-smoke-raunav" if smoke else "jc2bal-attn-raunav")
    text = _one_retry(_indexed(name, script, len(ms), parallelism, True, mem, "4",
                               "attentive probe on the frozen particle tokens, every model (ledger 2026-12-18). GPU"))
    return name, text   # any us-west GPU outside the bad nodes, as the other GPU kinds (no RTX 3090 free, 18 Dec)


# the attentive probe on 1e3, 1e4 and 1e5 labeled jets (ledger 2026-12-22 ~08:44 UTC, A; experiments/EVAL/attentive_small.py)
ATTN_SMALL_ROOT = "/data/results/eval/v2_attn_small"
ATTN_SMALL_FIRST = ("mtx-r16q1-s1",)                                  # measured first; its result counts
ATTN_SMALL_MODELS = tuple(f"{m}{k}" for m in ("mtx-l188-s", "mtx-r16q1-s", "initbn-s") for k in (1, 2, 3))
ATTN_SMALL_43 = tuple(f"mtx-r42q1-s{k}" for k in (1, 2, 3))


def attn_small_spec(tag: str, parallelism: int, mem: str, names, name: str) -> tuple:
    """GPU (24 GB or more, build_mtx_launch.V2_FT_GPU), one model per index, its three sizes in one pod."""
    launch = _launch()
    ms = attn_models(names)
    cases = "".join(f"  {i}) MODEL={m}; RUN_DIR={launch.V2_ROOT}/{run}; K={k}; REG={reg}; CKPT={c};;\n"
                    for i, (m, run, k, reg, c) in enumerate(ms))
    script = f"""set -euo pipefail
{_start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
[ -f {BAL}/DONE ] && [ -f {ATTN_LABELS} ] || {{ echo "FATAL: {BAL} or the probes' test labels missing"; exit 42; }}
[ -f ${{RUN_DIR}}/DONE ] || {{ echo "FATAL: ${{RUN_DIR}} has not finished"; exit 42; }}
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 90 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
{GPU_CHECK}
python3 experiments/EVAL/attentive_small.py --model ${{MODEL}} --run-dir ${{RUN_DIR}} --num-classes ${{K}} \\
  --num-reg ${{REG}} --checkpoint ${{CKPT}} --data-config {CFG} --train {BAL}/train_N{{n}}_s1.parquet \\
  --test {BAL}/test.parquet --check-labels {ATTN_LABELS} --out-root {ATTN_SMALL_ROOT} || exit 1
echo "pod memory peak: $(cat /sys/fs/cgroup/memory.peak 2>/dev/null) bytes"
echo "ATTN SMALL ${{MODEL}} COMPLETE"
"""
    return name, _one_retry(_indexed(name, script, len(ms), parallelism, True, mem, "4",
                                     "attentive probe at 1e3, 1e4, 1e5 labeled jets (ledger 2026-12-22). GPU",
                                     products=launch.V2_FT_GPU))


def gpu_check_points_spec(tag: str, what: str) -> tuple:
    """CPU: experiments/EVAL/gpu_check_points.py, the numbers of the attn-small or the fresh-cls check."""
    # points.json of 23 Dec holds the first runs only (no 43 classes, one run each of the control) and stays
    out = {"attn-small": f"{ATTN_SMALL_ROOT}/points_all.json", "fresh-cls": "/data/results/ft_v2/fresh_cls/points_all.json",
           "fresh-cls-small": "/data/results/ft_v2/fresh_cls/points_small.json"}[what]
    script = f"""set -euo pipefail
{_start(tag)}
retry pip install --no-cache-dir -q scikit-learn || exit 1
python3 experiments/EVAL/gpu_check_points.py {what} --out {out}
"""
    name = f"gpu-check-points-{what}-raunav"
    return name, _one_retry(_indexed(name, script, 1, 1, False, "16Gi", "2", f"numbers of the {what} check. CPU"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parallelism", type=int, default=5)
    ap.add_argument("--only", default="", help="extract, fit: model indices, e.g. 1-13, for a job of that subset")
    ap.add_argument("--name", default="jc2bal-x-raunav", help="extract, fit: the job name (with --only)")
    ap.add_argument("kinds", nargs="+", choices=("stage", "ref", "ref2", "split", "extract", "fit", "mlp",
                                                 "masscurves", "kin", "xfill", "fitfill", "sib", "sibstage", "sibx",
                                                 "coarse", "qcdhf", "ckptid", "sophon", "val200k", "valfixed",
                                                 "bbccstage", "pooled", "pooledfit", "attn", "pooled-ssl",
                                                 "pooledfit-ssl", "attn-small-first", "attn-small", "attn-small-43",
                                                 "points-attn-small", "points-fresh-cls", "points-fresh-cls-small"))
    ap.add_argument("--mem", default=None, help="pooled, pooledfit, pooled-ssl, pooledfit-ssl (default 48Gi), attn (default 64Gi): the pods' memory")
    ap.add_argument("--models", nargs="*", default=[],
                    help="attn: model ids (paper runs, init-s<k>, initbn-s<k>, mtx-mpmcfm-s<k>, the flavor-boundary "
                         "third runs of configs/arms/v2_flav_runs.txt), optionally <id>:<checkpoint>; default the 27 "
                         "paper runs, initbn-s1..3 and mtx-mpmcfm-s1..3 (put the kind before --models: attn --models a b). "
                         "extract: flavor-boundary third runs only, a job of their own (jc2bal-x-<runs>-raunav). "
                         "pooled-ssl, pooledfit-ssl: self-supervised runs of configs/arms/v2_ssl_runs.txt, default all")
    ap.add_argument("--smoke", action="store_true", help="attn: one model, train_N100000, two epochs")
    a = ap.parse_args(argv)
    mem = a.mem or "48Gi"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kind in a.kinds:
        name, text = {"stage": lambda: stage_spec(a.tag), "ref": lambda: ref_spec(a.tag),
                      "ref2": lambda: ref_spec(a.tag, "impute_ref_v2.npz", "jc2bal-ref2-raunav"),
                      "xfill": lambda: xfill_spec(a.tag, a.parallelism),
                      "fitfill": lambda: fitfill_spec(a.tag, a.parallelism), "split": lambda: split_spec(a.tag),
                      "sib": lambda: sib_spec(a.tag, a.parallelism),
                      "sibstage": lambda: sibstage_spec(a.tag), "sibx": lambda: sibx_spec(a.tag, a.parallelism),
                      "extract": lambda: extract_spec(a.tag, a.parallelism, _indices(a.only), a.name, a.models),
                      "fit": lambda: fit_spec(a.tag, a.parallelism, False, _indices(a.only),
                                              a.name if a.only else ""),
                      "mlp": lambda: fit_spec(a.tag, a.parallelism, True),
                      "masscurves": lambda: masscurves_spec(a.tag), "kin": lambda: kin_spec(a.tag),
                      "coarse": lambda: coarse_spec(a.tag, a.parallelism), "qcdhf": lambda: qcdhf_spec(a.tag),
                      "ckptid": lambda: ckptid_spec(a.tag), "sophon": lambda: sophon_spec(a.tag),
                      "val200k": lambda: stage_val200k_spec(a.tag),
                      "valfixed": lambda: valfixed_spec(a.tag),
                      "bbccstage": lambda: bbccstage_spec(a.tag),
                      "pooled": lambda: pooled_spec(a.tag, a.parallelism, mem, _indices(a.only),
                                                    a.name if a.only else "jc2bal-pooled-x-raunav"),
                      "pooledfit": lambda: pooledfit_spec(a.tag, a.parallelism, mem),
                      "pooled-ssl": lambda: pooled_ssl_spec(a.tag, a.parallelism, mem, a.models),
                      "pooledfit-ssl": lambda: pooledfit_ssl_spec(a.tag, a.parallelism, mem, a.models),
                      "attn-small-first": lambda: attn_small_spec(a.tag, 1, mem, ATTN_SMALL_FIRST,
                                                                  "jc2bal-attnsmall-first-raunav"),
                      "attn-small": lambda: attn_small_spec(
                          a.tag, a.parallelism, mem, [m for m in ATTN_SMALL_MODELS if m not in ATTN_SMALL_FIRST],
                          "jc2bal-attnsmall-raunav"),
                      "attn-small-43": lambda: attn_small_spec(a.tag, a.parallelism, mem, ATTN_SMALL_43,
                                                               "jc2bal-attnsmall-43-raunav"),
                      "points-attn-small": lambda: gpu_check_points_spec(a.tag, "attn-small"),
                      "points-fresh-cls": lambda: gpu_check_points_spec(a.tag, "fresh-cls"),
                      "points-fresh-cls-small": lambda: gpu_check_points_spec(a.tag, "fresh-cls-small"),
                      "attn": lambda: attn_spec(a.tag, a.parallelism, a.mem or "64Gi", a.models, a.smoke,
                                                a.name if a.name != "jc2bal-x-raunav" else "")}[kind]()
        ssl_guards.check(a.tag, text)
        p = OUT_DIR / f"job-{name}.yaml"
        p.write_text(text)
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

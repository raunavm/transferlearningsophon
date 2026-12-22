"""Jobs for X->bb and X->bs (docs/PRESPEC_2026-09.md A5; docs/SOPHON_XBB_XBS_PROTOCOL.md;
experiments/XBS/).

  xbx-stage-jc2          CPU. JetClass-II QCD and the stand-in X->bb: the evaluation jets of the
                         test files and the matched pair drawn from the held-out files
                         (experiments/XBS/stage_xbx.py). Needs nothing from outside.
  xbx-x-<model>          GPU. experiments/XBS/extract_xbx.py (extract_v2.py, unchanged) over every
                         staged split of every signal; a split already extracted is skipped.
  xbx-fit-<model>        GPU. experiments/XBS/fit_xbx.py model.
These ran on the stand-in at PIN, window 150-230 GeV, fits in FITS; they stay as they ran.
Superseded, never launched, kept only because their files are on disk: xbx-stage-ihep and
xbx-scratch-xbs-s<k> (PIN; they stop when one sample is missing and score in 150-230 GeV).

The real samples (A5; PRESPEC A15), at PIN_IHEP, mass window xbx.window_for(--mx) passed
explicitly (Sophon's 150-230 GeV at mX = 200, scaled by mX/200; 93.75-143.75 GeV at 125):
  xbx-ihep-stage         CPU, once the samples are in SAMPLE_DIRS: stages whichever is there. Each
                         is inspected (trees, branches, types, entries) and checked (stage_xbx.py
                         check: branches after BRANCH_MAP, no zero-fill in any file, A5's floor of
                         10,000 evaluation jets in the window); one that passes is converted and its
                         pair drawn against the held-out QCD. A5's gate 1 then compares each staged
                         sample's inputs with JetClass-II X->bq in the same pT slice and mass window
                         (experiments/AOJ/closure.py): CLOSURE_ROOT/<sig>/PASS only without a hard
                         flag, and every extraction and from-scratch job of that sample needs it. A
                         sample that fails does not stop the other; the job exits 42 at the end if
                         any failed. (Gate 2, the producer's confirmation, is not a job.)
  xbx-ihep-<sig>-x-<model>
                         GPU, as xbx-x on one sample (the QCD evaluation jets, extracted for the
                         stand-in from the same staged files, are skipped). One job per sample, so
                         a sample that comes alone or late is extracted and fitted on its own.
  xbx-ihep-<sig>-fit-<model>
                         GPU, fit_xbx.py model into FITS_IHEP/<sig> (a fit never overwrites one).
  xbx-ihep-scratch-xbs-s<k>
                         GPU, any that fits (V2_FT_GPU, as every fine-tune since 2026-11-01). From
                         scratch as Sophon App. B.3
                         in epochs, batch, LR and weight decay, but the Sophon network (our ParT with
                         Sophon's (512, 0.1) head) on scaled inputs, where Sophon's reference is ParT
                         on unscaled inputs: 50 epochs of the whole pair (50 x 2.5 M examples at
                         1.25 M jets per class), ranger, weaver's flat+decay; resumable
                         (cell_resume.py); scored by fit_xbx.py scratch with the examples it saw.
                         A5: X->bs, three seeds; X->bb the same (PI 2026-11-12).
  xbx-report-dryrun, xbx-ihep-report
                         CPU, at PIN_REPORT: experiments/XBS/xbx_report.py, the section's figure, table
                         and macros, on the stand-in fits (as X->bb) and on the real ones.
  xbx-scratch-dryrun     the same chain for 2 epochs on the staged stand-in pair (xbb_jc2, window
                         150-230 GeV, 200,000 evaluation jets of each class), to prove it before the
                         samples arrive.

Models: the 27 paper runs (configs/arms/v2_paper_runs.txt) from their primary checkpoint best70,
and the untrained networks init-s1..3 (the linear probe only).
Order: stage -> x -> fit per model; the scratch jobs after their pair is staged.

The self-supervised runs (configs/arms/v2_ssl_runs.txt; -ca 2026-12-21, B1): their class token is never trained and
they have no output layer, so their read-out is the linear probe on the mean particle token (extract_v2's pooled.npy),
the linear probe alone as for the untrained networks, on linear_probe_v2's v5 grid (the refit the paper prints,
build_refit_v5_jobs xbx). Written only with --ssl-tag TAG, into experiments/XBS/k8s/ssl/ (the build above and its
files do not change), each refused (exit 42) until the run has its DONE:
  xbx-ihep-ssl-x-<run>   GPU, both samples and the QCD evaluation jets in one pod (so the QCD jets are extracted
                         once), at rung none, no output layer, best70, with the pooled token kept
  xbx-ihep-ssl-fit-<run> CPU, fit_xbx.py --linear-only --grid v5 --readout pooled into FITS_SSL/<signal> (its own
                         folder: no pull or build reads it)

    python3 scripts/build_xbx_jobs.py [--pin-not-yet-tagged] [--check-only]
    python3 scripts/build_xbx_jobs.py --ssl-tag TAG [--pin-not-yet-tagged]
(mX: change MX below once the samples' mass is confirmed; --mx writes specs that differ from
the default build, which tests/test_xbx_jobs.py holds equal to the files on disk.)
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ssl_guards  # noqa: E402
import storage_line  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "XBS" / "k8s"
PIN = "mtx-s2.17"     # the stand-in chain as it ran
PIN_REPORT = "mtx-s2.28"   # experiments/XBS/xbx_report.py (2026-10-31; s2.27 ran the first dry run)
# the real samples' report, never launched: after xbx_report.py's 20-background-jet cut (811ff6c) and the
# figure and table code it imports (cd2cf4d)
# mtx-s2.86 (2026-11-07): none ran at mtx-s2.71; xbx_report.py's imports changed after it
# mtx-s2.88 (2026-11-09): none ran at mtx-s2.86; make_tables, mlst_results and the gallery code changed after it
PIN_IHEP_REPORT = "mtx-s2.93"
PIN_IHEP = "mtx-s2.93"   # A5 gate 1 (input closure against JetClass-II X->bq) and any GPU for the scratch runs
# mtx-s2.41: the first pin with gate 1; no IHEP spec ran at it, and extract_v2.py changed after it (05d3238)
PIN_DRYRUN = "mtx-s2.20"   # the scratch dry run as it ran (complete 2026-10-31)
# mtx-s2.20: the first IHEP pin; no IHEP spec ran at it
# mtx-s2.20: linear_probe_v2.py and probe.py changed after mtx-s2.19 (da6e0be); no IHEP spec had run
# mtx-s2.16: the staged files carried the source's awkward description without xbx_class, which
# awkward (so weaver) refuses; both dry-run extractions failed on their first file
# mtx-s2.15: a commit that held the config move without the code that reads the new path; never cloned
# mtx-s2.14: the data config sat in configs/data, which tests/test_pretrain_v2.py holds byte-identical
# to the commits pretraining may resume from; moved to configs/xbx, its content unchanged
# mtx-s2.13: the first staging attempt halted on its own ROOT test fixture (uproot cannot write
# option types); the code it tested was unchanged
# what the tag must carry for what the jobs run
NEEDED = {"experiments/XBS/extract_xbx.py": "FLAGS = ",
          "experiments/XBS/stage_xbx.py": "def pair(",
          "experiments/XBS/fit_xbx.py": "def scratch(",
          "experiments/XBS/xbx.py": "def matched_draw(",
          "configs/xbx/JetClassII_xbx.yaml": "truth_label: xbx_class",
          "tests/test_xbx_stage.py": "_outside_sample"}
# mtx-s2.19: the real samples: whichever is present staged, zero-fill (per file) and A5 floor
# enforced, a branch map and inspect; the window and mX explicit and consistent; fits to fits_ihep,
# never overwritten; Eq. 4 only where X->bb is a class of its own; the scratch fit records the
# examples seen; xbx.json written once
NEEDED_REPORT = {"experiments/XBS/xbx_report.py": "def macros("}
NEEDED_IHEP = {**NEEDED,
               "experiments/XBS/extract_xbx.py": "records another vocabulary",
               "experiments/XBS/stage_xbx.py": "XBQ_LABEL",
               "experiments/AOJ/closure.py": "--msd-window",
               "experiments/XBS/fit_xbx.py": "X.window_for(a.mx)",
               "experiments/XBS/xbx.py": "def window_for(",
               "tests/test_xbx_stage.py": "test_a_partly_zero_filled_file_is_refused"}
CFG = "configs/xbx/JetClassII_xbx.yaml"
STAGE = "/data/xbx/v2"   # v1 (2026-10-28) holds files awkward cannot read; kept, not reused
EX_ROOT = "/data/results/eval/xbx"
FITS = f"{EX_ROOT}/fits"
FITS_IHEP = f"{EX_ROOT}/fits_ihep"
SCRATCH_ROOT = "/data/results/xbx/scratch"
SCRATCH_ROOT_IHEP = "/data/results/xbx/scratch_ihep"
DRYRUN_ROOT = "/data/results/xbx/scratch_dryrun"
# where the samples are, one folder per sample as at the source (UAF /ceph/cms/store/user/woodson/{Xbb,Xbs}_ntuple,
# 30 ROOT files each): copied by Jason Weitz on 2026-11-09, read in place, never moved or written
SAMPLE_DIRS = {"xbb": "/data/Xbb-Xbs-data/Xbb_ntuple", "xbs": "/data/Xbb-Xbs-data/Xbs_ntuple"}
CLOSURE_ROOT = f"{STAGE}/closure"   # A5 gate 1, one folder per sample
IHEP_SIGNALS = ("xbb", "xbs")
GUARD = "-lt 85 ]"          # every spec's one /data guard (refuses at 85% and above)
IHEP_LINE = storage_line.check(storage_line.FINISHING)   # PI 2026-11-09: the real-sample chain runs to the finishing line


# 2026-11-10: k8s-haosu-12's GPU device plugin refused six pods of the first real-sample fit in seven minutes
# (UnexpectedAdmissionError, GetPreferredAllocation failed), each a counted failure; k8s-haosu-09 lost a GPU the same
# day ("GPU is lost", a fit died there with a CUDA launch failure, then seven pods were refused); k8s-haosu-06 refused
# every pod of two X->bs extractions on 2026-11-11 (14 pods, the same GetPreferredAllocation error)
IHEP_BAD_NODES = ("k8s-haosu-12.sdsc.optiputer.net", "k8s-haosu-09.sdsc.optiputer.net", "k8s-haosu-06.sdsc.optiputer.net")
HOST_NOTIN = re.compile(r"(- key: kubernetes\.io/hostname\n\s+operator: NotIn\n\s+values: \[)([^\]]*)\]")


# measured 2026-11-10 on the first real-sample pair (X->bs, 188 classes run 1): extraction 3.0 GiB peak, about 1.2 CPUs,
# 8 min; fit 1.8 GiB, about 0.4 CPUs, 1.5 min. NRP refuses an account whose pods use too little of what they request
# 2026-11-10: three X->bb fits were OOM-killed at 8Gi (the kernel's recorded maximum 5.5-5.9 GiB misses the final
# spike), so the fits get 24Gi; they last about 2 min, extractions about 8 min at 3 GiB. The from-scratch X->bs runs
# (weaver on about 100k jets, then the same extraction and fit) get the fits' 24Gi, twice the 11-12 GiB peak of the
# small fine-tuning cells, in place of the 88Gi that kept seed 1 waiting 4 h for a node
IHEP_REQ = {"x": {"memory": "8Gi", "cpu": "2"}, "fit": {"memory": "24Gi", "cpu": "2"},
            "scratch": {"memory": "24Gi", "cpu": "4"}}


def _ihep_size(name: str, text: str, req: dict | None = None) -> str:
    """One real-sample extraction, fit or from-scratch spec at IHEP_REQ (requests and limits), its GPU request kept;
    req: these requests in place of the name's."""
    pat = re.compile(r'((?:requests|limits):\s+\{ )memory: "\d+Gi", cpu: "\d+"')
    if req is None:
        kind = re.match(r"job-xbx-ihep-(?:(?:xbb|xbs)-(x|fit)|(scratch))-", name)
        req = IHEP_REQ[kind[1] or kind[2]]
    text, n = pat.subn(lambda m: m[1] + f'memory: "{req["memory"]}", cpu: "{req["cpu"]}"', text)
    if n != 2:
        raise SystemExit(f"FATAL: {name}: {n} requests/limits lines, expected 2")
    return text


def _ihep_line(specs: dict) -> dict:
    """The job-xbx-ihep-* specs with their one guard at IHEP_LINE and IHEP_BAD_NODES added to their one hostname
    exclusion; the stand-in specs keep 85% and their exclusion."""
    for name in [n for n in specs if n.startswith("job-xbx-ihep-")]:
        if specs[name].count(GUARD) != 1 or len(HOST_NOTIN.findall(specs[name])) != 1:
            raise SystemExit(f"FATAL: {name}: expected one storage guard and one hostname exclusion")
        specs[name] = specs[name].replace(GUARD, f"-le {IHEP_LINE} ]")
        if re.match(r"job-xbx-ihep-((xbb|xbs)-(x|fit)|scratch)-", name):
            specs[name] = _ihep_size(name, specs[name])
        specs[name] = HOST_NOTIN.sub(lambda m: m[1] + m[2] + "".join(f', "{n}"' for n in IHEP_BAD_NODES) + "]",
                                     specs[name])
    return specs
MX = 200.0     # the samples of 2026-11-09: m_SD peaks at 175-200 GeV and falls off above 225 (Sophon's Fig. 2 mass); window 150-230 GeV
# the stand-in until the samples come; then xbb and xbs (xbb_jc2 in xbb's place if the
# IHEP folder holds no X->bb sample)
SIGNALS = ("xbb_jc2",)
# off the grid's RTX 3090s and, while the last fine-tunes queue for them, the V100s (2026-10-28)
NOT_ON = ("NVIDIA-GeForce-RTX-3090", "Tesla-V100-SXM2-32GB")
SCRATCH_GPU = "Tesla-V100-SXM2-32GB"
# the dry run proves the plumbing only, so it does not wait for a V100 behind the fine-tuning
# (2026-10-30: every V100 in use): any of these, which the fine-tunes do not use
DRYRUN_GPUS = ("NVIDIA-A10", "NVIDIA-L40", "NVIDIA-RTX-A6000", "NVIDIA-A100-SXM4-80GB", "NVIDIA-L40S")
SCRATCH_SIGNALS = ("xbs",)
# PI 2026-11-12: X->bb from scratch with the X->bs recipe too (three seeds), for Fig. 9 (a) and the X->bb tables
IHEP_SCRATCH_SIGNALS = ("xbs", "xbb")
SCRATCH_SEEDS = (1, 2, 3)
B3 = {"lr": "5e-4", "epochs": 50, "weight_decay": "0.01"}     # Sophon App. B.3
SELF_TESTS = ("tests/test_xbx.py", "tests/test_xbx_stage.py", "tests/test_xbx_fit.py")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BX = _load("build_extract_jobs", "scripts/build_extract_jobs.py")
LPJ = _load("build_linprobe_jobs", "scripts/build_linprobe_jobs.py")
X = _load("xbx", "experiments/XBS/xbx.py")
LAUNCH = _load("build_mtx_launch", "scripts/build_mtx_launch.py")


def models() -> list[tuple[str, str, str, int, int, str]]:
    """(model, run directory, arm, classes, regression outputs, checkpoint)."""
    paper = [ln.strip() for ln in (ROOT / "configs/arms/v2_paper_runs.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    grid = {run: (arm, k, reg) for run, arm, k, reg, _s in BX.v2_runs()}
    out = [(run, run, *grid[run], "best70") for run in paper]
    out += [(ref, run, "L188", 0, 0, "init") for ref, run in BX.v2_init_refs()]
    return out


def gpu_off(text: str) -> str:
    """linprobe's GPU rules (off the grid's product, its fault handling) and off NOT_ON."""
    text = LPJ.off_grid_gpu(text, extract=False)
    old = "values: [" + ", ".join(f'"{p}"' for p in LPJ.NOT_ON) + "]"
    assert text.count(old) == 1
    return text.replace(old, "values: [" + ", ".join(f'"{p}"' for p in NOT_ON) + "]")


def _need(*paths: str) -> str:
    return "".join(f'          [ -f {p} ] || {{ echo "FATAL: {p} absent: stage first"; exit 42; }}\n' for p in paths)


def x_spec(model, run, arm, k, reg, ckpt, signals, prefix="xbx", pin=PIN, gates=(), pooled=False, guard="") -> str:
    """pooled: the pooled embedding kept beside the class token (extract_v2 without --no-pooled); guard: lines run
    after the staged inputs are checked, before any extraction."""
    rung = BX.v2_rung(arm) if k else "none"
    body = (_need(*[f"{STAGE}/pairs/{s}/DONE" for s in signals], *[f"{STAGE}/{s}/eval/DONE" for s in signals],
                  f"{STAGE}/qcd/eval/DONE", *gates) + guard
            + "          extract () {\n"
            f"            OUT={EX_ROOT}/{model}/$1; shift\n"
            f"            python3 experiments/XBS/extract_xbx.py --arm {arm} --run-dir {BX.V2_ROOT}/{run} --rung {rung} \\\n"
            f"              --num-classes {k} --num-reg {reg} --checkpoints {ckpt} --data-config {CFG} \\\n"
            f"              --observers jet_pt jet_eta jet_sdmass{'' if pooled else ' --no-pooled'} \\\n"
            "              --data-test \"$@\" --out ${OUT} || halt\n"
            "          }\n")
    for s in signals:
        body += (f"          extract {s}/train $(ls {STAGE}/pairs/{s}/train_*.parquet | sort)\n"
                 f"          extract {s}/val {STAGE}/pairs/{s}/val.parquet\n"
                 f"          extract {s}/eval $(ls {STAGE}/{s}/eval/*.parquet | sort)\n")
    body += (f"          extract qcd/eval $(ls {STAGE}/qcd/eval/*.parquet | sort)\n"
             f'          echo "every X->bx split of {model} extracted"\n')
    return gpu_off(BX.V1ERR_TEMPLATE.format(
        name=f"{prefix}-x-{model.removeprefix('mtx-')}-raunav", image=BX.IMAGE, pin=pin, body=body,
        mem="48Gi", cpu="4", gpu_req=', nvidia.com/gpu: "1"', gpu_check=BX.GPU_CHECK.format(),
        node_exclude=BX.NODE_EXCLUDE))


def fit_spec(model, ckpt, signals, prefix="xbx", pin=PIN, out=FITS, window="") -> str:
    body = (f"          python3 experiments/XBS/fit_xbx.py model --root {EX_ROOT} --model {model} \\\n"
            f"            --signals {' '.join(signals)} --checkpoint {ckpt}{window} --out {out} || halt\n")
    return gpu_off(BX.V1ERR_TEMPLATE.format(
        name=f"{prefix}-fit-{model.removeprefix('mtx-')}-raunav", image=BX.IMAGE, pin=pin, body=body,
        mem="48Gi", cpu="8", gpu_req=', nvidia.com/gpu: "1"', gpu_check=BX.GPU_CHECK.format(),
        node_exclude=BX.NODE_EXCLUDE))


def _cpu(name: str, body: str, pin=PIN) -> str:
    return BX.V1ERR_TEMPLATE.format(name=name, image=BX.IMAGE, pin=pin, body=body, mem="32Gi", cpu="4",
                                    gpu_req="", gpu_check="", node_exclude=BX.NODE_EXCLUDE)


def _unless_done(done: str, cmd: str) -> str:
    """A step whose output is complete is skipped: stage_xbx.py refuses to rebuild one."""
    return f"          [ -f {done} ] || python3 experiments/XBS/stage_xbx.py --root {STAGE} {cmd} || halt\n"


def stage_jc2_spec() -> str:
    # the X->bx tests in the image itself first: the laptop's uproot cannot write ROOT under
    # numpy 2, so the outside-sample test runs only here, and none may be skipped
    body = ("          pip install --no-cache-dir -q pytest || exit 1\n"
            f"          python3 -m pytest -q -p no:cacheprovider -rs {' '.join(SELF_TESTS)} 2>&1 | tee /tmp/xbx_tests.log || halt\n"
            '          if grep -q "skipped" /tmp/xbx_tests.log; then echo "FATAL: an X->bx test was skipped in the image"; exit 42; fi\n'
            + _unless_done(f"{STAGE}/qcd/eval/DONE", "jc2-eval --name qcd")
            + _unless_done(f"{STAGE}/xbb_jc2/eval/DONE", "jc2-eval --name xbb_jc2")
            + _unless_done(f"{STAGE}/pairs/xbb_jc2/DONE", "pair --signal xbb_jc2")
            + f"          du -sh {STAGE}/*\n")
    return _cpu("xbx-stage-jc2-raunav", body)


def stage_ihep_spec() -> str:
    """Superseded by ihep_stage_spec (kept: its file is on disk; never launched)."""
    body = f"          mkdir -p {STAGE}\n"
    for s, d in SAMPLE_DIRS.items():
        body += (f"          F_{s}=$(ls {d}/*.root 2>/dev/null | sort || true)\n"
                 f'          [ -n "${{F_{s}}}" ] || {{ echo "FATAL: no files in {d}"; exit 42; }}\n'
                 f"          python3 experiments/XBS/stage_xbx.py check --files ${{F_{s}}} --out {STAGE}/check_{s}.json || halt\n"
                 + _unless_done(f"{STAGE}/{s}/eval/DONE", f"convert --name {s} --files ${{F_{s}}}")
                 + _unless_done(f"{STAGE}/pairs/{s}/DONE", f"pair --signal {s}"))
    return _cpu("xbx-stage-ihep-raunav", body + f"          du -sh {STAGE}/*\n")


def ihep_stage_spec(window: str) -> str:
    """Whichever sample is present is inspected and checked; one that passes is converted and
    paired, then compared with JetClass-II X->bq (A5 gate 1). A failed check or a hard closure
    flag does not stop the other sample; the job exits 42 at the end if any sample failed, or if
    none is present."""
    stage = lambda cmd: f"python3 experiments/XBS/stage_xbx.py --root {STAGE} {cmd} || halt"
    body = f"          mkdir -p {STAGE}\n          STAGED=\"\"; FAILED=\"\"\n"
    for s, d in SAMPLE_DIRS.items():
        body += (f"          F_{s}=$(ls {d}/*.root 2>/dev/null | sort || true)\n"
                 f"          if [ -z \"${{F_{s}}}\" ]; then\n"
                 f"            echo \"no files in {d}: {s} not staged\"\n"
                 f"          elif python3 experiments/XBS/stage_xbx.py inspect --file \"${{F_{s}%%[[:space:]]*}}\" && \\\n"
                 f"               python3 experiments/XBS/stage_xbx.py check {window} --files ${{F_{s}}} --out {STAGE}/check_{s}.json; then\n"
                 f"            [ -f {STAGE}/{s}/eval/DONE ] || {stage(f'convert --name {s} {window} --files ${{F_{s}}}')}\n"
                 f"            [ -f {STAGE}/pairs/{s}/DONE ] || {stage(f'pair --signal {s}')}\n"
                 f"            STAGED=\"${{STAGED}} {s}\"\n"
                 f"          else\n"
                 f"            echo \"{s} failed its inspection or check ({STAGE}/check_{s}.json): not staged\"; FAILED=\"${{FAILED}} {s}\"\n"
                 f"          fi\n")
    msd = window.removeprefix("--window ")
    body += (f'          if [ -n "${{STAGED}}" ]; then [ -f {STAGE}/xbq_jc2/eval/DONE ] || {stage("jc2-eval --name xbq_jc2")}; fi\n'
             f"          PASSED=\"\"\n"
             f"          for s in ${{STAGED}}; do\n"
             f"            C={CLOSURE_ROOT}/${{s}}; mkdir -p ${{C}}\n"
             f"            [ -f ${{C}}/closure.json ] || python3 experiments/AOJ/closure.py --config {CFG} --ref-config {CFG} \\\n"
             f"              --aoj $(ls {STAGE}/${{s}}/eval/*.parquet | sort) --reference $(ls {STAGE}/xbq_jc2/eval/*.parquet | sort) \\\n"
             f"              --msd-window {msd} --out ${{C}} || halt\n"
             f"            if python3 -c \"import json, sys; sys.exit(1 if json.load(open('${{C}}/closure.json'))['hard_flags'] else 0)\"; then\n"
             f"              touch ${{C}}/PASS; PASSED=\"${{PASSED}} ${{s}}\"\n"
             f"            else\n"
             f"              echo \"${{s}}: a hard flag in its input closure against JetClass-II X->bq (${{C}}/closure.json): no score runs\"; FAILED=\"${{FAILED}} ${{s}}\"\n"
             f"            fi\n"
             f"          done\n"
             f'          echo "closure passed:${{PASSED}}"\n')
    body += (f'          [ -n "${{STAGED}}${{FAILED}}" ] || {{ echo "FATAL: no sample in {" or ".join(SAMPLE_DIRS.values())}"; exit 42; }}\n'
             f'          echo "staged:${{STAGED}}"\n'
             f"          du -sh {STAGE}/* || true\n"
             f'          [ -z "${{FAILED}}" ] || {{ echo "FATAL: failed its check:${{FAILED}}"; exit 42; }}\n')
    return _cpu("xbx-ihep-stage-raunav", body, pin=PIN_IHEP)


SCRATCH_TEMPLATE = """apiVersion: batch/v1
kind: Job
metadata:
  # GENERATED by scripts/build_xbx_jobs.py -- do not hand-edit. Regenerate.
  # X->{sig} FROM SCRATCH, seed {seed} (Sophon App. B.3; docs/PRESPEC_2026-09.md A5): {what} on the
  # matched pair {stage}/pairs/{sig}, scored on the evaluation jets by fit_xbx.py scratch.
  # RETRIES as the v2 fine-tunes: evictions are not counted, exit 42 fails the Job at once, an
  # interrupted cell resumes from its last completed epoch (experiments/FT/cell_resume.py).
  name: {name}
  namespace: cms-ml
spec:
  backoffLimit: 20
  podFailurePolicy:
    rules:
    - action: FailJob
      onExitCodes: {{ containerName: main, operator: In, values: [42] }}
    - action: Count
      onExitCodes: {{ containerName: main, operator: In, values: [43] }}
    - action: Ignore
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: main
        image: {image}
        command: ["/bin/bash", "-c"]
        env:
        - name: NODE_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: spec.nodeName }} }}
        - name: POD_NAME
          valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }}
        args:
        - |
          set -euo pipefail
          git clone --depth 1 --branch "{pin}" \\
            https://github.com/raunavm/transferlearningsophon.git \\
            /workspace/transferlearningsophon
          cd /workspace/transferlearningsophon
          git rev-parse HEAD
          pip install --no-cache-dir -q pyarrow || exit 1
          export PYTHONUNBUFFERED=1
          HALT=42   # the pod failure policy fails the Job at once on this code
          NODE_FAULT=43   # ...and counts this one against the retries
          PAIR={stage}/pairs/{sig}
          OUT={out}
{need}          [ -f ${{OUT}}/DONE ] && {{ echo "${{OUT}} is DONE"; exit 0; }}
          space_ok () {{ local p=$(df --output=pcent /data | tail -1 | tr -dc 0-9); echo "/data ${{p}}% used"; [ "$p" -lt 85 ] || {{ echo "FATAL: /data at ${{p}}%: stop and ask the PI"; exit ${{HALT}}; }}; }}
          FAIL_MARK=${{OUT}}.FAILED
          [ -f ${{FAIL_MARK}} ] && {{ echo "FATAL: an earlier attempt halted the job: $(cat ${{FAIL_MARK}})"; exit ${{HALT}}; }}
          CELL=""
          on_exit () {{
            local rc=$?
            [ ${{rc}} -ne 0 ] && [ ${{rc}} -ne ${{HALT}} ] && [ ${{rc}} -ne ${{NODE_FAULT}} ] && [ -n "${{CELL}}" ] && [ -d "${{CELL}}" ] && [ ! -f "${{CELL}}/DONE" ] || return 0
            local why="rc=${{rc}} pod=${{POD_NAME}} node=${{NODE_NAME}} $(date -u +%FT%TZ)"
            if ! python3 experiments/FT/gpu_probe.py || grep -qsE "CUDA error: unknown error|Cannot access accelerator device|GPU is lost|CUDA-capable device\\(s\\) is/are busy or unavailable|uncorrectable ECC error" "${{CELL}}/stdout.log"; then
              echo "${{why}}" > "$(mktemp "${{CELL}}/NODE_FAULT.XXXXXX")"
              exit ${{NODE_FAULT}}
            fi
            echo "${{why}}" > "${{CELL}}/ATTEMPT_FAILED"
          }}
          trap on_exit EXIT
          python3 experiments/FT/gpu_probe.py || {{ echo "preflight: no working GPU on ${{NODE_NAME}}"; exit ${{NODE_FAULT}}; }}
          mkdir -p ${{OUT%/*}}
          HELD=$(python3 experiments/FT/cell_resume.py lock --path ${{OUT}}.lock --owner {name})
          case "${{HELD}}" in
            acquired|reentered) ;;
            *) echo "FATAL: ${{OUT}} is held by ${{HELD}}"; exit ${{HALT}};;
          esac
          space_ok
          E=$(python3 experiments/FT/cell_resume.py prepare --dir ${{OUT}} --max-failed 2 --max-node-faults 4 --max-stalled 3) || {{
            echo "${{OUT}}: ${{E}}" | tee ${{FAIL_MARK}}; exit ${{HALT}}; }}
          mkdir -p ${{OUT}}
          CELL=${{OUT}}
          RESUME=(); [ "${{E}}" -lt 0 ] || RESUME=(--load-epoch ${{E}})
          echo "$(date -u +%FT%TZ) pod=${{POD_NAME}} node=${{NODE_NAME}} from_epoch=${{E}}" >> ${{OUT}}/ATTEMPTS
          TRAIN=$(ls ${{PAIR}}/train_*.parquet | sort | tr '\\n' ' ')
          N=$(python3 -c "import json; print(json.load(open('${{PAIR}}/manifest.json'))['train_draw']['n_per_class'])")
          SPE=$((2 * N))
          [ "${{E}}" -ge 0 ] || python3 experiments/FT/smoke_checks.py manifest --out ${{OUT}}/ft_manifest.json leg=xbx_{sig} init=scratch checkpoint= n_train=${{SPE}} ft_seed={seed} lr={lr} head_lr_mult=1 weight_decay={wd} epochs={epochs} lr_schedule=flat+decay recipe=sophon-b3 data_config={cfg} num_classes=2 batch_size=512 samples_per_epoch=${{SPE}} steps_per_epoch=$((SPE/512)) val_rule=fixed-sample-whole-pass
          python3 experiments/FT/ft_weaver.py --seed {seed} ${{RESUME[@]+"${{RESUME[@]}}"}} --lean-val-metrics \\
            --data-train ${{TRAIN}} --data-val ${{PAIR}}/val.parquet --data-config {cfg} \\
            --network-config experiments/MTX/ParT_sophon_arch_mtx.py -o num_classes 2 -o fc_params '[(512,0.1)]' \\
            --use-amp --batch-size 512 --num-workers 2 --fetch-by-files --fetch-step 1 --optimizer ranger \\
            --optimizer-option weight_decay {wd} --start-lr {lr} --num-epochs {epochs} \\
            --samples-per-epoch ${{SPE}} --steps-per-epoch-val -1 \\
            --model-prefix ${{OUT}}/net --log ${{OUT}}/train.log 2>&1 | tee ${{OUT}}/stdout.log
          grep -q "('steps_per_epoch', $((SPE/512)))" ${{OUT}}/train.log || {{
            echo "FATAL: ${{OUT}}: weaver did not run $((SPE/512)) steps per epoch"; exit 1; }}
          if grep -q "AvgLoss: nan" ${{OUT}}/train.log 2>/dev/null; then
            echo "FATAL: ${{OUT}} diverged (NaN training loss)"; exit 1; fi
          python3 experiments/FT/cell_resume.py best --dir ${{OUT}} --epochs {epochs}
          touch ${{OUT}}/TRAINED
          for P in sig qcd; do
            case ${{P}} in sig) D={stage}/{sig}/eval;; qcd) D={stage}/qcd/eval;; esac
            python3 experiments/EVAL/extract_features.py --checkpoint ${{OUT}}/net_best_epoch_state.pt \\
              --num-classes 2 --arm XBX_{sig}_scratch_s{seed}_${{P}} --data-config {cfg} \\
              --data-test $(ls ${{D}}/*.parquet | sort) --observers jet_sdmass --out ${{OUT}}/features_${{P}} \\
              --batch-size 512 --num-workers 1 --fetch-step 1 --save-logits{extract_args}
            rm -f ${{OUT}}/features_${{P}}/features.npy
          done
          {fit_guard}python3 experiments/XBS/fit_xbx.py scratch --sig ${{OUT}}/features_sig --qcd ${{OUT}}/features_qcd \\
            --out ${{OUT}}/endpoints.json{fit_args}
          [ -f ${{OUT}}/net_best_epoch_state.pt ] || {{
            echo "FATAL: no net_best_epoch_state.pt in ${{OUT}}; refusing to prune"; exit 1; }}
          rm -f ${{OUT}}/net_epoch-*_state.pt ${{OUT}}/net_epoch-*_optimizer.pt
          touch ${{OUT}}/DONE
          rm -rf ${{OUT}}.lock
          CELL=""
          echo "XBX SCRATCH {sig} s{seed} COMPLETE"
        resources:
          requests: {{ memory: "88Gi", cpu: "4", nvidia.com/gpu: "1", ephemeral-storage: "20Gi" }}
          limits:   {{ memory: "88Gi", cpu: "4", nvidia.com/gpu: "1", ephemeral-storage: "20Gi" }}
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
              - key: nvidia.com/gpu.product
                operator: In
                values: [{gpu}]
              - key: kubernetes.io/hostname
                operator: NotIn
                values: [{bad_nodes}]
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: transfer-learning-vol
      - name: dshm
        emptyDir: {{ medium: Memory, sizeLimit: "8Gi" }}
"""


def scratch_spec(sig: str, seed: int, name=None, pin=PIN, out_root=SCRATCH_ROOT, epochs=B3["epochs"],
                 mx=None, extract_args="", gpus=(SCRATCH_GPU,), gates=()) -> str:
    """mx None: the superseded spec as it was written; else the window and mX are passed, the
    examples seen recorded, and an endpoints.json already written is not redone."""
    name = name or f"xbx-scratch-{sig.replace('_', '')}-s{seed}-raunav"
    new = mx is not None
    return SCRATCH_TEMPLATE.format(
        sig=sig, seed=seed, name=name, image=BX.IMAGE, pin=pin, stage=STAGE, cfg=CFG, gpu=", ".join(f'"{g}"' for g in gpus),
        out=f"{out_root}/{sig}/s{seed}", lr=B3["lr"], wd=B3["weight_decay"], epochs=epochs,
        need=_need(f"{STAGE}/pairs/{sig}/DONE", f"{STAGE}/{sig}/eval/DONE", f"{STAGE}/qcd/eval/DONE", *gates),
        bad_nodes=", ".join(f'"{n}"' for n in BX.V2_GPU_FAULT_NODES),
        what="the Sophon network (scaled inputs)" if new else "ParT", extract_args=extract_args,
        fit_guard="[ -f ${OUT}/endpoints.json ] || " if new else "",
        fit_args=f" {window_arg(mx)} --mx {mx:g} --ft-manifest ${{OUT}}/ft_manifest.json" if new else "")


def report_spec(name: str, fits: str, out: str, alias: str = "", pin: str = PIN_REPORT) -> str:
    """experiments/XBS/xbx_report.py: the section's figure, table and macros from the fit files;
    an existing output is never overwritten."""
    body = (f"          [ ! -e {out} ] || {{ echo \"FATAL: {out} exists\"; exit 42; }}\n"
            "          pip install --no-cache-dir -q matplotlib==3.10.7 mplhep==0.4.1 || exit 1\n"
            f"          python3 experiments/XBS/xbx_report.py --fits {fits}{alias} --out {out} || halt\n")
    return _cpu(name, body, pin=pin)


def window_arg(mx: float) -> str:
    """xbx.window_for(mx) as stage_xbx.py and fit_xbx.py take it."""
    lo, hi = X.window_for(mx)
    return f"--window {lo:g} {hi:g}"


def build(signals=SIGNALS, mx=MX) -> dict[str, str]:
    specs = {"job-xbx-stage-jc2-raunav.yaml": stage_jc2_spec(),
             "job-xbx-stage-ihep-raunav.yaml": stage_ihep_spec()}
    for model, run, arm, k, reg, ckpt in models():
        stem = model.removeprefix("mtx-")
        specs[f"job-xbx-x-{stem}-raunav.yaml"] = x_spec(model, run, arm, k, reg, ckpt, signals)
        specs[f"job-xbx-fit-{stem}-raunav.yaml"] = fit_spec(model, ckpt, signals)
    for s in SCRATCH_SIGNALS:
        for seed in SCRATCH_SEEDS:
            specs[f"job-xbx-scratch-{s.replace('_', '')}-s{seed}-raunav.yaml"] = scratch_spec(s, seed)
    # the real samples
    specs["job-xbx-ihep-stage-raunav.yaml"] = ihep_stage_spec(window_arg(mx))
    for sig in IHEP_SIGNALS:
        for model, run, arm, k, reg, ckpt in models():
            stem, pre = model.removeprefix("mtx-"), f"xbx-ihep-{sig}"
            specs[f"job-{pre}-x-{stem}-raunav.yaml"] = x_spec(model, run, arm, k, reg, ckpt, (sig,),
                                                              prefix=pre, pin=PIN_IHEP,
                                                              gates=(f"{CLOSURE_ROOT}/{sig}/PASS",))
            specs[f"job-{pre}-fit-{stem}-raunav.yaml"] = fit_spec(model, ckpt, (sig,), prefix=pre, pin=PIN_IHEP,
                                                                  out=f"{FITS_IHEP}/{sig}",
                                                                  window=f" {window_arg(mx)} --mx {mx:g}")
    for s in IHEP_SCRATCH_SIGNALS:
        for seed in SCRATCH_SEEDS:
            specs[f"job-xbx-ihep-scratch-{s}-s{seed}-raunav.yaml"] = scratch_spec(
                s, seed, name=f"xbx-ihep-scratch-{s}-s{seed}-raunav", pin=PIN_IHEP, out_root=SCRATCH_ROOT_IHEP, mx=mx,
                gpus=LAUNCH.V2_FT_GPU, gates=(f"{CLOSURE_ROOT}/{s}/PASS",))
    # 2026-11-12: the X->bb runs waited an hour for nvidia.com/gpu on a full cluster; the same runs on NRP's separate A100
    # pool (nvidia.com/a100, which picks the product itself), the same output folders, launched instead of the waiting ones
    for seed in SCRATCH_SEEDS:
        spec = specs[f"job-xbx-ihep-scratch-xbb-s{seed}-raunav.yaml"].replace(
            f"xbx-ihep-scratch-xbb-s{seed}-raunav", f"xbx-ihep-scratch-xbb-a100-s{seed}-raunav")
        spec = spec.replace('nvidia.com/gpu: "1"', 'nvidia.com/a100: "1"')
        spec = re.sub(r"\n\s+- key: nvidia\.com/gpu\.product\n\s+operator: In\n\s+values: \[[^\]]*\]", "", spec)
        specs[f"job-xbx-ihep-scratch-xbb-a100-s{seed}-raunav.yaml"] = spec
    # the from-scratch chain proven on the stand-in: Sophon's own window (mX = 200)
    specs["job-xbx-scratch-dryrun-raunav.yaml"] = scratch_spec(
        "xbb_jc2", 1, name="xbx-scratch-dryrun-raunav", pin=PIN_DRYRUN, out_root=DRYRUN_ROOT, epochs=2,
        mx=X.SOPHON_MX, extract_args=" --max-jets 200000", gpus=DRYRUN_GPUS)
    # the section's figure, table and macros: on the stand-in fits (dry run), then the real ones
    # the pin in the name: each tagged dry run is its own job (the first ran at mtx-s2.27)
    tag = PIN_REPORT.removeprefix("mtx-s").replace(".", "")
    specs["job-xbx-report-dryrun-raunav.yaml"] = report_spec(
        f"xbx-report-dryrun-s{tag}-raunav", FITS, f"/data/results/xbx_dryrun/report_{PIN_REPORT}", " --as xbb_jc2=xbb")
    specs["job-xbx-ihep-report-raunav.yaml"] = report_spec("xbx-ihep-report-raunav", FITS_IHEP,
                                                           f"{EX_ROOT}/report_ihep_{PIN_IHEP_REPORT}",
                                                           pin=PIN_IHEP_REPORT)
    return _ihep_line(specs)


# ------------------------------------------------------------------ the self-supervised runs (-ca 2026-12-21, B1)
SSL_OUT_DIR = OUT_DIR / "ssl"          # not experiments/XBS/k8s itself, whose files are build()'s
FITS_SSL = f"{EX_ROOT}/fits_ihep_ssl_v5"
SSL_ARM = "L188"      # extract_xbx's vocabulary record only: no output layer, no head scores (as the untrained networks)
# what the tag must carry: the pooled read-out of fit_xbx.py and extract_xbx.py as the real samples ran it
NEEDED_SSL = {**NEEDED_IHEP, "experiments/XBS/fit_xbx.py": "--readout"}


def ssl_models() -> list[tuple[str, str, str, int, int, str]]:
    """(model, run directory, arm, classes, regression outputs, checkpoint) of configs/arms/v2_ssl_runs.txt: no output
    layer (K 0, REG 0, rung none), best70 (as build_jc2bal_jobs.ssl_models)."""
    runs = [ln.strip() for ln in (ROOT / "configs/arms/v2_ssl_runs.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    return [(m, m, SSL_ARM, 0, 0, "best70") for m in runs]


def _run_done(run: str) -> str:
    d = f"{BX.V2_ROOT}/{run}"
    return f'          [ -f {d}/DONE ] || {{ echo "FATAL: {d} has not finished"; exit 42; }}\n'


def ssl_fit_spec(model: str, run: str, ckpt: str, tag: str, mx: float = MX) -> str:
    """CPU: the linear probe on the pooled token, both samples, each fit once (a fit is never overwritten); refused
    until every split of the extraction has its manifest."""
    splits = [f"{s}/{p}" for s in IHEP_SIGNALS for p in ("train", "val", "eval")] + ["qcd/eval"]
    body = _run_done(run) + "".join(
        f'          [ -f {EX_ROOT}/{model}/{sp}/{ckpt}/manifest.json ] || {{ echo "FATAL: {model} {sp} not extracted"; exit 42; }}\n'
        for sp in splits)
    body += "".join(f"          [ -f {FITS_SSL}/{s}/{model}.json ] || python3 experiments/XBS/fit_xbx.py model --root {EX_ROOT} "
                    f"--model {model} \\\n            --signals {s} --checkpoint {ckpt} {window_arg(mx)} --mx {mx:g} "
                    f"--linear-only --grid v5 --readout pooled --out {FITS_SSL}/{s} || halt\n" for s in IHEP_SIGNALS)
    return _cpu(f"xbx-ihep-ssl-fit-{model.removeprefix('mtx-')}-raunav", body, pin=tag)


def build_ssl(tag: str, mx: float = MX) -> dict[str, str]:
    """{file: spec} of the self-supervised runs: one GPU extraction (both samples, pooled token kept) and one CPU fit
    per run, at the real samples' line, requests and node exclusions."""
    specs = {}
    for model, run, arm, k, reg, ckpt in ssl_models():
        stem = model.removeprefix("mtx-")
        specs[f"job-xbx-ihep-ssl-x-{stem}-raunav.yaml"] = x_spec(
            model, run, arm, k, reg, ckpt, IHEP_SIGNALS, prefix="xbx-ihep-ssl", pin=tag,
            gates=tuple(f"{CLOSURE_ROOT}/{s}/PASS" for s in IHEP_SIGNALS), pooled=True, guard=_run_done(run))
        specs[f"job-xbx-ihep-ssl-fit-{stem}-raunav.yaml"] = ssl_fit_spec(model, run, ckpt, tag, mx)
    specs = _ihep_line(specs)
    return {n: LAUNCH.pin_runtime(_ihep_size(n, t, IHEP_REQ["x" if "-ssl-x-" in n else "fit"])) for n, t in specs.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ssl-tag", metavar="TAG", help="write only the self-supervised runs' specs, cloning TAG, into "
                                                     "experiments/XBS/k8s/ssl/")
    ap.add_argument("--signals", nargs="+", default=list(SIGNALS))
    ap.add_argument("--mx", type=float, default=MX, help="the samples' resonance mass, GeV")
    ap.add_argument("--pin-not-yet-tagged", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if a.ssl_tag:
        BX.verify_pin(a.ssl_tag, list(NEEDED_SSL), a.pin_not_yet_tagged, NEEDED_SSL)
        specs = build_ssl(a.ssl_tag, a.mx)
        ssl_guards.check(a.ssl_tag, "".join(specs.values()))
        if not a.check_only:
            SSL_OUT_DIR.mkdir(parents=True, exist_ok=True)
            for name, text in specs.items():
                (SSL_OUT_DIR / name).write_text(text)
        print(f"{len(specs)} specs {'checked' if a.check_only else 'written to ' + str(SSL_OUT_DIR.relative_to(ROOT))}")
        return 0
    BX.verify_pin(PIN, list(NEEDED), a.pin_not_yet_tagged, NEEDED)
    BX.verify_pin(PIN_IHEP, list(NEEDED_IHEP), a.pin_not_yet_tagged, NEEDED_IHEP)
    BX.verify_pin(PIN_REPORT, list(NEEDED_REPORT), a.pin_not_yet_tagged, NEEDED_REPORT)
    BX.verify_pin(PIN_IHEP_REPORT, list(NEEDED_REPORT), a.pin_not_yet_tagged, NEEDED_REPORT)
    specs = build(tuple(a.signals), a.mx)
    if not a.check_only:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for name, text in specs.items():
            (OUT_DIR / name).write_text(text)
    print(f"{len(specs)} specs {'checked' if a.check_only else 'written to ' + str(OUT_DIR.relative_to(ROOT))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

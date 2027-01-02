#!/usr/bin/env python3
"""Evaluation jobs of a finished run with generator matching (docs of the plan: ops/plan_genmatch_1229.txt, 4. Tests).

Every spec is the one that ran for a label-only model or a third flavor run, with the run, the tag and the output folder
replaced; a pattern that is not the one known here stops the builder. The export (experiments/MTX/export_branch.py) gives
two runs: <run>gcont, the matching branch (every test), and <run>gcls, the classification branch (frozen features only).
The mean particle token (section 6 of the paper, 1 Jan 2027) is the same for both branches and is read for <run>gcont alone.

    python3 scripts/build_gen_eval_jobs.py --tag TAG --run l188gen-s1 [--a100] [--branches gcont] > queue.txt
    python3 scripts/build_gen_eval_jobs.py --tag TAG --run all        # after all six: the common charm rejection

The specs go to experiments/EVAL/k8s/v2/gen/; the lines for scripts/ops/job_queue.py are printed. --a100: fine-tuning from
the A100 queue. The attentive probe reads the particle tokens, which both branches share: its two results are equal.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_xbx_ext_jobs as E  # noqa: E402

OUT_DIR = ROOT / "experiments/EVAL/k8s/v2/gen"
QUEUE_DIR = ".claude/worktrees/gen-eval/experiments/EVAL/k8s/v2/gen"
RUNS = tuple(f"{a}gen-s{k}" for k in (1, 2, 3) for a in ("l188", "r16q1"))
BRANCHES = ("gcont", "gcls")
CLASSES = {"l188": 188, "r16q1": 17}
ARM = {"l188": "L188", "r16q1": "R16_Q1"}
IMAGE = "gitlab-registry.nrp-nautilus.io/escheuller/transfer-learning"
DIGEST = IMAGE + "@sha256:db235b515a278198ebc6dc2c607c9c38cfb10e6b46e29ed2847ec9f4af6191e7"
BAD_NODES = ("k8s-haosu-03.sdsc.optiputer.net", "k8s-haosu-05.sdsc.optiputer.net", "k8s-haosu-09.sdsc.optiputer.net",
             "ry-gpu-08.sdsc.optiputer.net", "hcc-nrp-shor-c6017.unl.edu", "ren-gp-argo-01.madren.org")
A100 = ("NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe", "NVIDIA-A100-PCIE-40GB")
BENCH_GPU = ("NVIDIA-GeForce-RTX-3090", "NVIDIA-L40", "NVIDIA-L40S", "NVIDIA-RTX-A6000", "NVIDIA-A40", "NVIDIA-GeForce-RTX-4090",
             "NVIDIA-RTX-A5000", "Tesla-V100-SXM2-32GB", "NVIDIA-A10", "NVIDIA-RTX-5000-Ada-Generation")      # as the self-supervised runs
OLD = "flavf1r-s3"      # the third flavor run whose frozen readouts are the patterns
SSL = "mpmcfm-s1"       # the self-supervised run whose mean-token readouts are the patterns
STORAGE = """          USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
          [ "${USED}" -le 90 ] || { echo "FATAL: /data at ${USED}%"; exit 42; }
"""
PATTERNS = {
    "export": "experiments/EVAL/k8s/v2/job-ckpt-identity-flavor3-raunav.yaml",
    "x": f"experiments/FT/k8s/jc2bal/job-jc2bal-x-{OLD}-raunav.yaml",
    "attn": f"experiments/FT/k8s/jc2bal/job-jc2bal-attn-{OLD}-raunav.yaml",
    "linear": f"experiments/EVAL/k8s/v2/refit_v5/job-refit5-fit-{OLD}-raunav.yaml",
    "pairs": f"experiments/FT/k8s/curves/job-readout-pairs188-{OLD}-raunav.yaml",
    "large": "experiments/EVAL/k8s/v2/job-large-pairs-flavor3-raunav.yaml",
    "rej": "experiments/EVAL/k8s/v2/job-large-pairs-flavor3-rej-raunav.yaml",
    "mean_x": f"experiments/FT/k8s/jc2bal/job-jc2bal-pooled-x-{SSL}-raunav.yaml",
    "mean_fit": f"experiments/FT/k8s/jc2bal/job-jc2bal-pooled-fit-{SSL}-raunav.yaml",
    "jc1_x": f"experiments/EVAL/k8s/v2/meantoken/job-meantoken-x-{SSL}-raunav.yaml",
    "jc1_fit": f"experiments/EVAL/k8s/v2/meantoken/job-meantoken-fit-{SSL}-raunav.yaml",
    "mass": "experiments/EVAL/k8s/v2/job-mass-meantoken-init-raunav.yaml",
    "mlp": "experiments/EVAL/k8s/v2/refit_v5/job-refit5-mlp-raunav.yaml",
    "pairs_ft": "experiments/EVAL/k8s/v2/job-pairs188-ft-flavor3-raunav.yaml",
    "jc2b": "experiments/FT/k8s/budget/job-ft-budget-flav3-jc2b1e6-raunav.yaml",
    "jc1": "experiments/FT/k8s/budget/job-ft-budget-fixed-rate-jc1e6gen188-raunav.yaml",
    "top": "experiments/FT/k8s/job-ft-v2-bench-best70-l188-s1-top-raunav.yaml",
    "qg": "experiments/FT/k8s/job-ft-v2-bench-best70-l188-s1-qg-raunav.yaml",
}
FT_ROOT, BENCH_ROOT = "/data/results/ft_v2/fixed_rate", "/data/results/ft_v2/best70_gen"
FT_METRICS = "/data/results/ft_v2/gen_metrics"
LARGE = "/data/results/eval/large_pairs"
# what the tag must hold: path, text
NEEDED = (("experiments/MTX/export_branch.py", "def branch_state("), ("experiments/EVAL/large_pair_scores.py", '"gcont", "gcls"'),
          ("experiments/EVAL/large_pair_rejection.py", '"--gen"'), ("experiments/XBS/bb_angle.py", "def fit("),
          ("experiments/XBS/fit_xbx.py", "the class outputs are the same for every jet"), ("experiments/EVAL/atlas_resolution.py", '"--readout"'),
          ("experiments/EVAL/pooled_jc1.py", '"--token"'), ("experiments/FT/roc_points.py", "GEN_CELL"), ("experiments/FT/budget_metrics.py", '"--expect-gen"'))


def replaced(text: str, *pairs) -> str:
    """Each (old, new, count): old must occur exactly count times."""
    for old, new, n in pairs:
        if text.count(old) != n:
            raise SystemExit(f"FATAL: the pattern is not the spec this builder knows: {text.count(old)} x {old!r}, not {n}")
        text = text.replace(old, new)
    return text


def pattern(key: str, name: str, comment: str, tag: str, old_tag: str) -> str:
    """The spec that ran, under the new name and tag, its comment replaced."""
    text = (ROOT / PATTERNS[key]).read_text()
    text, n = re.subn(r"metadata:\n(  #.*\n)+  name: \S+\n", f"metadata:\n  # GENERATED by scripts/build_gen_eval_jobs.py: {comment}\n  name: {name}\n", text)
    if n != 1:
        raise SystemExit(f"FATAL: {PATTERNS[key]}: no name")
    return replaced(text, (old_tag, tag, 1))


def without_bad_nodes(text: str) -> str:
    have = r"(key: kubernetes\.io/hostname\n\s+operator: NotIn\n\s+values: \[)([^\]]*)\]"
    if re.search(have, text):
        return re.sub(have, lambda m: m[1] + m[2] + "".join(f', "{n}"' for n in BAD_NODES if n not in m[2]) + "]", text)
    region = '                values: ["us-west"]\n'
    row = "              - key: kubernetes.io/hostname\n                operator: NotIn\n                values: [{}]\n"
    return replaced(text, (region, region + row.format(", ".join(f'"{n}"' for n in BAD_NODES)), 1))


def cards(text: str, products: tuple) -> str:
    text, n = re.subn(r"(key: nvidia\.com/gpu\.product\n\s+operator: In\n\s+values: )\[[^\]]*\]",
                      lambda m: m[1] + "[" + ", ".join(f'"{p}"' for p in products) + "]", text)
    if n != 1:
        raise SystemExit("FATAL: the pattern has no single list of cards")
    return text


def cases(text: str, line: str) -> str:
    """One line for index 0 in place of the pattern's."""
    text, n = re.subn(r"(?m)^( +)0\) .*;;\n(?:\1\d+\) .*;;\n)*", lambda m: f"{m[1]}0) {line};;\n", text)
    if n != 1:
        raise SystemExit("FATAL: the pattern has no single list of cells")
    return text


def first_case(key: str) -> str:
    return re.search(r"(?m)^ +0\) (.*);;$", (ROOT / PATTERNS[key]).read_text())[1]


def specs(run: str, tag: str, a100: bool = False, branches=BRANCHES) -> list[tuple[str, str, str, str]]:
    """(job name, jobs it waits for, what it is, spec), in the order of launch."""
    kind, seed = re.fullmatch(r"(l188|r16q1)gen-s(\d)", run).groups()
    k, a = CLASSES[kind], ARM[kind]
    src = f"/data/results/mtx_v2/mtx-{run}"
    out = []

    def add(name, needs, what, text):
        out.append((f"{name}-raunav", ",".join(f"{n}-raunav" for n in needs), what, without_bad_nodes(text)))

    export = f"gen-export-{run}"
    old = "python3 experiments/EVAL/checkpoint_identity.py --runs configs/arms/v2_flav_runs.txt --root /data/results/mtx_v2 --out /data/results/eval/v2_ckpt_identity/identity_flavor3.json"
    add(export, [], "its two branches as runs of their own (CPU)", replaced(
        pattern("export", f"{export}-raunav", f"the two branches of mtx-{run} as runs of their own. CPU.", tag, "mtx-s5.03"),
        (old, f"python3 experiments/MTX/export_branch.py {src}", 1)))

    ms = {b: f"{kind}{b}-s{seed}" for b in branches}
    for b, m in ms.items():
        model = f"mtx-{m}"
        text = pattern("attn", f"jc2bal-attn-{m}-raunav", f"attentive probe on the frozen particle tokens of {model}. GPU.", tag, "mtx-s4.09")
        add(f"jc2bal-attn-{m}", [export], "attentive probe, JetClass-II (GPU)", cases(text, replaced(first_case("attn"), (OLD, m, 2), ("K=17", f"K={k}", 1))))
        text = pattern("x", f"jc2bal-x-{m}-raunav", f"features of {model} on the class-balanced JetClass-II sets. GPU.", tag, "mtx-s4.09")
        add(f"jc2bal-x-{m}", [export], "features, JetClass-II (GPU)", replaced(
            cases(text, replaced(first_case("x"), (OLD, m, 2), ("K=17", f"K={k}", 1))), ('-le 85 ]', '-le 90 ]', 1), ("backoffLimitPerIndex: 6", "backoffLimitPerIndex: 1", 1)))
        row = (model, model, a, k, 0, "best70")
        add(f"xbx-ext-x-{m}", [export], "resonance features (GPU)", E.finish("x", E.x_spec(row, tag)))

    if "gcont" in ms:
        m = ms["gcont"]
        for key, name, what in (("mean_x", f"jc2bal-pooled-x-{m}", "JetClass-II"), ("jc1_x", f"meantoken-x-{m}", "JetClass")):
            text = pattern(key, f"{name}-raunav", f"mean particle token of mtx-{m} on {what}. GPU.", tag, "mtx-s5.01")
            line = replaced(first_case(key), (SSL, m, 2), ("K=0", f"K={k}", 1), *([("ARM=L188", f"ARM={a}", 1)] if key == "jc1_x" else []))
            add(name, [export], f"features with the mean particle token, {what} (GPU)",
                replaced(cases(text, line), ("parallelism: 5", "parallelism: 1", 1)) if key == "jc1_x" else cases(text, line))
        for key, old_tag, old_run, runs, task, leg, retries, what in (
                ("jc2b", "mtx-s3.36", "flavf0-s3", 3, "jc2b", "leg_jc2b", 0, "JetClass-II"), ("jc1", "mtx-s3.47", "l188-s1", 3, "jc1", "leg2", 3, "JetClass")):
            name = f"ft-budget-{task}-1e6-{m}"
            text = pattern(key, f"{name}-raunav", f"mtx-{m} fine-tuned on the largest {what} sample, the label-only models' recipe and rate. GPU, no retry.", tag, old_tag)
            text = cases(text, replaced(first_case(key), (old_run, m, 3)))
            text = replaced(text, (f"completions: {runs}", "completions: 1", 1), (f"backoffLimitPerIndex: {retries}", "backoffLimitPerIndex: 0", 1))
            if key == "jc1":
                text = replaced(text, ("parallelism: 0", "parallelism: 1", 1))
            if f"CELL={FT_ROOT}/{leg}/{m}/N1000000/s1;;" not in text:
                raise SystemExit(f"FATAL: {PATTERNS[key]}: another cell than {leg}/N1000000")
            if a100:
                text = replaced(cards(text, A100), ('nvidia.com/gpu: "1"', 'nvidia.com/a100: "1"', 2), ('cpu: "4"', 'cpu: "3"', 2),
                                ('values: ["us-west"]', 'values: ["us-west", "us-central"]', 1))
            add(name, [export], f"fine-tuning on the largest {what} sample (GPU, no retry)", text)
        for task, full in (("top", "1200000"), ("qg", "1600000")):
            name, was = f"ft-v2-bench-best70gen-{m}-{task}", f"ft-v2-bench-best70-l188-s1-{task}-raunav"
            text = pattern(task, f"{name}-raunav", f"mtx-{m} fine-tuned on the full {task} set, as the label-only models. GPU, no retry.", tag, "mtx-s1.98")
            text = replaced(text, (f"SHARD={was}", f"SHARD={name}-raunav", 1), ("ROOT_OUT=/data/results/ft_v2/best70\n", f"ROOT_OUT={BENCH_ROOT}\n", 1),
                            (f'{task}) echo "1000 10000 100000 {full}";;', f'{task}) echo "{full}";;', 1) if task == "top" else
                            (f'{task})  echo "1000 10000 100000 {full}";;', f'{task})  echo "{full}";;', 1),
                            ("mtx-l188-s1 --rule best70 --link /workspace/ckpt/l188-s1.pt", f"mtx-{m} --rule best70 --link /workspace/ckpt/{m}.pt", 1),
                            ('INITS="l188-s1:/workspace/ckpt/l188-s1.pt:188:1"', f'INITS="{m}:/workspace/ckpt/{m}.pt:{k}:1"', 1),
                            ('"$p" -lt 85 ]', '"$p" -le 90 ]', 1), ("backoffLimit: 20", "backoffLimit: 0", 1),
                            (f"{IMAGE}:cu121", DIGEST, 1), ("-q pyarrow ||", "-q pyarrow==25.0.1 ||", 1),
                            ('          value: "Tesla-V100-SXM2-32GB"\n', f'          value: "{",".join(A100 if a100 else BENCH_GPU)}"\n', 1))
            text = cards(text, A100 if a100 else BENCH_GPU)
            if a100:
                text = replaced(text, ('nvidia.com/gpu: "1"', 'nvidia.com/a100: "1"', 2))
            add(name, [export], f"fine-tuning on the full {'top-tagging' if task == 'top' else 'quark-gluon'} set (GPU, no retry)", text)

    for b, m in ms.items():
        model = f"mtx-{m}"
        text = pattern("linear", f"refit5-fit-{m}-raunav", f"linear probes on the class token of {model}. CPU.", tag, "mtx-s4.09")
        add(f"refit5-fit-{m}", [f"jc2bal-x-{m}"], "linear probes, JetClass-II (CPU)", replaced(
            cases(text, replaced(first_case("linear"), (OLD, m, 2))), ("backoffLimitPerIndex: 2", "backoffLimitPerIndex: 1", 1)))
        text = pattern("pairs", f"readout-pairs188-{m}-raunav", f"the 188-class pair readouts of {model}. CPU.", tag, "mtx-s4.09")
        add(f"readout-pairs188-{m}", [f"refit5-fit-{m}", f"jc2bal-attn-{m}"], "pairs from the 188 scores (CPU)", replaced(
            text, (f"mtx-{OLD}", model, 4), (f"{IMAGE}:cu121", DIGEST, 1)))
        row = (model, model, a, k, 0, "best70")
        add(f"xbx-ext-fit-{m}", [f"xbx-ext-x-{m}"], "resonance fits (CPU)", E.finish("fit", E.fit_spec(row, tag)))
        angle = f"{E.B.EX_ROOT}/bb_angle"
        body = f"          [ -f {angle}/labels.npz ] || {{ echo 'FATAL: no {angle}/labels.npz (xbx-ext-angle-raunav writes it)'; exit 42; }}\n"
        for token in ("class", "pooled") if E.pooled(model) else ("class",):
            body += (f"          python3 experiments/XBS/bb_angle.py fit --checkpoint best70 --readout {token} --models {model} || halt\n"
                     f"          [ -f {angle}/{token}/{model}.json ] || {{ echo 'FATAL: nothing fitted'; exit 42; }}\n")
        add(f"xbx-ext-angle-{m}", [f"xbx-ext-x-{m}"], "opening angle of X->bb (CPU)", E.finish("fit", E.B._cpu(f"xbx-ext-angle-{m}-raunav", body, pin=tag)))
        groups = [(f"large-pairs-{m}", m, [f"refit5-fit-{m}", f"jc2bal-attn-{m}"], "frozen")]
        if b == "gcont":
            groups.append((f"large-pairs-ft-{m}", f"{m}-ft", [f"ft-budget-jc2b-1e6-{m}"], "fine-tuned"))
        for name, group, needs, what in groups:
            text = pattern("large", f"{name}-raunav", f"large pair samples, {model}, {what}. CPU.", tag, "mtx-s5.03")
            add(name, needs, f"large charm samples, {what} (CPU)", replaced(
                text, ("--group flavor3 --shard ${JOB_COMPLETION_INDEX} 2", f"--group {group} --shard ${{JOB_COMPLETION_INDEX}} 1", 1),
                ("completions: 2", "completions: 1", 1), ("parallelism: 2", "parallelism: 1", 1)))
    if "gcont" in ms:
        add_cpu(add, ms["gcont"], tag)
    needs = [f"large-pairs-{m}" for m in ms.values()] + ([f"large-pairs-ft-{ms['gcont']}"] if "gcont" in ms else [])
    add(f"large-pairs-rej-{run}", needs, "charm rejection beside the label sets, one run (CPU)", rejection(f"large-pairs-rej-{run}", list(ms.values()), run, tag))
    return out


def add_cpu(add, m: str, tag: str) -> None:
    """The CPU readouts of one matching branch beyond those of a label-only flavor run: the mean particle token, the MLP probe,
    the class token on JetClass, and the accuracies and pairs of the fine-tuned runs."""
    model = f"mtx-{m}"
    text = pattern("mean_fit", f"jc2bal-pooled-fit-{m}-raunav", f"linear probe on the mean particle token of {model}. CPU.", tag, "mtx-s5.01")
    text = replaced(cases(text, replaced(first_case("mean_fit"), (SSL, m, 1))), ("          esac\n", "          esac\n" + STORAGE, 1))      # it writes probabilities
    add(f"jc2bal-pooled-fit-{m}", [f"jc2bal-pooled-x-{m}"], "linear probe, mean particle token, JetClass-II (CPU)", text)
    text = pattern("mass", f"mass-meantoken-{m}-raunav", f"jet mass from the mean particle token of {model}, as mass-meantoken. CPU.", tag, "mtx-pt.1")
    add(f"mass-meantoken-{m}", [f"jc2bal-pooled-x-{m}"], "jet mass, mean particle token (CPU)", replaced(
        text, ("MODELS=(init-s1 init-s2 init-s3)", f"MODELS=({model})", 1), ("/jc2bal/test/init_bn;", "/jc2bal/test/best70;", 1), ("/DONE_init", f"/DONE_{m}", 1),
        ("completions: 3", "completions: 1", 1), ("parallelism: 3", "parallelism: 1", 1)))
    text = pattern("jc1_fit", f"meantoken-fit-{m}-raunav", f"linear probes on both tokens of {model}, JetClass. CPU.", tag, "mtx-s5.01")
    fit = re.search(r"(?m)^ +python3 experiments/EVAL/pooled_jc1\.py .*\n", text)[0]
    add(f"meantoken-fit-{m}", [f"meantoken-x-{m}"], "linear probes, JetClass (CPU)", replaced(
        cases(text, replaced(first_case("jc1_fit"), (SSL, m, 1))), ("parallelism: 5", "parallelism: 1", 1),
        (fit, fit + replaced(fit, ("${CHECK}", "${CHECK} --token class", 1), ("/fits_jc1 ", "/fits_jc1_class ", 1), ("/fits_jc1_probs ", "/fits_jc1_class_probs ", 1)), 1)))
    text = pattern("mlp", f"refit5-mlp-{m}-raunav", f"MLP probe on the class token of {model}. CPU.", tag, "mtx-s2.98")
    add(f"refit5-mlp-{m}", [f"jc2bal-x-{m}"], "MLP probe, JetClass-II (CPU)", replaced(
        cases(text, replaced(first_case("mlp"), ("l188-s1", m, 2))), ("completions: 31", "completions: 1", 1), ("backoffLimitPerIndex: 2", "backoffLimitPerIndex: 1", 1)))
    text = pattern("pairs_ft", f"pairs188-ft-{m}-raunav", f"the 188-class pairs of {model} after fine-tuning. CPU.", tag, "mtx-s5.03")
    add(f"pairs188-ft-{m}", [f"ft-budget-jc2b-1e6-{m}"], "pairs from the fine-tuned 188 scores (CPU)", replaced(
        text, ("--models mtx-flavf0-s3 mtx-flavf1r-s3 mtx-flavf1-s3 ", f"--models {model} ", 1)))
    fine_tuned = [f"ft-budget-{t}-1e6-{m}" for t in ("jc2b", "jc1")] + [f"ft-v2-bench-best70gen-{m}-{t}" for t in ("top", "qg")]
    add(f"gen-readout-{m}", fine_tuned, "accuracies of the fine-tuned runs (CPU)", accuracies(f"gen-readout-{m}", [m], f"{FT_METRICS}_{m}.json", tag))


def accuracies(name: str, runs: list, out: str, tag: str) -> str:
    """The readout of the fine-tuned cells of these runs (budget_metrics.py), refused while one is missing."""
    text = pattern("pairs_ft", f"{name}-raunav", f"accuracies of {', '.join(runs)} after fine-tuning on the largest samples. CPU.", tag, "mtx-s5.03")
    i = text.index("          python3 experiments/FT/roc_points.py")
    body = (f"          [ ! -e {out} ] || {{ echo 'exists: {out}'; exit 0; }}\n"
            f"          python3 experiments/FT/budget_metrics.py --root {FT_ROOT} --expect-gen {' '.join(runs)} --out {out}.new\n"
            f"          python3 -c \"import json, sys; d = json.load(open(sys.argv[1])); sys.exit('FATAL: missing %s' % d['missing'] if d['missing'] else 0)\" {out}.new\n"
            f"          mv {out}.new {out}\n")
    return text[:i] + body + text[text.index("\n", i) + 1:]


def rejection(name: str, models: list, label: str, tag: str) -> str:
    """The rejection beside the label sets; the common one (all six runs) also the curves."""
    text = pattern("rej", f"{name}-raunav", f"rejection on the large pair samples, {label}. CPU.", tag, "mtx-s5.03")
    out = f"{LARGE}/rejection_gen.json" if label == "all" else f"{LARGE}/rejection_gen_{label}.json"
    old = f"          python3 experiments/EVAL/large_pair_curves.py --scores {LARGE} --out {LARGE}/curves_flavor3\n"
    return replaced(text, (f"--more --flavor-runs 3 --flavor-ft-runs 3 --out {LARGE}/rejection_flavor3.json", f"--gen {' '.join(models)} --out {out}", 1),
                    (old, old.replace("curves_flavor3", "curves_gen") if label == "all" else "", 1))


def everything(tag: str, branches=BRANCHES) -> list:
    models = [f"{r.replace('gen-', b + '-')}" for b in branches for r in sorted(RUNS)]
    name = "large-pairs-rej-gen"
    rows = [(f"{name}-raunav", "", "charm rejection and curves of all six runs (CPU)", without_bad_nodes(rejection(name, models, "all", tag)))]
    if "gcont" in branches:
        name, runs = "gen-readout-all", [r.replace("gen-", "gcont-") for r in sorted(RUNS)]
        rows.append((f"{name}-raunav", "", "accuracies of all six runs (CPU)", without_bad_nodes(accuracies(name, runs, f"{FT_METRICS}.json", tag))))
    return rows


def queue(rows: list, run: str, tag: str) -> str:
    return "".join(f"{n} | {needs} | generator matching {run}, {what}, tag {tag} | {QUEUE_DIR}/job-{n}.yaml\n" for n, needs, what, _ in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", required=True, choices=(*RUNS, "all"))
    ap.add_argument("--a100", action="store_true", help="fine-tuning from the A100 queue")
    ap.add_argument("--branches", nargs="+", choices=BRANCHES, default=list(BRANCHES))
    a = ap.parse_args(argv)
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", f"refs/tags/{a.tag}"], capture_output=True).returncode:
        raise SystemExit(f"FATAL: no tag {a.tag}")
    for path, needed in NEEDED:
        if needed not in subprocess.run(["git", "-C", str(ROOT), "show", f"{a.tag}:{path}"], capture_output=True, text=True).stdout:
            raise SystemExit(f"FATAL: {a.tag} lacks {needed!r} in {path}")
    rows = everything(a.tag, a.branches) if a.run == "all" else specs(a.run, a.tag, a.a100, a.branches)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, _, _, text in rows:
        (OUT_DIR / f"job-{name}.yaml").write_text(text)
    sys.stdout.write(queue(rows, a.run, a.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

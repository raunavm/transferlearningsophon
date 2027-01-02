"""Jobs for X->bb and X->bs as Sophon does it (arXiv:2405.12972 Sec. III, App. B.3 and B.5; user 2026-12-28): the
classifiers train on the extended samples (variable resonance mass, JetClass-II kinematics) and are tested on the whole
200 GeV samples. New folders throughout, so nothing of the earlier study (build_xbx_jobs.py) is touched or mixed in.

  xbx-ext-stage-<sig>      CPU. The 200 GeV sample whole into STAGE/<sig>/eval, the extended sample checked, and the
                           matched pair (up to 1.25M jets a class) drawn from it against the held-out QCD.
  xbx-ext-x-<model>        GPU. Both signals in one pass, the mean token too where the paper uses it (pooled()). The QCD
                           test jets are the ones of the earlier study: its features are linked where they hold what
                           is needed, else extracted.
  xbx-ext-fit-<model>      CPU. Head (2.5M examples, one pass) and linear probe (v5 grid) on the class token, and the
                           linear probe on the mean token; untrained and self-supervised models have linear probes only.
  xbx-ext-angle            CPU. Opening angle of the two b quarks of X->bb from the same features (experiments/XBS/bb_angle.py),
                           for every model whose features are there: apply again (after deleting the job) for the rest.
  xbx-ext-scratch-<sig>-s<k>  GPU. 50 epochs of the pair, as build_xbx_jobs.scratch_spec.

  xbx-ext-scratch-<sig>-a100-s<k>  The same run from the A100 queue, same folder and lock: whichever starts first runs.

    python3 scripts/build_xbx_ext_jobs.py --tag TAG [--check-only]
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_xbx_jobs_ext", ROOT / "scripts/build_xbx_jobs.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

OUT_DIR = ROOT / "experiments/XBS/k8s/ext"
OLD_STAGE, OLD_EX = B.STAGE, B.EX_ROOT                       # /data/xbx/v2, /data/results/eval/xbx
B.STAGE, B.EX_ROOT = "/data/xbx/v3", "/data/results/eval/xbx_v3"
SCRATCH = "/data/results/xbx/scratch_v3"
TRAIN_DIRS = {"xbb": "/data/woodson_train_ntuples/train_hbb_ntuple", "xbs": "/data/woodson_train_ntuples/train_hbs_ntuple"}
FLAVOR_THIRD = ("mtx-flavf0-s3", "mtx-flavf1-s3", "mtx-flavf1r-s3")
SIGNALS = B.IHEP_SIGNALS
WINDOW = B.window_arg(B.MX)
BAD_NODES = ("ry-gpu-08.sdsc.optiputer.net", "k8s-haosu-05.sdsc.optiputer.net", "k8s-haosu-03.sdsc.optiputer.net")
# a training file holds 500,000 jets, ~6 GB padded; a loader process keeps one and prepares the next (scratch has two
# processes and was OOM-killed at 32Gi, 29 Dec)
REQ = {"stage": {"memory": "48Gi", "cpu": "4"}, "x": {"memory": "32Gi", "cpu": "3"}, "fit": {"memory": "32Gi", "cpu": "4"},
       "scratch": {"memory": "64Gi", "cpu": "3"}}

# the extractions stay off the cards the from-scratch runs wait for in us-west (user, 29 Dec: those runs come first)
SPARE_GPU = ("NVIDIA-GeForce-RTX-2080-Ti", "NVIDIA-GeForce-GTX-1080-Ti", "Quadro-RTX-8000", "NVIDIA-TITAN-Xp", "NVIDIA-L4")

# an epoch of X->bb run 1 took over half an hour on an L4 (29 Dec): the other runs leave it out
FAST_GPU = tuple(g for g in B.LAUNCH.V2_FT_GPU if g != "NVIDIA-L4")


def models() -> list[tuple[str, str, str, int, int, str]]:
    """The models of the paper's resonance rows, the third flavor runs and the self-supervised runs."""
    grid = {run: (arm, k, reg) for run, arm, k, reg, _ in B.BX.v2_runs()}
    third = [(r, r, *grid.get(r, grid[r[:-1] + "1"]), "best70") for r in FLAVOR_THIRD]
    return B.models() + third + B.ssl_models()


def linear_only(model: str) -> bool:
    return "init" in model or "mpmcfm" in model


def pooled(model: str) -> bool:
    """The models the paper compares on the mean particle token: nested label sets, random groupings, untrained and
    self-supervised (build_meantoken_jobs), and the matching branch of the runs with generator matching."""
    return re.fullmatch(r"(init|mtx-(l188|l162|r42q1|r16q1|rand2p\d|mpmcfm|l188gcont|r16q1gcont))-s\d", model) is not None


def stage_spec(sig: str, tag: str) -> str:
    S = B.STAGE
    py = f"python3 experiments/XBS/stage_xbx.py --root {S}"
    body = (f"          [ -f {OLD_STAGE}/qcd/eval/DONE ] && [ -f {OLD_STAGE}/closure/{sig}/PASS ] || {{ echo 'FATAL: the earlier staging is absent'; exit 42; }}\n"
            f"          mkdir -p {S}; [ -e {S}/qcd ] || ln -s {OLD_STAGE}/qcd {S}/qcd || [ -e {S}/qcd ]\n"
            f"          TEST=$(ls {B.SAMPLE_DIRS[sig]}/*.root | sort); TRAIN=$(ls {TRAIN_DIRS[sig]}/*.root | sort)\n"
            f"          [ -f {S}/{sig}/eval/DONE ] || {py} convert-eval --name {sig} {WINDOW} --files ${{TEST}} || halt\n"
            f"          [ -f {S}/check_{sig}.json ] || python3 experiments/XBS/stage_xbx.py check {WINDOW} --files ${{TRAIN}} --out /tmp/check.json > /tmp/check.log || {{ tail -c 3000 /tmp/check.log; exit 42; }}\n"
            f"          [ -f {S}/check_{sig}.json ] || cp /tmp/check.json {S}/check_{sig}.json\n"
            f"          [ -f {S}/pairs/{sig}/DONE ] || {py} pair --signal {sig} --files ${{TRAIN}} || halt\n"
            f"          du -sh {S}/{sig} {S}/pairs/{sig}\n")
    return B._cpu(f"xbx-ext-stage-{sig}-raunav", body, pin=tag)


def x_spec(m: tuple, tag: str) -> str:
    model, run, arm, k, reg, ckpt = m
    old, new = f"{OLD_EX}/{model}/qcd/eval/{ckpt}", f"{B.EX_ROOT}/{model}/qcd/eval/{ckpt}"
    have = f"[ -f {old}/pooled.npy ] && " if pooled(model) else ""
    link = (f"          if {have}[ -f {old}/manifest.json ] && [ ! -e {new} ]; then\n"
            f"            mkdir -p {B.EX_ROOT}/{model}/qcd/eval; ln -s {old} {new}\n"
            f"            [ ! -f {OLD_EX}/{model}/qcd/eval/xbx.json ] || cp {OLD_EX}/{model}/qcd/eval/xbx.json {B.EX_ROOT}/{model}/qcd/eval/xbx.json\n"
            "          fi\n")
    guard = (B._run_done(run) if ckpt != "init" else "") + link
    return B.x_spec(model, run, arm, k, reg, ckpt, SIGNALS, prefix="xbx-ext", pin=tag, pooled=pooled(model), guard=guard)


def fit_spec(m: tuple, tag: str) -> str:
    model, run, _arm, _k, _reg, ckpt = m
    body = ""
    for s in SIGNALS:
        runs = [("pooled", "--linear-only --grid v5 --readout pooled")] if pooled(model) else []
        if "mpmcfm" not in model:      # the self-supervised class token is never trained
            runs.insert(0, ("class", "--grid v5" + (" --linear-only" if linear_only(model) else "")))
        for name, args in runs:
            out = f"{B.EX_ROOT}/fits/{name}/{s}"
            body += (f"          [ -f {out}/{model}.json ] || python3 experiments/XBS/fit_xbx.py model --root {B.EX_ROOT} --model {model} \\\n"
                     f"            --signals {s} --checkpoint {ckpt} {WINDOW} --mx {B.MX:g} {args} --out {out} || halt\n")
    return B._cpu(f"xbx-ext-fit-{model.removeprefix('mtx-')}-raunav", body, pin=tag)


def angle_spec(tag: str) -> str:
    by = {c: [m[0] for m in models() if m[5] == c] for c in dict.fromkeys(m[5] for m in models())}
    py, out = "python3 experiments/XBS/bb_angle.py", f"{B.EX_ROOT}/bb_angle"
    body = f"          [ -f {out}/labels.npz ] || {py} labels || halt\n"
    for ckpt, names in by.items():
        first = ["kinematics"] if ckpt == "best70" else []
        body += f"          {py} fit --checkpoint {ckpt} --readout class --models {' '.join(first + [n for n in names if 'mpmcfm' not in n])} || halt\n"
        body += f"          {py} fit --checkpoint {ckpt} --readout pooled --models {' '.join(n for n in names if pooled(n))} || halt\n"
    return B._cpu("xbx-ext-angle-raunav", body, pin=tag)


def finish(kind: str, text: str) -> str:
    """The present storage line, this study's requests, the nodes that failed lately, and at most one retry."""
    text = B._ihep_size("", text, REQ[kind])
    text = B.HOST_NOTIN.sub(lambda m: m[1] + m[2] + "".join(f', "{n}"' for n in (*B.IHEP_BAD_NODES, *BAD_NODES) if n not in m[2]) + "]", text)
    text = text.replace(B.GUARD, f"-le {B.IHEP_LINE} ]")
    if kind == "x":                    # any GPU: the list kept the grid's cards free while it trained
        text, n = re.subn(r"\n\s+- key: nvidia\.com/gpu\.product\n\s+operator: NotIn\n\s+values: \[[^\]]*\]", "", text)
        assert n == 1
        i = text.index("            - matchExpressions:")
        j = text.index("      volumes:", i)
        west, products = text[i:j], "              - key: nvidia.com/gpu.product\n                operator: In\n                values: [{}]\n"
        rows = [", ".join(f'"{g}"' for g in names) for names in (SPARE_GPU, SPARE_GPU + B.LAUNCH.V2_FT_GPU)]
        central = west.replace('values: ["us-west"]', 'values: ["us-central"]')
        assert central != west
        text = text[:i] + west + products.format(rows[0]) + central + products.format(rows[1]) + text[j:]
    if kind == "scratch":              # 4 GB read an epoch: us-central is near enough
        text = text.replace('values: ["us-west"]', 'values: ["us-west", "us-central"]')
    if kind != "scratch":              # a from-scratch run resumes from its last epoch and limits its own failures
        text = re.sub(r"backoffLimit: \d+", "backoffLimit: 1", text)
    return B.LAUNCH.pin_runtime(text)


def on_a100(text: str, name: str, owner: str | None = None) -> str:
    """The run from the A100 queue. The lock keeps its own name unless `owner` is given."""
    base = yaml.safe_load(text)["metadata"]["name"]
    text = text.replace(base, name).replace('nvidia.com/gpu: "1"', 'nvidia.com/a100: "1"')
    text, n = re.subn(r"\n\s+- key: nvidia\.com/gpu\.product\n\s+operator: In\n\s+values: \[[^\]]*\]", "", text)
    assert n == 1
    return text.replace(f"--owner {name}", f"--owner {owner}") if owner else text


def pool_spec(tag: str, stems: list[str], pods: int) -> str:
    """Pods that keep their GPU and extract one open model after the other, two at a time (experiments/XBS/extract_pool.py):
    one extraction used 3 GB of a GPU, half of its time, 2 CPUs and 19 GB of memory (29 Dec)."""
    text = finish("x", x_spec(next(m for m in models() if m[0].endswith(stems[0])), tag))
    i, j = text.index("          [ -f /data/xbx/v3/pairs/xbb/DONE ]"), text.index("        volumeMounts:")
    text = text[:i] + f"          python3 experiments/XBS/extract_pool.py --at-once 2 --models {' '.join(stems)}\n" + text[j:]
    text = text.replace(f"name: xbx-ext-x-{stems[0]}-raunav", "name: xbx-ext-pool-raunav")
    text, n = re.subn(r"  backoffLimit: \d+\n  podFailurePolicy:\n(?:    .*\n)+?(?=  template:)",
                      f"  completionMode: Indexed\n  completions: {pods}\n  parallelism: {pods}\n  backoffLimit: {2 * pods}\n", text)
    assert n == 1
    text = B._ihep_size("", text, {"memory": "44Gi", "cpu": "3"})
    # one term: any card that ran an extraction or a fine-tuning
    i, j = text.index("            - matchExpressions:"), text.index("      volumes:")
    term = text[i:text.index("            - matchExpressions:", i + 1)]
    term = term.replace('values: ["us-west"]', 'values: ["us-west", "us-central"]')
    cards = ", ".join(f'"{g}"' for g in dict.fromkeys(SPARE_GPU + B.LAUNCH.V2_FT_GPU + ("Tesla-V100-SXM2-16GB", "Tesla-V100-PCIE-16GB")))
    term, n = re.subn(r"(key: nvidia\.com/gpu\.product\n\s+operator: In\n\s+values: )\[[^\]]*\]", rf"\1[{cards}]", term)
    assert n == 1
    return text[:i] + term + text[j:]


def build(tag: str) -> dict[str, str]:
    out = {f"job-xbx-ext-stage-{s}-raunav.yaml": finish("stage", stage_spec(s, tag)) for s in SIGNALS}
    out["job-xbx-ext-angle-raunav.yaml"] = finish("fit", angle_spec(tag))
    for m in models():
        stem = m[0].removeprefix("mtx-")
        out[f"job-xbx-ext-x-{stem}-raunav.yaml"] = finish("x", x_spec(m, tag))
        out[f"job-xbx-ext-fit-{stem}-raunav.yaml"] = finish("fit", fit_spec(m, tag))
    for s in SIGNALS:
        for k in B.SCRATCH_SEEDS:
            name = f"xbx-ext-scratch-{s}-s{k}-raunav"
            out[f"job-{name}.yaml"] = finish("scratch", B.scratch_spec(s, k, name=name, pin=tag, out_root=SCRATCH, mx=B.MX,
                                                                       gpus=B.LAUNCH.V2_FT_GPU if (s, k) == ("xbb", 1) else FAST_GPU))
            a100 = f"xbx-ext-scratch-{s}-a100-s{k}-raunav"
            # X->bb run 1 left its lock behind when it ran out of memory: its A100 copy uses the same name
            out[f"job-{a100}.yaml"] = on_a100(out[f"job-{name}.yaml"], a100, name if (s, k) == ("xbb", 1) else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--pool", nargs="+", metavar="MODEL", help="write only the shared-GPU extraction of these models")
    ap.add_argument("--pods", type=int, default=6)
    a = ap.parse_args(argv)
    if a.pool:
        text = pool_spec(a.tag, a.pool, a.pods)
        B.ssl_guards.check(a.tag, text)
        (OUT_DIR / "job-xbx-ext-pool-raunav.yaml").write_text(text)
        return 0
    if not a.check_only:
        src = subprocess.run(["git", "-C", str(ROOT), "show", f"{a.tag}:experiments/XBS/stage_xbx.py"], capture_output=True, text=True).stdout
        if "def convert_eval(" not in src:
            raise SystemExit(f"FATAL: {a.tag} does not hold the staging of the extended samples")
        B.ssl_guards.check(a.tag, "".join(build(a.tag).values()))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for n, t in build(a.tag).items():
            (OUT_DIR / n).write_text(t)
    print(f"{len(build(a.tag))} specs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

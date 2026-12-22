#!/usr/bin/env python3
"""The linear probe on the mean particle token for the nested and random models, on the two tasks that had only the
class token (user 2026-12-21, item 4; up to 60 GPU-h, outside the self-supervised arm's cap), so that the
self-supervised model stands beside supervised models read the same way:

  x    GPU, one model an index: extract_v2.py with the mean particle token kept, on the resonance benchmark's splits
       (extract_xbx.py: X->bb, X->bs, the QCD evaluation jets) and on JetClass (train 1e6, validation, the 2M test
       jets) -> ROOT/{xbx,jc1}/<model>/...
  fit  CPU, one model an index: fit_xbx.py --linear-only --grid v5 --readout pooled (as the self-supervised runs' fits)
       -> ROOT/fits_xbx/<signal>; pooled_jc1.py -> ROOT/fits_jc1

Models: build_jc2bal_jobs.POOL_MODELS (17). The self-supervised runs take --parts jc1 only: their resonance fits are
build_xbx_jobs --ssl-tag's. Smoke: --models mtx-l188-s1.

    python3 scripts/build_meantoken_jobs.py --tag TAG x fit [--models mtx-l188-s1 ...] [--parts xbx jc1]
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import ssl_guards  # noqa: E402

OUT_DIR = ROOT_DIR / "experiments" / "EVAL" / "k8s" / "v2" / "meantoken"
ROOT = "/data/results/eval/v2_meantoken"
PARTS = ("xbx", "jc1")
BAD_NODE = "ucm-fiona01.ucmerced.edu"      # 2026-12-22: "no healthy devices", five pods lost


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT_DIR / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


XB = _load("build_xbx_jobs", "scripts/build_xbx_jobs.py")
JB = _load("build_jc2bal_jobs", "scripts/build_jc2bal_jobs.py")
LPJ = XB.LPJ
SPLITS_XBX = tuple(f"{s}/{p}" for s in XB.IHEP_SIGNALS for p in ("train", "val", "eval")) + ("qcd/eval",)
SPLITS_JC1 = ("train_N1000000", "val", "test")


def rows(names=()) -> list:
    """(model, run directory, arm, rung, classes, regression outputs): the 17 models, or these; a self-supervised run
    has no output layer (rung none, K 0)."""
    known = {m: (m, run, arm, XB.BX.v2_rung(arm), k, reg) for m, run, arm, k, reg, _c in XB.models()
             if m in JB.POOL_MODELS}
    known.update({m: (m, run, arm, "none", k, reg) for m, run, arm, k, reg, _c in XB.ssl_models()})
    bad = [m for m in names if m not in known]
    if bad:
        raise SystemExit(f"FATAL: {bad} are not nested, random or self-supervised runs")
    return [known[m] for m in (names or JB.POOL_MODELS)]


def _parts(names, parts) -> None:
    if "xbx" in parts and set(names) & set(JB.SSL_RUNS):
        raise SystemExit("FATAL: the self-supervised runs' resonance fits are build_xbx_jobs --ssl-tag's; use --parts jc1")


def _name(kind: str, names) -> str:
    return JB.flav_job(f"meantoken-{kind}", names) if names else f"meantoken-{kind}-raunav"


def _head(tag: str, ms: list, var) -> str:
    cases = "".join(f"  {i}) {var(m)};;\n" for i, m in enumerate(ms))
    return f"""set -euo pipefail
{JB._start(tag)}
IDX=${{JOB_COMPLETION_INDEX:?not a pod of an Indexed Job}}
case ${{IDX}} in
{cases}  *) echo "FATAL: no model for index ${{IDX}}"; exit 42;;
esac
USED=$(df --output=pcent /data | tail -1 | tr -dc 0-9)
[ "${{USED}}" -le 90 ] || {{ echo "FATAL: /data at ${{USED}}%"; exit 42; }}
"""


def x_spec(tag: str, parallelism: int, mem: str, names=(), parts=PARTS) -> tuple:
    _parts(names, parts)
    s = _head(tag, rows(names), lambda m: f"MODEL={m[0]}; RUN_DIR={XB.BX.V2_ROOT}/{m[1]}; ARM={m[2]}; RUNG={m[3]}; "
                                          f"K={m[4]}; REG={m[5]}")
    need = ["${RUN_DIR}/DONE"] + ([f"{XB.STAGE}/{p}/DONE" for g in XB.IHEP_SIGNALS for p in (f"pairs/{g}", f"{g}/eval")]
                                  + [f"{XB.STAGE}/qcd/eval/DONE"] if "xbx" in parts else [])
    s += "".join(f'[ -f {p} ] || {{ echo "FATAL: {p} absent"; exit 42; }}\n' for p in need)
    s += JB.GPU_CHECK + "\nT0=$(date +%s)\n"
    s += f"""finish () {{   # OUT NAME: the mean particle token is there
  [ -f $1/best70/pooled.npy ] || {{ echo "FATAL: $1 has no pooled.npy"; exit 42; }}
  echo "SET $2 DONE $(( $(date +%s) - T0 )) s"
}}
xbx () {{
  OUT={ROOT}/xbx/${{MODEL}}/$1; NAME=$1; shift
  [ -f ${{OUT}}/best70/manifest.json ] || python3 experiments/XBS/extract_xbx.py --arm ${{ARM}} --run-dir ${{RUN_DIR}} \\
    --rung ${{RUNG}} --num-classes ${{K}} --num-reg ${{REG}} --checkpoints best70 --data-config {XB.CFG} \\
    --observers jet_pt jet_eta jet_sdmass --data-test "$@" --out ${{OUT}} || exit 1
  finish ${{OUT}} xbx/${{NAME}}
}}
jc1 () {{
  OUT={ROOT}/jc1/${{MODEL}}/jc1/$1; NAME=$1; shift
  [ -f ${{OUT}}/best70/manifest.json ] || python3 experiments/EVAL/extract_v2.py --run-dir ${{RUN_DIR}} --rung ${{RUNG}} \\
    --num-classes ${{K}} --num-reg ${{REG}} --checkpoints best70 --data-config {LPJ.DATASETS["jc1"][1]} --max-jets 0 \\
    --observers jet_pt jet_eta jet_sdmass \\
    --feature-classes --prefix-features 2000000000 --head-prefix 0 --no-anomaly-rows --diag-stride 0 \\
    --data-test "$@" --out ${{OUT}} || exit 1
  finish ${{OUT}} jc1/${{NAME}}
}}
"""
    # one data worker leaves the card 35% busy: the independent parts of a model run side by side on it
    runs = []
    if "xbx" in parts:
        r = "".join(f"xbx {g}/train $(ls {XB.STAGE}/pairs/{g}/train_*.parquet | sort)\nxbx {g}/val {XB.STAGE}/pairs/{g}/val.parquet\n"
                    f"xbx {g}/eval $(ls {XB.STAGE}/{g}/eval/*.parquet | sort)\n" for g in XB.IHEP_SIGNALS)
        runs.append(r + f"xbx qcd/eval $(ls {XB.STAGE}/qcd/eval/*.parquet | sort)\n")
    if "jc1" in parts:
        s += "\n".join(l.strip() for l in LPJ.LIST_TEST1.format(classes=LPJ.BF.JC1_CLASSES).splitlines()) + "\n"
        runs += [f"jc1 train_N1000000 {LPJ.JC1}/train_N1000000_s1.parquet\njc1 val {LPJ.JC1}/val.parquet\n",
                 "jc1 test ${TEST1}\n"]
    s += "".join(f"{{\n{r}}} & P{i}=$!\n" for i, r in enumerate(runs)) + "".join(f"wait ${{P{i}}}\n" for i in range(len(runs)))
    s += """echo "PEAK_BYTES $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo unknown)"
echo "MEANTOKEN X ${MODEL} COMPLETE $(( $(date +%s) - T0 )) s"
"""
    name, ms = _name("x", names), rows(names)
    return name, JB._one_retry(JB._indexed(name, s, len(ms), parallelism, True, mem, "4",
                                           "mean particle token on the resonance and JetClass splits (user 2026-12-21)")
                               ).replace("scripts/build_jc2bal_jobs.py", "scripts/build_meantoken_jobs.py").replace(
        '"node-2-3.sdsc.optiputer.net"]', f'"node-2-3.sdsc.optiputer.net", "{BAD_NODE}"]')


# a self-supervised run has no class-token fit of its own: its JetClass labels must be the 188-class run's
SSL_CHECK = "'--no-class-check --labels-of mtx-l188-s1'"


def fit_spec(tag: str, parallelism: int, mem: str, names=(), parts=PARTS) -> tuple:
    _parts(names, parts)
    s = _head(tag, rows(names), lambda m: f"MODEL={m[0]}; CHECK={SSL_CHECK if m[0] in JB.SSL_RUNS else ''}")
    splits = ([f"xbx/${{MODEL}}/{p}" for p in SPLITS_XBX] if "xbx" in parts else []) + \
             ([f"jc1/${{MODEL}}/jc1/{p}" for p in SPLITS_JC1] if "jc1" in parts else [])
    s += "".join(f'[ -f {ROOT}/{p}/best70/pooled.npy ] && [ -f {ROOT}/{p}/best70/manifest.json ] || '
                 f'{{ echo "FATAL: {p} not extracted"; exit 42; }}\n' for p in splits)
    if "xbx" in parts:
        s += "".join(f"[ -f {ROOT}/fits_xbx/{g}/${{MODEL}}.json ] || python3 experiments/XBS/fit_xbx.py model --root {ROOT}/xbx "
                     f"--model ${{MODEL}} --signals {g} --checkpoint best70 {XB.window_arg(XB.MX)} --mx {XB.MX:g} "
                     f"--linear-only --grid v5 --readout pooled --out {ROOT}/fits_xbx/{g} || exit 1\n" for g in XB.IHEP_SIGNALS)
    if "jc1" in parts:
        s += (f"python3 experiments/EVAL/pooled_jc1.py --model ${{MODEL}} ${{CHECK}} --root {ROOT}/jc1 "
              f"--out {ROOT}/fits_jc1 --probs-out {ROOT}/fits_jc1_probs || exit 1\n")
    s += 'echo "PEAK_BYTES $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo unknown)"\necho "MEANTOKEN FIT ${MODEL} COMPLETE"\n'
    name, ms = _name("fit", names), rows(names)
    return name, JB._one_retry(JB._indexed(name, s, len(ms), parallelism, False, mem, "8",
                                           "linear probes on the mean particle token (user 2026-12-21). CPU")
                               ).replace("scripts/build_jc2bal_jobs.py", "scripts/build_meantoken_jobs.py")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parallelism", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--mem", default="48Gi")
    ap.add_argument("kinds", nargs="+", choices=("x", "fit"))
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kind in a.kinds:
        name, text = {"x": x_spec, "fit": fit_spec}[kind](a.tag, a.parallelism, a.mem, tuple(a.models), tuple(a.parts))
        ssl_guards.check(a.tag, text)
        p = OUT_DIR / f"job-{name}.yaml"
        p.write_text(text)
        print(p.relative_to(ROOT_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())

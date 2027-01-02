#!/usr/bin/env python3
"""Copy the results of the runs with generator matching from /data into a branch's experiments/FIGS/data/v2 and update index.json.
Reads through the copy pod; writes only in the worktree given; commits nothing. gen_third.py of the paper shows a readout only when
all three runs of a model have it, so a partial pull prints nothing new.

    python3 scripts/ops/pull_gen.py .claude/worktrees/paper-tasks r16q1gen-s1 [...] [--check]     # the files of these runs
    python3 scripts/ops/pull_gen.py .claude/worktrees/paper-tasks all [--check]                   # all six, with the common files

Takes everything asked for or nothing (--check: list what is missing)."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

RUNS = [f"{a}gen-s{k}" for a in ("l188", "r16q1") for k in (1, 2, 3)]
EVAL, CURVES, XBX = "/data/results/eval", "/data/results/ft_v2/curves_v2", "/data/results/eval/xbx_v3"
LARGE, SETS = f"{EVAL}/large_pairs", {"l188gcont": "188m", "r16q1gcont": "17m"}


def want(run: str) -> dict:
    """{file of the paper: file on /data} of one run's matching branch."""
    m = f"mtx-{run.replace('gen-', 'gcont-')}"
    return {f"attn/{m}.json": f"{EVAL}/v2_attn/{m}/metrics.json",
            f"linprobe/fits_v5/{m}.json": f"{EVAL}/v2_linprobe_bal/fits_v5/{m}.json",
            f"linprobe/fits_v5_mlp/{m}.json": f"{EVAL}/v2_linprobe_bal/fits_v5_mlp/{m}.json",
            f"linprobe/pooled/{m}.json": f"{EVAL}/v2_pooled_bal/fits/{m}.json",
            f"meantoken/jc1/{m}.json": f"{EVAL}/v2_meantoken/fits_jc1/{m}.json",
            f"meantoken/jc1_class/{m}.json": f"{EVAL}/v2_meantoken/fits_jc1_class/{m}.json",
            f"mass_meantoken/{m}.json": f"{EVAL}/atlas_res_meantoken/{m}.json",
            **{f"xbx_v3/{t}/{s}/{m}.json": f"{XBX}/fits/{t}/{s}/{m}.json" for t in ("class", "pooled") for s in ("xbb", "xbs")},
            **{f"bb_angle/{t}/{m}.json": f"{XBX}/bb_angle/{t}/{m}.json" for t in ("class", "pooled")},
            **{f"curves_v2/{f}/{m}.json": f"{CURVES}/{f}/{m}.json" for f in ("pairs188_attn", "pairs188_ft_rwc")}}


def common() -> dict:
    """The files of all six runs together (build_gen_eval_jobs.py --run all)."""
    return {"budget/gen_metrics.json": "/data/results/ft_v2/gen_metrics.json", "large_pairs/rejection_gen.json": f"{LARGE}/rejection_gen.json",
            **{f"curves_v2/{f}/mtx-{r.replace('gen-', 'gcont-')}.json": f"{LARGE}/curves_gen/{f}/mtx-{r.replace('gen-', 'gcont-')}.json"
               for f in ("large_linear", "large_attentive", "large_ft") for r in RUNS}}


def renamed(text: str) -> str:
    """rejection_gen.json with the paper's names of the two sets, also in the ratios."""
    doc = json.loads(text)
    name = lambda k: "/".join(SETS.get(p, p) for p in k.split("/"))
    for tests in doc.values():
        for rates in tests.values() if isinstance(tests, dict) else ():
            for x in rates.values() if isinstance(rates, dict) else ():
                if isinstance(x, dict) and "sets" in x:
                    x["sets"], x["ratios"] = ({name(k): v for k, v in x[w].items()} for w in ("sets", "ratios"))
    return json.dumps(doc, indent=1) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=pathlib.Path)
    ap.add_argument("runs", nargs="+", choices=(*RUNS, "all"))
    ap.add_argument("--check", action="store_true", help="list what is missing, copy nothing")
    a = ap.parse_args()
    runs = RUNS if "all" in a.runs else a.runs
    files = {k: v for r in runs for k, v in want(r).items()} | (common() if "all" in a.runs else {})
    data = a.tree / "experiments/FIGS/data/v2"
    pull = (a.tree / "experiments/FIGS/pull_mlst_data.py").read_text().split('\nif __name__ == "__main__":')[0]
    kubectl = [sys.executable, str(pathlib.Path(__file__).with_name("bounded_kubectl.py"))]
    pods = subprocess.run([*kubectl, "60", "get", "pods", "-n", "cms-ml", "-o", "name", "--field-selector", "status.phase=Running"],
                          capture_output=True, text=True, check=True).stdout
    pod = next(p for p in pods.split() if p.startswith("pod/pull-host-raunav-"))
    remote = pull + f"""
WANT, RUNS, CHECK = {files!r}, {[f"mtx-{r}" for r in runs]!r}, {a.check!r}
lack = [s for s in WANT.values() if not pathlib.Path(s).exists()] + [f"{{m}}/DONE" for m in RUNS if not (MTX / m / "DONE").exists()]
out = {{}}
if not lack and not CHECK:
    out = {{k: pathlib.Path(s).read_text() for k, s in WANT.items()}}
    out.update({{f"compute/{{m}}.json": json.dumps(compute(MTX / m), indent=1) + "\\n" for m in RUNS}})
print(json.dumps({{"missing": lack, "files": out}}))
"""
    got = json.loads(subprocess.run([*kubectl, "600", "exec", "-i", "-n", "cms-ml", pod, "--", "python3", "-"], input=remote,
                                    stdout=subprocess.PIPE, check=True, text=True).stdout)
    n = len(files) + len(runs)
    print(n - len(got["missing"]), "of", n, "products on /data; missing:")
    print("\n".join("  " + s for s in got["missing"]) or "  none")
    if a.check or got["missing"]:
        return 0 if a.check else 1
    index = json.loads((data / "index.json").read_text())
    for k, s in got["files"].items():
        s = renamed(s) if k == "large_pairs/rejection_gen.json" else s
        json.loads(s)
        p = data / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s)
        index[k] = hashlib.sha256(s.encode()).hexdigest()
    (data / "index.json").write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
    print(len(got["files"]), "files written; index.json", len(index), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

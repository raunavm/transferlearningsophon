#!/usr/bin/env python3
"""Run test files as cluster jobs, one job per part, each with its row in experiments/RUNS.csv.

    python3 scripts/ops/run_tests.py WORKTREE LABEL REASON [--parts 1,2,s1] [--split 8 | FILE ...]

WORKTREE's HEAD must be pushed. --split N: the whole suite (tests/, src/stats/tests/) in N parts, kept the same from
commit to commit by scripts/ops/test_parts.json; a file not listed there goes to the shortest part. SLOW runs apart, as parts s1 to s4. Job names:
mtx2-tests-<LABEL><part>-<commit7>-raunav. Results: scripts/ops/test_results.sh."""
import argparse
import ast
import csv
import datetime
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parents[2]
SLOW = "tests/test_pretrain_v2.py"      # hours of small training runs: split by test into parts s1 to s4
PARTS, LEDGER = HERE / "scripts/ops/test_parts.json", HERE / "experiments/RUNS.csv"


def sh(*a, cwd):
    return subprocess.run(a, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def split(tree, n):
    parts = json.loads(PARTS.read_text()) if PARTS.exists() else [[] for _ in range(n)]
    files = [str(p.relative_to(tree)) for d in ("tests", "src/stats/tests") for p in sorted((tree / d).glob("test_*.py"))]
    parts = [[f for f in p if f in files] for p in parts]
    for f in files:
        if not any(f in p for p in parts):
            min(parts, key=len).append(f)
    assert sorted(sum(parts, [])) == sorted(files)
    return parts


def shards(tree, n):
    """The tests of SLOW in n parts of about equal numbers of training runs, each test in exactly one part."""
    text = (tree / SLOW).read_text()
    cost = {}
    for f in ast.parse(text).body:
        if isinstance(f, ast.FunctionDef) and f.name.startswith("test_"):
            runs = ast.get_source_segment(text, f).count("pv.main(")
            cost[f.name] = 0.01 + runs * (3 if f.decorator_list else 1)
    out = [[] for _ in range(n)]
    for name in sorted(cost, key=cost.get, reverse=True):
        min(out, key=lambda p: sum(cost[t] for t in p)).append(name)
    assert sorted(sum(out, [])) == sorted(cost) and len(re.findall(r"^def test_", text, re.M)) == len(cost)
    return [[f"{SLOW}::{t}" for t in p] for p in out]


ap = argparse.ArgumentParser()
ap.add_argument("tree", type=pathlib.Path)
ap.add_argument("label")
ap.add_argument("reason")
ap.add_argument("files", nargs="*")
ap.add_argument("--split", type=int)
ap.add_argument("--parts", default="")
ap.add_argument("--list", action="store_true", help="print the parts, start nothing")
a = ap.parse_args()
if bool(a.files) == bool(a.split):
    raise SystemExit("FATAL: name test files, or pass --split N for the whole suite")
tree = a.tree.resolve()
commit = sh("git", "rev-parse", "HEAD", cwd=tree)
if not sh("git", "branch", "-r", "--contains", commit, cwd=tree):
    raise SystemExit("FATAL: HEAD is not pushed")
if a.files:
    jobs = {a.label: a.files}
else:
    jobs = {str(i): [f for f in p if f != SLOW] for i, p in enumerate(split(tree, a.split), 1)}
    jobs |= {f"s{i}": p for i, p in enumerate(shards(tree, 4), 1)}
    jobs = {a.label + k: p for k, p in jobs.items() if not a.parts or k in a.parts.split(",")}
if a.list:
    print(*(f"{k}: {len(p)} {' '.join(p)[:300]}" for k, p in jobs.items()), sep="\n")
    raise SystemExit
pods = [ln for ln in sh("kubectl", "--request-timeout=40s", "get", "pods", "-n", "cms-ml", cwd=tree).splitlines()
        if "raunav" in ln and re.search(r"Running|Pending|Terminating|ContainerCreating", ln)]
if len(pods) + len(jobs) > 40:
    raise SystemExit(f"FATAL: {len(pods)} pods and {len(jobs)} jobs: over 40")
for label, files in jobs.items():
    sh("python3", "scripts/build_test_job.py", "--commit", commit, "--label", label, "--storage-line", "90", *files, cwd=tree)
    spec, = (tree / "experiments/MTX/k8s/v2/tests").glob(f"job-mtx2-tests-{label}-{commit[:7]}-raunav.yaml")
    t = spec.read_text().replace("32Gi", "16Gi").replace('cpu: "8"', 'cpu: "4"')
    spec.write_text(t)
    print(sh("kubectl", "apply", "-f", str(spec), cwd=tree))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    with LEDGER.open("a") as f:
        csv.writer(f, lineterminator="\n").writerow([re.search(r"name: (mtx2-tests\S+)", t)[1], now, "running", a.reason,
                                                     str(spec.relative_to(tree))])

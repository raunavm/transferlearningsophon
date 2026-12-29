#!/usr/bin/env python3
"""Copy every product of the third flavor-boundary runs from /data into a branch's experiments/FIGS/data/v2 and update
index.json. Reads through the pull pod; writes only in the worktree given; commits nothing.

    python3 scripts/ops/pull_flavor_third.py .claude/worktrees/ssl-story [--check]

Takes all of them or none: a missing product stops it before anything is written (--check: list what is missing). Stops too
when a rejection of the sets that gain no run differs from the one in the paper."""
import argparse
import hashlib
import json
import pathlib
import subprocess

RUNS = ("mtx-flavf0-s3", "mtx-flavf1r-s3", "mtx-flavf1-s3")
PAIRS = ("bb_vs_cc", "bc_vs_bq_cs", "bbqq_vs_ccqq", "gg_vs_qq", "qcd_bb_vs_cc", "qcd_b_vs_light", "qcd_c_vs_light")
EVAL, CURVES = "/data/results/eval", "/data/results/ft_v2/curves_v2"
LARGE = f"{EVAL}/large_pairs"
WANT = {"large_pairs/rejection.json": f"{LARGE}/rejection_flavor3.json",
        "checks/eff_test_spread.json": f"{EVAL}/eff_test_spread_flavor3.json",
        "ckpt_identity/identity_flavor3.json": f"{EVAL}/v2_ckpt_identity/identity_flavor3.json"}
for m in RUNS:
    WANT[f"linprobe/fits_v5/{m}.json"] = f"{EVAL}/v2_linprobe_bal/fits_v5/{m}.json"
    WANT[f"attn/{m}.json"] = f"{EVAL}/v2_attn/{m}/metrics.json"
    for p in PAIRS:
        WANT[f"e38/rej90_flav_{p}_{m[4:]}.json"] = f"{EVAL}/e38/rej90_flav_{p}_{m[4:]}.json"
    for f in ("pairs_v5", "pairs188_attn", "pairs188_ft_rwc"):
        WANT[f"curves_v2/{f}/{m}.json"] = f"{CURVES}/{f}/{m}.json"
    for f in ("large_linear", "large_attentive", "large_ft"):
        WANT[f"curves_v2/{f}/{m}.json"] = f"{LARGE}/curves_flavor3/{f}/{m}.json"

ap = argparse.ArgumentParser()
ap.add_argument("tree", type=pathlib.Path)
ap.add_argument("--check", action="store_true", help="list what is missing, copy nothing")
a = ap.parse_args()
data = a.tree / "experiments/FIGS/data/v2"
pull = (a.tree / "experiments/FIGS/pull_mlst_data.py").read_text().split('\nif __name__ == "__main__":')[0]
pod = subprocess.run(["kubectl", "get", "pods", "-n", "cms-ml", "-o", "name", "--field-selector", "status.phase=Running"],
                     capture_output=True, text=True, check=True).stdout
pod = next(p for p in pod.split() if p.startswith("pod/pull-host-raunav-"))
# the epoch records of the finished runs, and the fine-tuning attempts, come from pull_mlst_data's own functions
remote = pull + f"""
WANT, RUNS, CHECK = {WANT!r}, {RUNS!r}, {a.check!r}
lack = [s for s in WANT.values() if not pathlib.Path(s).exists()] + [f"{{m}}/DONE" for m in RUNS if not (MTX / m / "DONE").exists()]
out = {{}}
if not lack and not CHECK:
    out = {{k: pathlib.Path(s).read_text() for k, s in WANT.items()}}
    out.update({{f"compute/{{m}}.json": json.dumps(compute(MTX / m), indent=1) + "\\n" for m in RUNS}})
    att = ft_attempts()
    cells = {{k: v for k, v in att["cells"].items() if not SSL_CELL.match(k)}}
    out["budget/ft_attempts.json"] = json.dumps({{**att, "cells": cells}}, indent=1, sort_keys=True) + "\\n"
print(json.dumps({{"missing": lack, "files": out}}))
"""
got = json.loads(subprocess.run(["kubectl", "exec", "-i", "-n", "cms-ml", pod, "--", "python3", "-"], input=remote,
                                capture_output=True, check=True, text=True).stdout)
print(len(WANT) + len(RUNS) - len(got["missing"]), "of", len(WANT) + len(RUNS), "products on /data; missing:")
print("\n".join("  " + s for s in got["missing"]) or "  none")
if a.check or got["missing"]:
    raise SystemExit(0 if a.check else 1)
files = got["files"]
for k, s in files.items():
    json.loads(s)
old, new = (json.loads(s) for s in ((data / "large_pairs/rejection.json").read_text(), files["large_pairs/rejection.json"]))
for pair in ("bb_vs_cc", "qcd_b_vs_light"):
    for ro in old[pair]:
        for e in old[pair][ro]:
            for k, v in old[pair][ro][e]["sets"].items():
                w = new[pair][ro][e]["sets"][k]
                same = abs(w["mean"] - v["mean"]) <= 1e-6 * v["mean"] and w["passing"] == v["passing"]
                if not same and "flav" not in k.lower():
                    raise SystemExit(f"FATAL: {pair} {ro} {e} {k}: {w['mean']} now, {v['mean']} in the paper")
                if not same and e == "0.9":
                    print(f"  {pair} {ro} {k}: {v['mean']:.0f} +- {v['sd']:.0f} -> {w['mean']:.0f} +- {w['sd']:.0f}")
was = json.loads((data / "budget/ft_attempts.json").read_text())["cells"]
now = json.loads(files["budget/ft_attempts.json"])["cells"]
print("fine-tuning cells added:", sorted(set(now) - set(was)), "gone:", sorted(set(was) - set(now)),
      "changed:", sorted(k for k in set(was) & set(now) if was[k] != now[k]))
index = json.loads((data / "index.json").read_text())
for k, s in files.items():
    p = data / k
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(s.encode())
    index[k] = hashlib.sha256(s.encode()).hexdigest()
(data / "index.json").write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
print(len(files), "files written; index.json", len(index), "files")

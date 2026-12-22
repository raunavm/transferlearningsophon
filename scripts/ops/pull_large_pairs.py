#!/usr/bin/env python3
"""Copy the rejections and curves of the large pair samples from /data into a branch's experiments/FIGS/data/v2 and update
index.json. Reads through the pull pod; writes only in the worktree given; commits nothing.

    python3 scripts/ops/pull_large_pairs.py .claude/worktrees/ssl-story [--ratio-only]

Stops when an input is missing, when the sets the paper already uses changed, and prints the 188/17 ratio against the number
of labeled jets (user, 22 Dec: if it heads towards 1 with more jets, tell the user before the PDF goes out)."""
import argparse
import hashlib
import io
import json
import pathlib
import subprocess
import tarfile

ap = argparse.ArgumentParser()
ap.add_argument("tree", type=pathlib.Path)
ap.add_argument("--ratio-only", action="store_true", help="print the ratio, copy nothing")
a = ap.parse_args()
data = a.tree / "experiments/FIGS/data/v2"
SRC = {"large_pairs/rejection.json": "/data/results/eval/large_pairs/rejection_more.json",
       "large_pairs/sizes.json": "/data/results/eval/large_pairs_sizes/rejection.json"}
CURVES = "/data/results/ft_v2/curves_v2"
pod = subprocess.run(["kubectl", "get", "pods", "-n", "cms-ml", "-o", "name", "--field-selector", "status.phase=Running"],
                     capture_output=True, text=True, check=True).stdout
pod = next(p for p in pod.split() if p.startswith("pod/pull-host-raunav-"))


def ex(*cmd, text=False):
    return subprocess.run(["kubectl", "exec", "-n", "cms-ml", pod, "--", *cmd], capture_output=True, check=True, text=text).stdout


sizes = json.loads(ex("cat", SRC["large_pairs/sizes.json"]))
old = json.loads((data / "large_pairs/rejection.json").read_text())
rows = [(n, sizes["bb_vs_cc"]["fine-tuned"]["0.9"]) for n in (10_000, 100_000)]
for n, d in rows:
    r = d["ratios"][f"188_N{n}/17_N{n}"]
    s = {k: d["sets"][f"{k}_N{n}"] for k in ("188", "43", "17")}
    print(f"N={n:>7,}  188/17 = {r['ratio']:.2f} +- {(r['sd_of_means'] ** 2 + r['test'] ** 2) ** .5:.2f}   "
          + "  ".join(f"{k}: {v['mean']:.0f} +- {v['sd']:.0f}" for k, v in s.items()))
r = old["bb_vs_cc"]["fine-tuned"]["0.9"]["ratios"]["188/17"]
print(f"N=958,933  188/17 = {r['ratio']:.2f} +- {(r['sd_of_means'] ** 2 + r['test'] ** 2) ** .5:.2f}")
if a.ratio_only:
    raise SystemExit(0)
new = json.loads(ex("cat", SRC["large_pairs/rejection.json"]))
for pair in ("bb_vs_cc", "qcd_b_vs_light"):
    for ro in old[pair]:
        for e in old[pair][ro]:
            for k, v in old[pair][ro][e]["sets"].items():
                w = new[pair][ro][e]["sets"][k]
                if abs(w["mean"] - v["mean"]) > 1e-6 * v["mean"] or w["passing"] != v["passing"]:
                    raise SystemExit(f"FATAL: {pair} {ro} {e} {k}: {w['mean']} now, {v['mean']} in the paper")
fams = ("large_linear", "large_attentive", "large_ft")
for f in fams:
    ex("test", "-e", f"{CURVES}/{f}/DONE")
(data / "large_pairs/rejection.json").write_bytes(ex("cat", SRC["large_pairs/rejection.json"]))
(data / "large_pairs/sizes.json").write_bytes(ex("cat", SRC["large_pairs/sizes.json"]))
with tarfile.open(fileobj=io.BytesIO(ex("tar", "cf", "-", "-C", CURVES, *fams))) as t:
    names = [m for m in t.getmembers() if m.isfile() and pathlib.Path(m.name).parts[0] in fams and len(pathlib.Path(m.name).parts) == 2
             and (m.name.endswith(".json") or m.name.endswith("/DONE"))]
    for m in names:
        p = data / "curves_v2" / m.name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(t.extractfile(m).read())
index = json.loads((data / "index.json").read_text())
for p in [data / "large_pairs/rejection.json", data / "large_pairs/sizes.json",
          *(q for f in fams for q in sorted((data / "curves_v2" / f).glob("*.json")))]:
    index[str(p.relative_to(data))] = hashlib.sha256(p.read_bytes()).hexdigest()
(data / "index.json").write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
print(len(names), "curve files; index.json", len(index), "files")

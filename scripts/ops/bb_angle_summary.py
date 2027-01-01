#!/usr/bin/env python3
"""The opening-angle test of every network (experiments/XBS/bb_angle.py fit) in one file for the paper:
experiments/FIGS/data/v2/bb_angle/summary.json. Reads <folder>/{pooled,class}/<network>.json and .correct.npy.

    python3 scripts/ops/bb_angle_summary.py FOLDER [OUT]

Per readout: accuracy and share within one bin of each run, and for each pair of models the test sample's SD of the
difference between their means over runs, paired jet by jet on the same test jets."""
import itertools
import json
import pathlib
import re
import sys

import numpy as np

SETS = {"188": "mtx-l188-s", "162": "mtx-l162-s", "43": "mtx-r42q1-s", "17": "mtx-r16q1-s", "random": "mtx-rand2p", "ssl": "mtx-mpmcfm-s",
        "188m": "mtx-l188gcont-s", "17m": "mtx-r16q1gcont-s", "untrained": "init-s", "162mass": "mtx-l162mass-s", "17mass": "mtx-r16q1mass-s",
        "flavf0": "mtx-flavf0-s", "flavf1": "mtx-flavf1-s", "flavf1r": "mtx-flavf1r-s", "kinematics": "kinematics"}


def distance(confusion: list) -> tuple[float, float]:
    """Mean and SD over the test jets of the distance between the predicted and the correct interval, in intervals."""
    n = np.array(confusion, float)
    d = abs(np.subtract(*np.indices(n.shape)))
    m = (n * d).sum() / n.sum()
    return float(m), float(((n * (d - m) ** 2).sum() / n.sum()) ** 0.5)


src = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parents[2] / "experiments/FIGS/data/v2/bb_angle/summary.json")
doc, sha = {"script": "experiments/XBS/bb_angle.py", "bins": 10}, set()
for readout in ("pooled", "class"):
    runs, right = {}, {}
    for name, stem in SETS.items():
        fs = [f for f in sorted((src / readout).glob("*.json")) if re.fullmatch(re.escape(stem) + r"[\d\-s]*", f.stem)]
        if not fs:
            continue
        ds = [json.loads(f.read_text()) for f in fs]
        if name == "untrained" and {d["checkpoint"] for d in ds} != {"init_bn"}:
            raise SystemExit(f"FATAL: {readout} {name}: not the networks with recomputed running averages")
        sha |= {d["labels_sha256"] for d in ds}
        runs[name] = {"models": [f.stem for f in fs], "accuracy": [d["accuracy"] for d in ds], "within_one_bin": [d["within_one_bin"] for d in ds],
                      "distance": [distance(d["confusion"])[0] for d in ds], "distance_sd": [distance(d["confusion"])[1] for d in ds]}
        right[name] = np.mean([np.load(f.parent / f"{f.stem}.correct.npy").astype(float) for f in fs], axis=0)
        if abs(right[name].mean() - np.mean(runs[name]["accuracy"])) > 1e-9:
            raise SystemExit(f"FATAL: {readout} {name}: the jets' record does not give the accuracy")
    doc[readout] = {"sets": runs, "test_difference": {f"{a}/{b}": float((right[a] - right[b]).std(ddof=1) / right[a].size ** 0.5)
                                                      for a, b in itertools.combinations(runs, 2)}, "n_test": int(next(iter(right.values())).size)}
if len(sha) != 1:
    raise SystemExit(f"FATAL: {len(sha)} different sets of test jets")
doc["labels_sha256"] = sha.pop()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc, indent=1) + "\n")
for readout in ("pooled", "class"):
    for k, v in doc[readout]["sets"].items():
        a = 100 * np.array(v["accuracy"])
        print(readout, k, len(a), f"{a.mean():.2f} +- {a.std(ddof=1) if len(a) > 1 else 0:.2f}  within one bin {100 * np.mean(v['within_one_bin']):.1f}")

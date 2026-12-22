#!/usr/bin/env python3
"""Rejection against signal efficiency on the large pair samples (large_pair_scores.py), one file per network and readout
in the format of roc_points.py, so that figure 3 draws them as the other curves.

    python3 experiments/EVAL/large_pair_curves.py --scores /data/results/eval/large_pairs --out /data/results/ft_v2/curves_v2

Writes <out>/large_{linear,attentive,ft}/<network>.json for every scored network, and DONE in each folder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
PAIRS = ("bb_vs_cc", "qcd_b_vs_light")
FAMILIES = {"linear": ("large_linear", "frozen"), "attentive": ("large_attentive", "frozen"), "fine-tuned": ("large_ft", "ft")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("roc_points", REPO / "experiments/FT/roc_points.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    names, sides = rp.native_names(), rp.pair_sides188()
    for readout, (fam, kind) in FAMILIES.items():
        d = a.out / fam
        d.mkdir(parents=True, exist_ok=True)
        for doc in sorted(a.scores.glob(f"{kind}__*.json")):
            model, meta, curves = doc.stem.split("__")[1], json.loads(doc.read_text()), {}
            for pair in PAIRS:
                f = a.scores / f"{kind}__{model}__{pair}.npz"
                with np.load(f) as z:
                    if readout not in z:              # the self-supervised runs have no linear probe
                        break
                    side, s = z["side"].astype(np.int64), z[readout].astype(np.float64)
                if not np.isfinite(s).all():
                    raise SystemExit(f"FATAL: {f}: a score is not finite")
                curves[pair] = rp.curve(side, s, [names[c] for c in sides[pair][0]], [names[c] for c in sides[pair][1]],
                                        rp.DISCR["pairs188"], None, f)
            if not curves:
                continue
            out = rp.curve_doc(fam, model, f"{readout}, large pair samples", meta["checkpoint"], None, curves)
            out["script"] = "experiments/EVAL/large_pair_curves.py"
            t = d / f"{model}.json.tmp"
            t.write_text(json.dumps(out))
            os.replace(t, d / f"{model}.json")
            print(fam, model, {p: round(c["eps_s_at_eps_b_0.01"], 4) for p, c in curves.items()}, flush=True)
        (d / "DONE").touch()
    print("LARGE PAIR CURVES COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

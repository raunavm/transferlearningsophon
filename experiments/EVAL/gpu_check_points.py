#!/usr/bin/env python3
"""The numbers of the two checks of ledger 2026-12-22 ~08:44 UTC, by the code of the stored full-size values
(experiments/FT/roc_points.py: attn_logits188, pair188_curves): 188-class accuracy, X->bb efficiency at 1% X->cc and
X->cc rejection at 90% X->bb, on the class-balanced JetClass-II test jets.

  attn-small  every finished N<N>/<model> of attentive_small.py; per label set mean +- SD (ddof 1) over its runs, with the
              stored full-size point (curves_v2/pairs188_attn, v2_attn) and the linear probe's accuracy at the same size
              (fits_v5; its pair scores are stored at full size only)
  fresh-cls-small  the same control at 1,000 and 10,000 jets (fresh_cls_small_cells): test accuracies alone
  fresh-cls   the two cells of build_ft_budget_jobs.fresh_cls_cells against the stored cell of the same run
              (curves_v2/pairs188_ft_rwc, fixed_metrics.json)

Before anything is written the stored full-size point of one model is computed again and must come out the same. CPU.

    python3 experiments/EVAL/gpu_check_points.py attn-small --out /data/results/eval/v2_attn_small/points.json
    python3 experiments/EVAL/gpu_check_points.py fresh-cls --out /data/results/ft_v2/fresh_cls/points.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
SMALL_ROOT = pathlib.Path("/data/results/eval/v2_attn_small")
SETS = {"188": "mtx-l188-s", "17": "mtx-r16q1-s", "untrained": "initbn-s", "43": "mtx-r42q1-s"}
SIZES, FULL = (1_000, 10_000, 100_000), 1_000_000
KEYS = ("accuracy", "bb_eff_at_1pct_cc", "cc_rejection_at_90pct_bb")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RP = _load("roc_points", "experiments/FT/roc_points.py")


def point(curve: dict, grid, accuracy: float) -> dict:
    """The three numbers of one model from its X->bb vs X->cc curve (roc_points.curve)."""
    i = list(grid).index(0.9)
    return {"accuracy": accuracy, "bb_eff_at_1pct_cc": curve["eps_s_at_eps_b_0.01"],
            "cc_rejection_at_90pct_bb": curve["rejection"][i], "cc_passing_at_90pct_bb": curve["n_bkg_pass"][i],
            "n_cc": curve["n_background"]}


def from_logits(z, y, src, accuracy: float) -> dict:
    return point(RP.pair188_curves(z, y, None, src)["bb_vs_cc"], RP.EPS_GRID, accuracy)


def stored(family: str, model: str, accuracy: float) -> dict:
    d = json.loads((RP.OUT_ROOT / family / f"{model}.json").read_text())
    return point(d["curves"]["bb_vs_cc"], d["eps_grid"], accuracy)


def small_point(root: pathlib.Path, n: int, model: str) -> dict:
    RP.ATTN_ROOT = root / f"N{n}"
    m = json.loads((RP.ATTN_ROOT / model / "metrics.json").read_text())
    z, y, src = RP.attn_logits188(model)
    return from_logits(z, y, src, m["test_accuracy"])


def same(a: dict, b: dict, what: str) -> None:
    if a.keys() != b.keys() or any((a[k] is None) != (b[k] is None) or (a[k] is not None and abs(a[k] - b[k]) > 1e-9 * abs(b[k]))
                                   for k in a):
        raise SystemExit(f"FATAL: {what}: recomputed {a}, stored {b}")


def summary(runs: dict) -> dict:
    """{key: [mean, SD (ddof 1) or None]} over runs; a rejection with no background passing (None) leaves its key out."""
    out = {}
    for k in KEYS:
        v = [r.get(k) for r in runs.values()]
        if None not in v:
            out[k] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None]
    if all("cc_passing_at_90pct_bb" in r for r in runs.values()):
        out["cc_passing_at_90pct_bb_summed"] = sum(r["cc_passing_at_90pct_bb"] for r in runs.values())
    return out


def attn_small() -> dict:
    full_root = RP.ATTN_ROOT
    full_acc = lambda m: json.loads((full_root / m / "metrics.json").read_text())["test_accuracy"]    # noqa: E731
    z, y, src = RP.attn_logits188("mtx-r16q1-s1")
    same(from_logits(z, y, src, full_acc("mtx-r16q1-s1")), stored("pairs188_attn", "mtx-r16q1-s1", full_acc("mtx-r16q1-s1")),
         "mtx-r16q1-s1 at full size")
    out, missing = {}, []
    for name, stem in SETS.items():
        models = [f"{stem}{k}" for k in (1, 2, 3)]
        row = {}
        for n in SIZES:
            have = [m for m in models if (SMALL_ROOT / f"N{n}" / m / "metrics.json").exists()]
            missing += [f"N{n}/{m}" for m in models if m not in have]
            if have:
                row[str(n)] = {m: small_point(SMALL_ROOT, n, m) for m in have}
        if not row:
            continue
        row[str(FULL)] = {m: stored("pairs188_attn", m, full_acc(m)) for m in models}
        lin = {}
        for n in (*SIZES, FULL):
            for m in models:
                f, ck = (RP.PROBE_BAL / "fits_v5" / f"{m.replace('initbn-', 'init-')}.json",
                         "init_bn" if m.startswith("initbn-") else "best70")
                cells = json.loads(f.read_text())["cells"]
                if ck in cells and str(n) in cells[ck].get("jc2bal", {}):
                    lin.setdefault(str(n), {})[m] = {"accuracy": cells[ck]["jc2bal"][str(n)]["accuracy"]}
        out[name] = {"attentive": {n: {"runs": r, "mean_sd": summary(r)} for n, r in row.items()},
                     "linear_probe": {n: {"runs": r, "mean_sd": summary(r)} for n, r in lin.items()}}
    return {"sets": out, "missing": missing}


def fresh_cls() -> dict:
    b = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
    paper, y_ref = b.paper_cells("jc2b", FULL), np.load(RP.PROBE_BAL / "mtx-l188-s1/jc2bal/test/best70/label188.npy")
    out = {}
    for c in b.fresh_cls_cells():
        model, vals = f"mtx-{c['init']}", {}
        for key, cell in (("stored", pathlib.Path(paper[f"mtx-{c['init']}"])), ("fresh", pathlib.Path(c["out"]))):
            if not (cell / "DONE").exists():
                raise SystemExit(f"FATAL: {cell} not finished")
            z, y = (np.load(cell / "features" / f"{f}.npy") for f in ("logits", "label188"))
            if not np.array_equal(y, y_ref):
                raise SystemExit(f"FATAL: {cell}: not the balanced test jets of the probes")
            vals[key] = from_logits(z, y.astype(np.int64), cell / "features" / "logits.npy", float(np.mean(z.argmax(1) == y)))
        rel = re.search(r"(leg_[^/]+/.+)$", paper[model]).group(1)
        same(vals["stored"], stored("pairs188_ft_rwc", model, RP.FT_METRICS()["cells"][rel]["accuracy"]), model)
        out[model] = {**vals, "fresh_minus_stored": {k: vals["fresh"][k] - vals["stored"][k] for k in KEYS
                                                     if None not in (vals["fresh"][k], vals["stored"][k])}}
    return {"models": out}


def fresh_cls_small() -> dict:
    """{N<n>: {run: test accuracy of the paper's cell, of the control, their difference}}: build_ft_budget_jobs.
    fresh_cls_small_cells against the paper's cells of the same runs, on the same test jets in the same order."""
    b, bm = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py"), _load("budget_metrics", "experiments/FT/budget_metrics.py")
    y_ref, out = np.load(RP.PROBE_BAL / "mtx-l188-s1/jc2bal/test/best70/label188.npy"), {}

    def accuracy(cell: pathlib.Path) -> float:
        if not (cell / "DONE").exists():
            raise SystemExit(f"FATAL: {cell} not finished")
        if (cell / "pred_lean.npz").exists():
            pred, y = bm.LEAN.load(cell / "pred_lean.npz")
        else:
            pred, y = np.load(cell / "features/logits.npy").argmax(1), np.load(cell / "features/label188.npy")
        if not np.array_equal(y, y_ref):
            raise SystemExit(f"FATAL: {cell}: not the balanced test jets of the probes")
        return float(np.mean(pred == y))

    paper = {(c["init"], c["n"]): c["out"] for c in b.paper_fixed_cells() + b.sizes_row_cells(with_search=True) if c["task"] == "jc2b"}
    for c in b.fresh_cls_small_cells():
        v = {"stored": accuracy(pathlib.Path(paper[c["init"], c["n"]])), "fresh": accuracy(pathlib.Path(c["out"]))}
        out.setdefault(f"N{c['n']}", {})[f"mtx-{c['init']}"] = {**v, "fresh_minus_stored": v["fresh"] - v["stored"]}
    return {"sizes": out, "n_test_jets": int(y_ref.size)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("attn-small", "fresh-cls", "fresh-cls-small"))
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"FATAL: {a.out} exists")
    doc = {"script": "experiments/EVAL/gpu_check_points.py", 
           **{"attn-small": attn_small, "fresh-cls": fresh_cls, "fresh-cls-small": fresh_cls_small}[a.what]()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

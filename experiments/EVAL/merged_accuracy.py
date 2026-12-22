#!/usr/bin/env python3
"""How much of the 188-class accuracy difference between label sets is the electron/muon distinction (audit 21 Dec, both
referees): the accuracy after the scores of classes that differ only by e <-> mu are summed (LEPTON), after classes that
differ only in quark flavor are summed (FLAVOR), and the 188-class accuracy, for each read-out of the runs without a mass target on
the same balanced JetClass-II test jets. Logits and their accuracy checks are roc_points.py's. Sums are of the softmax
over the 188 classes; no probe is refitted.

    python3 experiments/EVAL/merged_accuracy.py --out DIR --shard 0 10     (one of ten parallel parts)
    python3 experiments/EVAL/merged_accuracy.py --out DIR --table
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
LEPTONS = (("tauhtaum", "tauhtaul"), ("tauhtaue", "tauhtaul"), ("taumv", "taulv"), ("tauev", "taulv"),
           ("mm", "ll"), ("ee", "ll"), ("mv", "lv"), ("ev", "lv"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def names() -> list:
    with (REPO / "configs/labelmaps/rung_label_maps.v1.csv").open() as f:
        r = {int(x["jet_label"]): x["class_name"].removeprefix("label_") for x in csv.DictReader(f)}
    return [r[i] for i in range(188)]


def lepton_name(n: str) -> str:
    """The class with e and mu (from W, Z or a tau) written alike: X_YY_bbmm and X_YY_bbee -> X_YY_bbll."""
    if n.startswith("QCD"):
        return n
    head, tail = n.rsplit("_", 1)
    for a, b in LEPTONS:
        if tail.endswith(a):
            return f"{head}_{tail[:-len(a)]}{b}"
    if re.fullmatch(r"([bcsqg])\1[em]", tail):         # one lepton of a pair lost: bbe, ccm, gge
        return f"{head}_{tail[:-1]}l"
    return n


def flavor_name(n: str) -> str:
    """The class with b, c, s and q written alike (j); gluons and leptons kept; the QCD classes together."""
    if n.startswith("QCD"):
        return "QCD"
    head, tail = n.rsplit("_", 1)
    m = re.fullmatch(r"([bcsqg]*)(tauhtau[ehm]|tau[ehm]v|[em]v|ee|mm|[em])?", tail)
    if not m:
        raise SystemExit(f"FATAL: class name {n}")
    quarks = re.sub("[bcsq]", "j", m.group(1))
    return f"{head}_{''.join(sorted(quarks))}{m.group(2) or ''}"


def index(f) -> np.ndarray:
    lab = [f(n) for n in names()]
    ids = {g: i for i, g in enumerate(dict.fromkeys(lab))}
    return np.array([ids[g] for g in lab])


def merged(z: np.ndarray, y: np.ndarray, g: np.ndarray, step: int = 100_000) -> float:
    """The fraction of jets whose merged class has the largest summed softmax."""
    m = np.zeros((188, g.max() + 1))
    m[np.arange(188), g] = 1.0
    ok = 0
    for i in range(0, y.size, step):
        a = z[i:i + step].astype(np.float64)
        a = np.exp(a - a.max(1, keepdims=True))
        ok += int(((a @ m).argmax(1) == g[y[i:i + step]]).sum())
    return ok / y.size


def work(rt) -> list:
    """Every (read-out, run) of the table, the runs with the mass target left out."""
    return [(r, m) for r, _ in rt.READOUTS for name, ms in list(rt.SETS) + [("untrained", rt.UNTRAINED.get(r, []))]
            for m in ms if "mass" not in m and not (r == "mean token" and m.startswith("mtx-flav"))]


def logits(rp, cells: dict, readout: str, m: str) -> tuple:
    if readout == "class token":
        return rp.probe_logits188(m, "init" if m.startswith("init-") else "best70")[:2]
    if readout == "mean token":
        return rp.probe_logits188(m, pooled=True)[:2]
    if readout == "attentive":
        return rp.attn_logits188(m)[:2]
    d = cells[m] / "features"
    return np.load(d / "logits.npy"), np.load(d / "label188.npy").astype(np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), help="score every N-th (read-out, run) from I")
    ap.add_argument("--table", action="store_true", help="join the shards' files into the table")
    a = ap.parse_args(argv)
    rt = _load("readout_table", "experiments/EVAL/readout_table.py")
    maps = {"188 classes": np.arange(188), "e and mu merged": index(lepton_name), "quark flavor merged": index(flavor_name)}
    todo = work(rt)
    path = lambda r, m: a.out / "runs" / f"{r.replace(' ', '_')}__{m}.json"  # noqa: E731
    (a.out / "runs").mkdir(parents=True, exist_ok=True)
    if a.shard:
        rp = _load("roc_points", "experiments/FT/roc_points.py")
        bfb = _load("b", "scripts/build_ft_budget_jobs.py")
        cells = {m: pathlib.Path(c) for m, c in bfb.paper_cells("jc2b", 1_000_000).items()}
        for r, m in todo[a.shard[0]::a.shard[1]]:
            if path(r, m).exists():
                continue
            z, y = logits(rp, cells, r, m)
            v = {k: 100 * merged(z, y, g) for k, g in maps.items()}
            path(r, m).write_text(json.dumps(v) + "\n")
            print(r, m, " ".join(f"{k}={x:.3f}" for k, x in v.items()), flush=True)
        print("SHARD COMPLETE")
    if a.table:
        runs = {}
        for r, m in todo:
            runs.setdefault(r, {})[m] = json.loads(path(r, m).read_text())
        (a.out / "merged_accuracy.json").write_text(json.dumps(
            {"n_classes": {k: int(g.max()) + 1 for k, g in maps.items()}, "runs": runs,
             "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}, indent=1) + "\n")
        print(f"{'read-out':12s} {'label set':24s} " + " ".join(f"{k:>22s}" for k in maps))
        for r, _ in rt.READOUTS:
            for name, models in list(rt.SETS) + [("untrained", rt.UNTRAINED.get(r, []))]:
                v = [runs[r][m] for m in models if m in runs[r]]
                if v:
                    print(f"{r:12s} {name:24s} " + " ".join(
                        f"{np.mean([x[k] for x in v]):13.2f} +- {np.std([x[k] for x in v], ddof=1):5.2f}" for k in maps))
        print("MERGED ACCURACY COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

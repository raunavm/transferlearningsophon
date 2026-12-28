#!/usr/bin/env python3
"""Four read-outs of every pretrained network on the same class-balanced JetClass-II test jets (user 20 Dec, item 2;
a decision input for the framing pass, never a paper row as written here):

  class token     linear probe on the frozen class token (v5 fits; pairs188_probe_rwc)
  mean token      linear probe on the frozen mean particle token (pooled_probe.py; pairs188_pooled)
  attentive       attentive probe on the frozen particle tokens (attentive_probe.py; pairs188_attn)
  fine-tuned      fine-tuned on 10^6 JetClass-II jets (paper cells; pairs188_ft_rwc)

Per label set and read-out: 188-class accuracy and the signal efficiency at 1% background efficiency from the 188-class
scores for X->bb vs X->cc and QCD with b vs light, mean +- SD over runs; the gap to 188 classes, mean +- SD of the
per-seed differences (each run against the 188-class run of the same seed: same initial trunk, same jet stream).
A read-out a label set lacks is left out and listed. A flavor-boundary grouping takes its third run
(configs/arms/v2_flav_runs.txt, LEDGER 2026-12-21) in each read-out that has all three third runs, else its two runs
(the fine-tuned read-out has no third run). The self-supervised runs (configs/arms/v2_ssl_runs.txt) are one more row
in the mean-token, attentive and fine-tuned read-outs once all of them are scored there (their fine-tuned curves in
pairs188_ft_ssl, accuracy from ssl_metrics.json); their gap to 188 is against the 188-class run of the same seed (same
initial trunk and jet stream). Writes <out>/readout_table.json and readout_table.txt.

    python3 experiments/EVAL/readout_table.py --out /data/results/eval/readout_table_1220
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CURVES = pathlib.Path("/data/results/ft_v2/curves_v2")
PAIRS = (("bb_vs_cc", "X->bb vs X->cc"), ("qcd_b_vs_light", "QCD with b vs light"))
EFF_KEY = "eps_s_at_eps_b_0.01"
READOUTS = (("class token", "pairs188_probe_rwc"), ("mean token", "pairs188_pooled"),
            ("attentive", "pairs188_attn"), ("fine-tuned", "pairs188_ft_rwc"))
SETS = (("188", ["mtx-l188-s1", "mtx-l188-s2", "mtx-l188-s3"]),
        ("162", ["mtx-l162-s1", "mtx-l162-s2", "mtx-l162-s3"]),
        ("43", ["mtx-r42q1-s1", "mtx-r42q1-s2", "mtx-r42q1-s3"]),
        ("17", ["mtx-r16q1-s1", "mtx-r16q1-s2", "mtx-r16q1-s3"]),
        ("17 (random)", ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"]),
        ("no flavor boundary", ["mtx-flavf0-s1", "mtx-flavf0-s2"]),
        ("random flavor boundary", ["mtx-flavf1r-s1", "mtx-flavf1r-s2"]),
        ("b-quark boundary", ["mtx-flavf1-s1", "mtx-flavf1-s2"]),
        ("162 + mass", ["mtx-l162mass-s1", "mtx-l162mass-s2"]),
        ("17 + mass", ["mtx-r16q1mass-s1", "mtx-r16q1mass-s2"]))
# the rows of the flavor-boundary groupings, by grouping (flav_third.ARM)
THIRD = {"no flavor boundary": "FLAV_F0", "random flavor boundary": "FLAV_F1R", "b-quark boundary": "FLAV_F1"}
# the untrained network of each read-out (the fine-tuned one is trained from scratch)
UNTRAINED = {"class token": ["init-s1", "init-s2", "init-s3"], "attentive": ["initbn-s1", "initbn-s2", "initbn-s3"],
             "fine-tuned": ["scratch-s1", "scratch-s2", "scratch-s3"]}
SSL_ROW = "self-supervised"
SSL_RUNS = [ln.strip() for ln in (REPO / "configs" / "arms" / "v2_ssl_runs.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
# the self-supervised runs' curves of each read-out they have (no class token: theirs is never trained)
SSL_DIRS = {"mean token": "pairs188_pooled", "attentive": "pairs188_attn", "fine-tuned": "pairs188_ft_ssl"}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def third_runs() -> dict:
    """{row name: its flavor-boundary grouping's third run} from configs/arms/v2_flav_runs.txt."""
    ft = _load("flav_third", "experiments/FIGS/flav_third.py")
    by_arm = {ft.arm(m): m for m in ft.listed(REPO)}
    return {name: by_arm[a] for name, a in THIRD.items()}


def rows_for(readout: str, d: pathlib.Path, third: dict) -> tuple:
    """(the read-out's rows, whether it takes the third runs, a note or None): SETS and the read-out's untrained network;
    each flavor-boundary row with its third run when d holds all three third runs; two runs a row otherwise, with a
    note when d holds some of them."""
    have = [m for m in third.values() if (d / f"{m}.json").exists()]
    take = len(have) == len(third)
    rows = tuple((name, models + [third[name]] if take and name in third else models) for name, models in SETS)
    rows += (("untrained", UNTRAINED[readout]),) if readout in UNTRAINED else ()
    note = None if take or not have else f"{readout}: third runs {have} only, two runs per flavor-boundary grouping"
    return rows, take, note


def ssl_docs(readout: str, curves: pathlib.Path) -> tuple:
    """(the self-supervised row's curve documents or None, a note or None): the row only when its folder is finished
    and holds every run; a note when it holds some of them."""
    if readout not in SSL_DIRS or not (curves / SSL_DIRS[readout] / "DONE").exists():
        return None, None
    d = curves / SSL_DIRS[readout]
    have = [m for m in SSL_RUNS if (d / f"{m}.json").exists()]
    if have != SSL_RUNS:
        return None, (f"{readout}: {SSL_ROW} runs {have} only, row left out" if have else None)
    return {m: json.loads((d / f"{m}.json").read_text()) for m in SSL_RUNS}, None


def seed(model: str) -> int:
    return int(re.search(r"-s(\d)$", model).group(1))


def accuracy(rp, readout: str, model: str, ft_cells: dict, third_ft: dict = {}) -> float:
    if readout == "class token":
        ck = "init" if model.startswith("init-") else "best70"
        return json.loads((rp.PROBE_BAL / "fits_v5" / f"{model}.json").read_text())["cells"][ck]["jc2bal"]["1000000"]["accuracy"]
    if readout == "mean token":
        return json.loads((rp.POOL_BAL / "fits" / f"{model}.json").read_text())["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"]
    if readout == "attentive":
        return json.loads((rp.ATTN_ROOT / model / "metrics.json").read_text())["test_accuracy"]
    if model in SSL_RUNS:       # budget_metrics.py --expect-ssl, the cell roc_points pairs188 --mode ft scored
        return rp.SSL_FT_METRICS()["cells"][f"leg_jc2b/{model.removeprefix('mtx-')}/N1000000/s1"]["accuracy"]
    if model in third_ft:       # not in fixed_metrics: its own logits, as roc_points pairs188 --mode ft does
        d = pathlib.Path(third_ft[model]) / "features"
        return float(np.mean(np.load(d / "logits.npy").argmax(1) == np.load(d / "label188.npy")))
    rel = re.search(r"(leg_[^/]+/.+)$", str(ft_cells[model])).group(1)
    return rp.FT_METRICS()["cells"][rel]["accuracy"]


def stats(vals: dict, ref: dict) -> dict:
    """mean +- SD over runs, and the gap to 188 classes: mean +- SD of each run minus the 188 run of its seed."""
    v = np.array(list(vals.values()))
    d = np.array([x - ref[seed(m)] for m, x in vals.items()])
    sd = lambda a: float(np.std(a, ddof=1)) if a.size > 1 else None  # noqa: E731
    return {"runs": vals, "mean": float(v.mean()), "sd": sd(v), "gap": float(d.mean()), "gap_sd": sd(d)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    bfb = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
    ft_cells, third_ft = bfb.paper_cells("jc2b", 1_000_000), bfb.flav_third_cells()
    labels, table, missing, third, taken = set(), {}, [], third_runs(), {}
    for readout, rel in READOUTS:
        d = CURVES / rel
        if not (d / "DONE").exists():
            raise SystemExit(f"FATAL: {d} not finished")
        rows, taken[readout], note = rows_for(readout, d, third)
        missing += [note] if note else []
        docs = {}
        for name, models in rows:
            have = [m for m in models if (d / f"{m}.json").exists()]
            if not have:
                missing.append(f"{readout}: {name}")
                continue
            if have != models:
                raise SystemExit(f"FATAL: {d}: {name} has {have} of {models}")
            docs[name] = {m: json.loads((d / f"{m}.json").read_text()) for m in models}
        ssl, note = ssl_docs(readout, CURVES)
        missing += [note] if note else []
        if ssl:
            docs[SSL_ROW] = ssl
        ref = docs["188"]
        out = {}
        for name, ds in docs.items():
            met = {"accuracy": {m: 100 * accuracy(rp, readout, m, ft_cells, third_ft) for m in ds}}
            for pair, _ in PAIRS:
                labels |= {doc["curves"][pair]["label_sha256"] for doc in ds.values()}
                met[pair] = {m: 100 * doc["curves"][pair][EFF_KEY] for m, doc in ds.items()}
            out[name] = met
        r188 = {k: {seed(m): x for m, x in v.items()} for k, v in out["188"].items()}
        table[readout] = {name: {k: stats(v, r188[k]) for k, v in met.items()} for name, met in out.items()}
    if len(labels) != len(PAIRS):
        raise SystemExit(f"FATAL: the read-outs do not score the same test jets ({len(labels)} label sets)")
    a.out.mkdir(parents=True, exist_ok=True)
    doc = {"note": "decision input, not a paper row; efficiencies at 1% background efficiency, percent",
           "pairs": dict(PAIRS), "missing": missing, "table": table,
           **({"flavor_runs": {r: 3 if t else 2 for r, t in taken.items()}} if any(taken.values()) else {}),
           "script_sha256": __import__("hashlib").sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    (a.out / "readout_table.json").write_text(json.dumps(doc, indent=1) + "\n")
    f = lambda m, s: f"{m:6.2f} +- {s:4.2f}" if s is not None else f"{m:6.2f}        "  # noqa: E731
    lines = []
    for readout, t in table.items():
        lines.append(f"== {readout}: value (mean +- SD over runs) | gap to 188 (mean +- SD of per-seed differences)")
        lines.append(f"{'':24s} {'accuracy 188 (%)':>36s} {'eff X->bb vs X->cc (%)':>36s} {'eff QCD b vs light (%)':>36s}")
        for name, met in t.items():
            cells = [f"{f(met[k]['mean'], met[k]['sd'])} | {f(met[k]['gap'], met[k]['gap_sd'])}"
                     for k in ("accuracy", "bb_vs_cc", "qcd_b_vs_light")]
            lines.append(f"{name:24s} " + " ".join(f"{c:>36s}" for c in cells) + f"  (n={len(met['accuracy']['runs'])})")
    if any(taken.values()):
        lines.append("runs per flavor-boundary grouping: " + ", ".join(f"{r} {3 if t else 2}" for r, t in taken.items()))
    lines.append("missing: " + ("; ".join(missing) or "none"))
    (a.out / "readout_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

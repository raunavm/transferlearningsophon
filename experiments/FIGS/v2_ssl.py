"""The self-supervised model (masked particle modeling following MPMv2; PIs 18 Dec 2026, LEDGER 2026-12-18) and the
attentive probe in the v2 build: their read-outs, each {} until it is pulled to experiments/FIGS/data/v2/, so a table
names the model or the probe only once its data is in. The runs are listed in configs/arms/v2_ssl_runs.txt, never in
v2_paper_runs.txt, so the model is no arm of mlst_results._paper().

  budget/ssl_metrics.json     fine-tuning, experiments/FT/budget_metrics.py --expect-ssl (job-budget-readout-ssl)
  linprobe/pooled/<run>.json  the linear probe on the mean particle token, experiments/EVAL/pooled_probe.py (the
                              self-supervised model's class token is untrained)
  attn/<model>.json           the attentive probe's metrics.json, experiments/EVAL/attentive_probe.py
"""
from __future__ import annotations

import json
import pathlib

SSL, SSL_LABEL, SSL_RUNS = "MPM", "masked particle modeling", "configs/arms/v2_ssl_runs.txt"
SSL_FT, SSL_POOLED, ATTN = "budget/ssl_metrics.json", "linprobe/pooled", "attn"


def _load(d: pathlib.Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.is_dir() else {}


def ssl_runs(root: pathlib.Path) -> list:
    """['mtx-mpmcfm-s1', ...]: the self-supervised runs (SSL_RUNS), run 1 first."""
    return [ln.strip() for ln in (root / SSL_RUNS).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def ssl_ft(R, data: pathlib.Path) -> dict:
    """{task key: {init (mpmcfm-s<k>): {N: [record]}}} of the self-supervised model's fine-tuning, as mlst_results.load_ft's
    per (R: mlst_results); {} until SSL_FT is pulled. The read-out is written only complete
    (build_ft_budget_jobs.ssl_readout_spec); each cell must be the builder's folder for its run (ssl_readout_cells) and,
    on JetClass-II and JetClass, have run at its row's recorded rate (SSL_ROW_RATE) and schedule; else the build stops."""
    path = data / SSL_FT
    if not path.exists():
        return {}
    doc, b = json.loads(path.read_text()), R._rate_builder()
    want = b.ssl_readout_cells()
    if doc.get("missing") or set(doc["cells"]) != set(want):
        raise SystemExit(f"FATAL: {path}: missing {doc.get('missing')}, cells {sorted(set(doc['cells']) ^ set(want))[:5]} "
                         "differ from build_ft_budget_jobs.ssl_readout_cells; used complete or not at all")
    rows = {f"{b.TASKS[c['task']][4]}/{c['init']}/N{c['n']}/s1": c for c in b.ssl_row_cells(with_search=True)}
    for k, rec in doc["cells"].items():
        got, c = rec.get("recipe") or {}, rows.get(k)
        if rec.get("dir") != want[k] or c is not None and (
                float(got.get("lr", "nan")) != float(c["lr"]) or str(got.get("max_epochs")) != str(c["epochs"])
                or str(got.get("steps_per_epoch")) != str(c["spe"] // b.BATCH) or f"_N{c['n']}_" not in str(got.get("subset"))):
            raise SystemExit(f"FATAL: {path} {k}: folder {rec.get('dir')}, recipe {got}; the builder's is {want[k]}"
                             + (f" at {c['lr']}, {c['epochs']} checks of {c['spe'] // b.BATCH} steps" if c else ""))
    out = {}
    for (key, init, n), recs in R._budget_cells(path).items():
        out.setdefault(key, {}).setdefault(init, {})[n] = recs
    return out


def pooled_accuracy(data: pathlib.Path) -> dict:
    """{model: 188-class accuracy} of the linear probe on the mean particle token (class-balanced JetClass-II, 10^6
    training jets: pooled_probe.py's cells.best70.jc2bal.1000000) of every model pulled to SSL_POOLED; {} until then."""
    return {m: d["cells"]["best70"]["jc2bal"]["1000000"]["accuracy"] for m, d in _load(data / SSL_POOLED).items()}


def attn_accuracy(data: pathlib.Path) -> dict:
    """{model: 188-class test accuracy} of the attentive probe (class-balanced JetClass-II, 10^6 training jets) of every
    model pulled to ATTN; {} until then. Every model must have been scored on one set of test jets, checked against the
    linear probes' test labels (attentive_probe.py --check-labels)."""
    docs = _load(data / ATTN)
    sha = {d["test_label188_sha256"] for d in docs.values()}
    unchecked = sorted(m for m, d in docs.items() if not d.get("labels_checked_against"))
    if len(sha) > 1 or unchecked:
        raise SystemExit(f"FATAL: {data / ATTN}: {len(sha)} sets of test labels; not checked against the linear probes' "
                         f"test labels: {unchecked}")
    return {m: d["test_accuracy"] for m, d in docs.items()}

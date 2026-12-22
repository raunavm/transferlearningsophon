#!/usr/bin/env python3
"""The classifier of the resonance searches fitted for longer (audit 22 Dec 2026): xbx.train_head's own fit, same jets,
order, seeds, optimizer and rate, continued past HEAD_SAMPLES and scored at every number of examples in MILESTONES, with
the loss on the validation jets, which picks the length. The fit at HEAD_SAMPLES must give the stored efficiency.

    python3 experiments/XBS/fit_xbx_longer.py --out /data/results/eval/xbx/fits_longer --shard 0 14

Writes <out>/<signal>/<model>.json: per seed, at each milestone, the validation and training loss and the efficiency at
the stored fit's QCD acceptance.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = pathlib.Path("/data/results/eval/xbx")
WINDOW = (150.0, 230.0)
MILESTONES = tuple(int(m * 1e6) for m in (1, 2.5, 5, 7.5, 10, 15, 20, 25, 35, 50, 75, 100))
SEEDS = (1, 2, 3)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F = _load("fit_xbx", "experiments/XBS/fit_xbx.py")
X = F.X


def fit(tr: dict, fc0: dict, seed: int, score, losses) -> list:
    """xbx.train_head, stopped at every milestone to be scored (scoring draws no random numbers)."""
    torch.manual_seed(seed)
    head = X.sophon_head(fc0, tr["x"].shape[1])
    head.train()
    opt = X.Lookahead(torch.optim.RAdam(head.parameters(), lr=X.HEAD_LR, betas=(0.95, 0.999), eps=1e-5))
    lossf = torch.nn.CrossEntropyLoss()
    x, y = torch.as_tensor(tr["x"], dtype=torch.float32), torch.as_tensor(np.asarray(tr["y"]), dtype=torch.long)
    n, b, out = y.numel(), X.HEAD_BATCH, []
    marks = {m // b: m for m in MILESTONES}
    for i in range(max(marks)):
        pick = torch.arange(i * b, (i + 1) * b) % n
        opt.zero_grad()
        lossf(head(x[pick]), y[pick]).backward()
        opt.step()
        if i + 1 in marks:
            head.eval()
            out.append({"examples": marks[i + 1], **losses(head), **score(head)})
            head.train()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, nargs=2, required=True, metavar=("K", "N"))
    a = ap.parse_args(argv)
    cells = [(p.stem, sig) for sig in ("xbb", "xbs") for p in sorted((ROOT / "fits_ihep" / sig).glob("mtx-*.json"))
             if json.loads(p.read_text())["signals"][sig].get("head")]
    print(f"{len(cells)} fits: {cells}", flush=True)
    for model, sig in cells[a.shard[0]::a.shard[1]]:
        target = a.out / sig / f"{model}.json"
        if target.exists():
            continue
        t0, d = time.time(), ROOT / model
        tr, va, ev, qcd = (F.load(d / s / part / "best70") for s, part in
                           ((sig, "train"), (sig, "val"), (sig, "eval"), ("qcd", "eval")))
        evx, qx = ev["x"][X.in_window(ev["msd"], *WINDOW)], qcd["x"][X.in_window(qcd["msd"], *WINDOW)]

        def score(head):
            e = X.endpoints(X.head_scores(head, evx), X.head_scores(head, qx))
            return {k: e[k] for k in ("eps_s_at_star", "eps_b_star", "n_b_pass_at_star", "auc")}

        def losses(head):
            with torch.no_grad():
                return {f"{k}_loss": float(torch.nn.functional.cross_entropy(
                    head(torch.as_tensor(s["x"], dtype=torch.float32)), torch.as_tensor(np.asarray(s["y"]), dtype=torch.long)))
                    for k, s in (("val", va), ("train", tr))}
        fc0 = F.first_layer(tr["manifest"])
        res = {"model": model, "signal": sig, "checkpoint_sha256": tr["manifest"]["checkpoint_sha256"],
               "n_train": int(tr["y"].size), "n_val": int(va["y"].size),
               "fits": {str(s): fit(tr, fc0, s, score, losses) for s in SEEDS}}
        was = {str(h["seed"]): h["eps_s_at_star"]
               for h in json.loads((ROOT / "fits_ihep" / sig / f"{model}.json").read_text())["signals"][sig]["head"]}
        res["stored"] = was
        res["largest_difference_from_stored"] = max(
            abs(next(r for r in res["fits"][s] if r["examples"] == X.HEAD_SAMPLES)["eps_s_at_star"] - was[s]) for s in was)
        F.write_json(target, res)
        best = [min(v, key=lambda r: r["val_loss"]) for v in res["fits"].values()]
        print(f"{model} {sig}: stored {100 * np.mean(list(was.values())):.2f} (rerun differs by at most "
              f"{100 * res['largest_difference_from_stored']:.3f}), lowest validation loss "
              f"{100 * np.mean([r['eps_s_at_star'] for r in best]):.2f} at {[r['examples'] / 1e6 for r in best]} M, "
              f"{time.time() - t0:.0f} s", flush=True)
    print("LONGER FITS COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

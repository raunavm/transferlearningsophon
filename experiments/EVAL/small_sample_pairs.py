#!/usr/bin/env python3
"""Pairwise discrimination at small labeled training sets (user 21 Dec, brief 2d): is the random groupings' advantage in
188-class accuracy at 1,000 labeled jets matched in bottom-charm separation at the same size? On the frozen class token
of the nested and random models, the v5 fit (grid, plateau rule) of the paper's probes:

  output188   the 188-class linear probe on the stored N-jet training sets (probe_bal.jc2bal_cells' cells, refitted: their
              coefficients were not kept; the accuracy must be the stored one) -> signal efficiency at 1% background
              efficiency of each pair from the 188 scores (as roc_points.pair188_curves)
  binary      a two-class probe on N jets, N/2 a side: DRAWS disjoint draws of the pair's training pool, the pool's fixed
              validation part, the pair's full test sets -> rejection at 90% signal efficiency, mean over draws

    python3 experiments/EVAL/small_sample_pairs.py --out /data/results/eval/small_sample_pairs --models mtx-l188-s1 ...
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CKPT, SIZES, DRAWS = "best70", (1000, 10000), 5
BINARY = ("bb_vs_cc", "qcd_b_vs_light")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def draws(n_side: int, n: int, k: int, seed: list) -> list:
    """k disjoint draws of n/2 of the n_side pool jets of one side."""
    if k * (n // 2) > n_side:
        raise SystemExit(f"FATAL: {k} draws of {n // 2} from {n_side} jets")
    p = np.random.default_rng(seed).permutation(n_side)
    return [np.sort(p[i * (n // 2):(i + 1) * (n // 2)]) for i in range(k)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    from sklearn.metrics import roc_curve
    pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    pb.set_grid("v5")
    lp, idx = pb.lp, pb.pair_index()
    a.out.mkdir(parents=True, exist_ok=True)
    for model in a.models:
        out = a.out / f"{model}.json"
        if out.exists():
            continue
        xva, yva, _ = pb.load(model, "jc2bal", "val", CKPT)
        xte, yte, _ = pb.load(model, "jc2bal", "test", CKPT)
        stored = json.loads((pb.NEW_ROOT / "fits_v5" / f"{model}.json").read_text())["cells"][CKPT]["jc2bal"]
        doc = {"model": model, "output188": {}, "binary": {}}
        for n in SIZES:
            xtr, ytr, _ = pb.load(model, "jc2bal", f"train_N{n}", CKPT)
            sc, clf, rec = lp.fit(xtr, ytr, xva, yva, pb.N_NATIVE)
            z = np.full((yte.size, pb.N_NATIVE), -np.inf)
            z[:, np.asarray(clf.classes_, np.int64)] = sc.transform(xte).astype(np.float64) @ clf.coef_.T + clf.intercept_
            acc, want = float((z.argmax(1) == yte).mean()), stored[str(n)]["accuracy"]
            if rec["C"] != stored[str(n)]["C"] or abs(acc - want) > 2e-4:
                raise SystemExit(f"FATAL: {model} N{n}: refit C {rec['C']} accuracy {acc}, stored {stored[str(n)]['C']} {want}")
            pairs = {}
            for key, (s, b) in rp.pair_sides188().items():
                m = np.isin(yte, list(s)) | np.isin(yte, list(b))
                y = np.isin(yte[m], list(s)).astype(np.int64)
                fpr, tpr, _ = roc_curve(y, rp._lse(z[m][:, list(s)]) - rp._lse(z[m][:, list(b)]), drop_intermediate=False)
                pairs[key] = float(np.interp(0.01, fpr, tpr))
            doc["output188"][str(n)] = {"accuracy": acc, "stored_accuracy": want, "C": rec["C"], "eps_s_at_1pct": pairs}
            print(model, n, f"acc {100 * acc:.2f}", {k: round(100 * v, 2) for k, v in pairs.items()}, flush=True)
        ptr, _, _ = pb.load(model, "jc2bal_pairs", "train", CKPT)
        pte, _, _ = pb.load(model, "jc2bal_pairs", "test", CKPT)
        for pair in BINARY:
            sides, te = idx["train"][pair], idx["test"][pair]
            rows = np.concatenate([sides["signal"], sides["background"]])
            y = np.concatenate([np.ones(sides["signal"].size, np.int64), np.zeros(sides["background"].size, np.int64)])
            isval = np.random.default_rng([pb.PAIR_SEED, sum(map(ord, pair))]).random(rows.size) < pb.PAIR_VAL_FRACTION
            pool = {c: rows[~isval & (y == c)] for c in (1, 0)}
            trow = np.concatenate([te["signal"], te["background"]])
            yt = np.concatenate([np.ones(te["signal"].size, np.int64), np.zeros(te["background"].size, np.int64)])
            for n in SIZES:
                pick = {c: draws(pool[c].size, n, DRAWS, [pb.PAIR_SEED, n, c]) for c in (1, 0)}
                rej = []
                for i in range(DRAWS):
                    r = np.concatenate([pool[1][pick[1][i]], pool[0][pick[0][i]]])
                    yy = np.concatenate([np.ones(n // 2, np.int64), np.zeros(n // 2, np.int64)])
                    sc, clf, rec = lp.fit(ptr[r], yy, ptr[rows[isval]], y[isval], 2)
                    s = lp.full_proba(clf, sc.transform(pte[trow]), 2)[:, lp.SIGNAL_COLUMN]
                    fpr, tpr, _ = roc_curve(yt, s, drop_intermediate=False)
                    rej.append(float(1.0 / np.interp(0.9, tpr, fpr)))
                doc["binary"].setdefault(pair, {})[str(n)] = {"rejection90": rej, "mean": float(np.mean(rej))}
                print(model, pair, n, [round(v, 1) for v in rej], flush=True)
        doc["script_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(out)
    print("SMALL SAMPLE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

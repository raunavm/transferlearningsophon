#!/usr/bin/env python3
"""Background rejection at fixed signal efficiency for every readout on the large pair samples (large_pair_scores.py).

    threshold = the (1 - eps_s) quantile of the signal scores;  rejection = background jets / background jets at or above it

Every network scored the same jets, so one Poisson(1) weight per jet (REPS sets, SEED) is shared by all of them: the
test-sample uncertainty of a mean over runs, and of a ratio of two label sets, keeps the jets they have in common.

    python3 experiments/EVAL/large_pair_rejection.py --scores /data/results/eval/large_pairs --out <file>.json --pair bb_vs_cc

<out>: {pair: {readout: {eps_s: {"sets": {label set: {runs, passing, rejection, mean, sd, test}}, "ratios": {"a/b": ...}}}}}
--ssl also writes jets_ssl.json beside <out>: the jets, and the checkpoint of each self-supervised network.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np

PAIRS = ("bb_vs_cc", "qcd_b_vs_light")
EFFS = (0.8, 0.9)
REPS, SEED = 500, 1222
READOUTS = {"linear": ("frozen", "linear"), "attentive": ("frozen", "attentive"), "fine-tuned": ("ft", "fine-tuned")}
SETS = {"188": [f"mtx-l188-s{k}" for k in (1, 2, 3)], "162": [f"mtx-l162-s{k}" for k in (1, 2, 3)],
        "43": [f"mtx-r42q1-s{k}" for k in (1, 2, 3)], "17": [f"mtx-r16q1-s{k}" for k in (1, 2, 3)],
        "random": ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"],
        "scratch": [f"scratch-s{k}" for k in (1, 2, 3)]}
# --more (user 22 Dec): the untrained networks and the flavor-boundary groupings, --flavor-runs runs each
MORE = {"untrained": [f"initbn-s{k}" for k in (1, 2, 3)],
        **{f: [f"mtx-{f}-s{k}" for k in (1, 2, 3)] for f in ("flavf0", "flavf1r", "flavf1")}}
# --ssl: the self-supervised runs (configs/arms/v2_ssl_runs.txt); their class token is untrained, so no linear probe
SSL = {"ssl": [f"mtx-mpmcfm-s{k}" for k in (1, 2, 3)]}
ONLY = {"scratch": ("fine-tuned",), "untrained": ("linear", "attentive"), "ssl": ("attentive", "fine-tuned")}      # their readouts
RATIOS = (("188", "17"), ("188", "random"), ("43", "17"), ("random", "17"))
MORE_RATIOS = (("flavf1", "flavf0"), ("flavf1r", "flavf0"), ("flavf1", "flavf1r"),
               ("188", "162"), ("162", "43"), ("43", "random"), ("17", "scratch"), ("17", "untrained"))
SSL_RATIOS = (("ssl", "17"), ("188", "ssl"))
SIZES = (10_000, 100_000)          # --sizes: the fine-tuned networks at smaller training sizes


def passing(sig: np.ndarray, bkg: np.ndarray, eff: float, ws=None, wb=None) -> float:
    """Background weight at or above the threshold that keeps the share eff of the signal weight."""
    if ws is None:
        thr = np.sort(sig)[::-1][int(np.ceil(eff * sig.size)) - 1]
        return float((bkg >= thr).sum())
    o = np.argsort(-sig, kind="stable")
    c = np.cumsum(ws[o])
    thr = sig[o][np.searchsorted(c, eff * c[-1])]
    return float(wb[bkg >= thr].sum())


def summarize(scores: dict, eff: float, weights: list) -> dict:
    """scores {run: (signal, background)} of one label set -> its numbers and the replicas of its mean rejection."""
    n = [passing(s, b, eff) for s, b in scores.values()]
    size = [b.size for _, b in scores.values()]
    if min(n) == 0:
        raise SystemExit(f"FATAL: no background jet passes in {list(scores)}")
    rej = np.array(size) / np.array(n)
    rep = np.array([np.mean([wb.sum() / max(passing(s, b, eff, ws, wb), 1) for s, b in scores.values()]) for ws, wb in weights])
    return {"runs": len(n), "passing": n, "rejection": rej.tolist(), "mean": float(rej.mean()),
            "sd": float(rej.std(ddof=1)), "test": float(rep.std(ddof=1)), "_rep": rep}


def ratio(a: dict, b: dict) -> dict:
    """Ratio of two means; sd = the two run spreads of the means in quadrature, test = the shared replicas; the difference
    of the two means with its own test term from the same replicas."""
    r = a["mean"] / b["mean"]
    rel = [x["sd"] / x["mean"] / np.sqrt(x["runs"]) for x in (a, b)]
    return {"ratio": r, "sd_of_means": float(r * np.hypot(*rel)), "test": float((a["_rep"] / b["_rep"]).std(ddof=1)),
            "difference": a["mean"] - b["mean"], "test_difference": float((a["_rep"] - b["_rep"]).std(ddof=1))}


def jets_doc(scores: pathlib.Path, pairs: list) -> dict:
    """The self-supervised networks scored and the jets they were scored on, as v2_ssl.large_pairs reads them."""
    docs = {f"{k}__{m}": json.loads((scores / f"{k}__{m}.json").read_text()) for k in ("frozen", "ft") for m in SSL["ssl"]}
    first = next(iter(docs.values()))["jets"]
    if any(d["jets"] != first for d in docs.values()):
        raise SystemExit("FATAL: the self-supervised networks were scored on different jets")
    return {**{p: first[p] for p in pairs}, "networks": {k: d["checkpoint_sha256"] for k, d in docs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--pair", choices=PAIRS, nargs="+", default=list(PAIRS))
    ap.add_argument("--sizes", action="store_true", help="large_pair_scores.py --group sizes")
    ap.add_argument("--more", action="store_true", help="also the untrained networks and the flavor-boundary groupings")
    ap.add_argument("--ssl", action="store_true", help="also the self-supervised runs (--group ssl), usually with --more")
    ap.add_argument("--flavor-runs", type=int, choices=(2, 3), default=2)
    a = ap.parse_args(argv)
    more = {k: v if k == "untrained" else v[:a.flavor_runs] for k, v in MORE.items()} if a.more else {}
    more |= SSL if a.ssl else {}
    sets = {f"{k}_N{n}": [f"{m}_N{n}" for m in SETS[k]] for n in SIZES for k in ("188", "43", "17")} if a.sizes else SETS | more
    ratios = [(f"{p}_N{n}", f"{q}_N{n}") for n in SIZES for p, q in (("188", "17"), ("43", "17"))] if a.sizes else RATIOS + (MORE_RATIOS if a.more else ()) + (SSL_RATIOS if a.ssl else ())
    doc = {"reps": REPS, "seed": SEED}
    for pair in a.pair:
        row0, weights, doc[pair] = None, None, {}
        for readout, (kind, key) in READOUTS.items():
            if a.sizes and kind != "ft":
                continue
            res = {e: {} for e in EFFS}
            for name, runs in sets.items():
                if readout not in ONLY.get(name, READOUTS):
                    continue
                got = {}
                for m in runs:
                    with np.load(a.scores / f"{kind}__{m}__{pair}.npz") as z:
                        row, side, s = z["row"], z["side"], z[key].astype(np.float64)
                    if row0 is None:
                        row0 = (row, side)
                        rng = np.random.default_rng(SEED)
                        weights = [(rng.poisson(1, int((side == 1).sum())).astype(np.float64),
                                    rng.poisson(1, int((side == 0).sum())).astype(np.float64)) for _ in range(REPS)]
                    if not (np.array_equal(row, row0[0]) and np.array_equal(side, row0[1])) or not np.isfinite(s).all():
                        raise SystemExit(f"FATAL: {kind} {m} {pair}: other jets than the first network, or a score is not finite")
                    got[m] = (s[side == 1], s[side == 0])
                for e in EFFS:
                    res[e][name] = summarize(got, e, weights)
                    x = res[e][name]
                    print(f"{pair} {readout} {name} eps_s {e}: {x['mean']:.0f} +- {x['sd']:.0f} (runs) +- {x['test']:.0f} (test jets), "
                          f"passing {x['passing']}", flush=True)
            doc[pair][readout] = {}
            for e in EFFS:
                r = {f"{p}/{q}": ratio(res[e][p], res[e][q]) for p, q in ratios if p in res[e] and q in res[e]}
                for k, v in r.items():
                    print(f"{pair} {readout} eps_s {e} ratio {k}: {v['ratio']:.2f} +- {v['sd_of_means']:.2f} +- {v['test']:.2f}", flush=True)
                doc[pair][readout][str(e)] = {"sets": {k: {q: w for q, w in v.items() if q != "_rep"} for k, v in res[e].items()},
                                              "ratios": r}
    docs = {a.out: doc} | ({a.out.with_name("jets_ssl.json"): jets_doc(a.scores, a.pair)} if a.ssl else {})
    for f, d in docs.items():
        t = f.with_suffix(".tmp")
        t.write_text(json.dumps(d, indent=1))
        os.replace(t, f)
    print("LARGE PAIR REJECTION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

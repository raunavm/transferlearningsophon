#!/usr/bin/env python3
"""The jets and networks behind the self-supervised rejections on the large pair samples: large_pairs/jets_ssl.json of the
table build (v2_ssl.large_pairs), from the records large_pair_scores.py --group ssl wrote (<network>.json, last).

    python3 experiments/EVAL/large_pair_jets.py --scores /data/results/eval/large_pairs --out <dir>/jets_ssl.json

Stops when a network of configs/arms/v2_ssl_runs.txt is missing, when two networks scored different jets, or when a score file is
not the one its record names. <out>: {pair: {signal, background, rows_sha256}, "networks": {<frozen|ft>__<run>: checkpoint_sha256}}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]


def jets(scores: pathlib.Path, runs: list) -> dict:
    docs = {}
    for name in (f"{f}__{m}" for f in ("frozen", "ft") for m in runs):
        p = scores / f"{name}.json"
        if not p.exists():
            raise SystemExit(f"FATAL: no {p}: large_pair_scores.py --group ssl has not finished it")
        docs[name] = json.loads(p.read_text())
        for pair, sha in docs[name]["npz_sha256"].items():
            if hashlib.sha256((scores / f"{name}__{pair}.npz").read_bytes()).hexdigest() != sha:
                raise SystemExit(f"FATAL: {name}__{pair}.npz is not the file {p} records")
    first, *rest = docs.values()
    if other := [d["network"] for d in rest if d["jets"] != first["jets"]]:
        raise SystemExit(f"FATAL: {other} scored other jets than {first['network']}")
    return {**first["jets"], "networks": {n: d["checkpoint_sha256"] for n, d in docs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    runs = [ln.strip() for ln in (REPO / "configs/arms/v2_ssl_runs.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    doc, tmp = jets(a.scores, runs), a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, a.out)
    print(f"LARGE PAIR JETS COMPLETE: {len(doc['networks'])} networks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

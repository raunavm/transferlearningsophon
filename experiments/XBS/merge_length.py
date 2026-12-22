#!/usr/bin/env python3
"""The resonance fits with the classifier trained for the number of examples that the validation jets choose: each file of
fits_ihep with its "head" (one record per seed) replaced by the milestone of lowest validation loss in fit_xbx_longer.py's
file. A fit whose lowest loss is at the last milestone stops the script: it needs a longer fit.

    python3 experiments/XBS/merge_length.py --fits /data/results/eval/xbx/fits_ihep \\
        --length /data/results/eval/xbx/fits_length --out /data/results/eval/xbx/fits_ihep_length
"""
from __future__ import annotations

import argparse
import json
import pathlib

SAME = 5e-4          # the refit at the first fits' length against them, in signal efficiency (measured: up to 1.7e-4)


def merge(doc: dict, sig: str, length: dict) -> dict:
    if length["model"] != doc["model"] or length["signal"] != sig:
        raise SystemExit(f"FATAL: {doc['model']} {sig}: the refit is of {length['model']} {length['signal']}")
    if length["largest_difference_from_stored"] > SAME:
        raise SystemExit(f"FATAL: {doc['model']} {sig}: the refit does not give the stored fit back")
    head = []
    for seed, marks in length["fits"].items():
        best = min(marks, key=lambda r: r["val_loss"])
        if best is marks[-1]:
            raise SystemExit(f"FATAL: {doc['model']} {sig} seed {seed}: lowest validation loss at the last length")
        head.append({"seed": int(seed), **best})
    v = doc["signals"][sig]
    if [h["seed"] for h in head] != [h["seed"] for h in v["head"]] or any(h["n_b"] != v["head"][0]["n_b"] for h in head):
        raise SystemExit(f"FATAL: {doc['model']} {sig}: other seeds or jets than the stored fit")
    new = {**v, "head": head, "head_samples_max": marks[-1]["examples"]}
    return {**doc, "signals": {**doc["signals"], sig: new}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("fits", "length", "out"):
        ap.add_argument(f"--{k}", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    todo = {}
    for f in sorted(a.fits.glob("xb[bs]/*.json")):
        if not f.stem.startswith(("mtx-", "init-")):         # the paper's networks; no refit of the released checkpoint
            continue
        doc, sig = json.loads(f.read_text()), f.parent.name
        if doc["signals"][sig].get("head"):
            doc = merge(doc, sig, json.loads((a.length / sig / f.name).read_text()))
        todo[a.out / sig / f.name] = doc
    for f, doc in todo.items():          # nothing is written unless every file merged
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(doc))
    print(f"MERGED {len(todo)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

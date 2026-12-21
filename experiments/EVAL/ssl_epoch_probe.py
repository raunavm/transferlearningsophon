#!/usr/bin/env python3
"""Frozen read-out of one epoch state of self-supervised run 1 (user 21 Dec: states 9, 19, 39 = epochs 10, 20, 40).
For the stop rule only, never a paper row.

  meantoken  the dress rehearsal's mean-token step (scripts/build_ssl_rehearsal_job.py): pooled_probe.jc2bal, grid v5,
             on train_N100000_s1 (as train_N1000000, the rehearsal's link), val and the first 102,400 test jets
  rej90      the smoke gate's g4 probe (mpm_smoke_gate.probes, binary part): X->bb vs X->cc Rej90 on the mean token,
             trained on train_N100000_s1, scored on the 5,000 + 5,000 X->bb and X->cc test jets (mpm_ip_check subset)
  d0_gain    gate g1's |d0| (and |dz|) gain in nats over H(bin | pT decile), from the run's own metrics/epoch-NNN.json
  reference  the same meantoken and rej90 on the untrained start (the run's init_trunk.pt) and on the 188-class
             model (mtx-l188-s1, best70): computed by the first job that runs, kept in <out>/reference.json
  rule       (state 19) the 188-class accuracy above the untrained one by more than 3 binomial sigma of the difference
             AND the |d0| gain above 0; else stop the three seeds and tell the user. Rej90 recorded beside it.

    python3 experiments/EVAL/ssl_epoch_probe.py --run-dir R --state 19 --features F --out-dir O --gate-json G \\
        --rehearsal-extract E
F/<model>/jc2bal/<split>/<tag>/ holds extract_v2.py output; splits train_N100000, val, test, test_bbcc.
Writes O/eNNN.json (and O/reference.json if missing).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
RULE_STATE = 19                   # "at epoch 20" (user 21 Dec)
ACC_SIGMAS = 3.0
SPLITS = ("train_N100000", "val", "test", "test_bbcc")
REHEARSAL_SPLITS = ("train_N100000", "val", "test")      # the rehearsal's extract/<split>.manifest.json
REFERENCE = {"untrained": ("{run}", "init"), "supervised_188": ("mtx-l188-s1", "best70")}
KEEP = ("accuracy", "macro_auc_ovr", "n_jets", "n_classes_present", "C", "converged", "device", "n_train", "n_val",
        "seconds")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def meantoken(feats: pathlib.Path, model: str, tag: str) -> dict:
    """The rehearsal's meantoken step on one checkpoint (pooled_probe.jc2bal reads train_N1000000/<CKPT>: the link
    points it at the 1e5 split, as in the rehearsal; n_train records 1e5). The probabilities are not kept."""
    link = feats / model / "jc2bal" / "train_N1000000"
    if not link.is_symlink():
        os.symlink("train_N100000", link)
    pp = _load("pooled_probe", "experiments/EVAL/pooled_probe.py")
    pp.CKPT = tag
    pb = pp._load("probe_bal", "experiments/EVAL/probe_bal.py")
    pb.set_grid("v5")
    cell = pp.jc2bal(pb, feats, model, None)
    return {k: cell[k] for k in KEEP if k in cell}


def rej90(feats: pathlib.Path, model: str, tag: str) -> dict:
    """Gate g4's X->bb vs X->cc Rej90 (mpm_smoke_gate.probes without the 188-way fit)."""
    g = _load("mpm_smoke_gate", "experiments/MTX/mpm_smoke_gate.py")
    d = feats / model / "jc2bal"
    return g.probes(d / "train_N100000" / tag, d / "test_bbcc" / tag, multiclass=False)


def labels(feats: pathlib.Path, model: str, tag: str) -> dict:
    """{split: the stream's label sha256}: the same jets in the same order, whatever the checkpoint."""
    return {s: json.loads((feats / model / "jc2bal" / s / tag / "manifest.json").read_text())["stream_label188_sha256"]
            for s in SPLITS}


def d0_gain(metrics: dict) -> dict:
    """Gate g1 for |d0| and |dz|: H(bin | pT decile of the masked particle) minus the diagnostic head's cross-entropy,
    in nats, on the epoch's validation rows."""
    d = metrics["val"]["diag"]
    return {n: {"gain_nats": d[n]["cond_entropy_pt_decile_nats"] - d[n]["ce_nats"], "ce_nats": d[n]["ce_nats"],
                "cond_entropy_pt_decile_nats": d[n]["cond_entropy_pt_decile_nats"], "rows": d[n]["rows"]}
            for n in ("abs_d0", "abs_dz")}


def rule(state: int, acc: float, acc_untrained: float, n_test: int, gain_d0: float, rej: dict, rej_untrained: dict) -> dict:
    """The user's stop rule, decided at state RULE_STATE (recorded at every state). sigma of the accuracy difference:
    the two binomial sigmas on the same n_test jets in quadrature (unpaired, the conservative choice)."""
    sigma = float(np.hypot(np.sqrt(acc * (1 - acc) / n_test), np.sqrt(acc_untrained * (1 - acc_untrained) / n_test)))
    diff = acc - acc_untrained
    acc_ok = bool(diff > ACC_SIGMAS * sigma)
    rej_diff = rej["rej90_bb_vs_cc"] - rej_untrained["rej90_bb_vs_cc"]
    rej_sigma = float(np.hypot(rej["rej90_sigma"], rej_untrained["rej90_sigma"]))
    ok = acc_ok and gain_d0 > 0
    return {"applies": state == RULE_STATE, "pass": bool(ok), "stop_three_seeds": bool(state == RULE_STATE and not ok),
            "probe_above_untrained": acc_ok, "acc_minus_untrained": diff, "acc_diff_sigma": sigma,
            "acc_diff_n_sigma": diff / sigma if sigma > 0 else None, "d0_gain_above_zero": bool(gain_d0 > 0),
            "d0_gain_nats": gain_d0, "rej90_minus_untrained": rej_diff, "rej90_diff_sigma": rej_sigma,
            "rej90_above_untrained_3_sigma": bool(rej_diff > 3 * rej_sigma),
            "definition": "pass = 188-class mean-token accuracy above the untrained one by more than 3 binomial sigma "
                          "of the difference AND |d0| gain over H(.|pT decile) > 0 nats; Rej90 recorded, not in the "
                          "rule; applies at state 19 (epoch 20)"}


def _write(path: pathlib.Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def reference(feats: pathlib.Path, run: str, out: pathlib.Path) -> dict:
    p = out / "reference.json"
    if p.exists():
        return json.loads(p.read_text())
    doc = {"never_a_paper_row": True}
    for k, (model, tag) in REFERENCE.items():
        model = model.format(run=run)
        doc[k] = {"model": model, "checkpoint": tag, "labels": labels(feats, model, tag),
                  "meantoken": meantoken(feats, model, tag), "rej90": rej90(feats, model, tag)}
    _write(p, doc)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=pathlib.Path, required=True)
    ap.add_argument("--state", type=int, required=True)
    ap.add_argument("--features", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--gate-json", type=pathlib.Path, required=True, help="the first smoke's smoke_gate.json (g4)")
    ap.add_argument("--rehearsal-extract", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    run, tag = a.run_dir.name, f"e{a.state:03d}"
    out = a.out_dir / f"{tag}.json"
    if out.exists():
        print(f"{out} exists")
        return 0
    mine = labels(a.features, run, tag)
    reh = {s: json.loads((a.rehearsal_extract / f"{s}.manifest.json").read_text())["stream_label188_sha256"]
           for s in REHEARSAL_SPLITS}
    if any(mine[s] != reh[s] for s in REHEARSAL_SPLITS):
        raise SystemExit(f"FATAL: not the rehearsal's jets: {mine} vs {reh}")
    ref = reference(a.features, run, a.out_dir)
    for k in REFERENCE:
        if ref[k]["labels"] != mine:
            raise SystemExit(f"FATAL: the {k} reference was read on other jets: {ref[k]['labels']} vs {mine}")
    gate = json.loads(a.gate_json.read_text())["pooled_probes"]
    metrics = json.loads((a.run_dir / "metrics" / f"epoch-{a.state:03d}.json").read_text())
    m, r = meantoken(a.features, run, tag), rej90(a.features, run, tag)
    if (r["n_test_bb"], r["n_test_cc"]) != (gate["untrained"]["n_test_bb"], gate["untrained"]["n_test_cc"]):
        raise SystemExit(f"FATAL: bb/cc test jets {r['n_test_bb']}/{r['n_test_cc']} are not the gate's")
    gain = d0_gain(metrics)
    u = ref["untrained"]
    doc = {"never_a_paper_row": True, "run": run, "state": a.state, "epoch_number": a.state + 1,
           "checkpoint": str(a.run_dir / f"net_epoch-{a.state}_state.pt"),
           "checkpoint_sha256": hashlib.sha256((a.run_dir / f"net_epoch-{a.state}_state.pt").read_bytes()).hexdigest(),
           "epoch_device": metrics.get("device"), "epoch_stream_sha256": metrics.get("stream_sha256"),
           "meantoken_188": {"model": m, "untrained": u["meantoken"], "supervised_188": ref["supervised_188"]["meantoken"],
                             "recipe": "dress rehearsal meantoken step: pooled_probe.jc2bal, grid v5, 99,494 training "
                                       "jets (train_N100000_s1), val, first 102,400 test jets"},
           "rej90_bb_vs_cc": {"model": r, "untrained": u["rej90"], "supervised_188": ref["supervised_188"]["rej90"],
                              "gate_smoke1": {"model": gate["model"]["rej90_bb_vs_cc"],
                                              "untrained": gate["untrained"]["rej90_bb_vs_cc"]},
                              "recipe": "smoke gate g4: mpm_smoke_gate.probes (C 1, 300 iterations), train_N100000_s1, "
                                        "the 5,000 + 5,000 X->bb and X->cc test jets"},
           "d0_gain_vs_pt_decile": gain, "labels": mine,
           "rule": rule(a.state, m["accuracy"], u["meantoken"]["accuracy"], m["n_jets"],
                        gain["abs_d0"]["gain_nats"], r, u["rej90"]),
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    _write(out, doc)
    print(f"EPOCH PROBE {run} state {a.state}: acc {m['accuracy']:.4f} (untrained {u['meantoken']['accuracy']:.4f}, "
          f"188-class {ref['supervised_188']['meantoken']['accuracy']:.4f}); Rej90 {r['rej90_bb_vs_cc']:.3f} "
          f"(untrained {u['rej90']['rej90_bb_vs_cc']:.3f}, 188-class {ref['supervised_188']['rej90']['rej90_bb_vs_cc']:.3f}); "
          f"|d0| gain {gain['abs_d0']['gain_nats']:.4f} nats")
    rl = doc["rule"]
    print(f"RULE state {a.state}: applies={rl['applies']} pass={rl['pass']} stop_three_seeds={rl['stop_three_seeds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

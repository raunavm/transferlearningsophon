#!/usr/bin/env python3
"""The attentive probe of attentive_probe.py fitted on 1e3, 1e4 and 1e5 labeled jets (ledger 2026-12-22 ~08:44 UTC, A).

As at full size, by the same code: the trunk and its loading, the token tap, TF32 off, the probe and its seeded
initialization, AdamW (1e-3, weight decay 1e-4), the random tenth of the training file held out (seed 1), the test jets.
What the size changes:
  updates     2,110 at every size, the full size's 10 epochs of 211
  batches     one random permutation of the training jets per pass (attentive_probe.fit's generator), cut into batches of
              min(4096, training jets). The last, smaller batch of a pass is used as it is, as at full size.
  validation  after updates 10, 20, 50, 100 and every 211; the check with the lowest validation cross-entropy is kept
The frozen trunk gives the same tokens every pass, so they are computed once per training file and kept in memory; the
test file is streamed once and every probe scored on it.

Writes <out-root>/N<N>/<model>/ with attentive_probe.py's files and keys: test_logits.npz, probe.pt, metrics.json last.
In val_curve and chosen_* an "epoch" is a pass over the training jets (update / batches per pass), beside the update.
timing: fit_s and read_train_s are this size's own, total_s its share of the pod (the pod's time over the sizes fitted in
it), so that a sum over files is the GPU time. A size with metrics.json is skipped, so a restarted pod resumes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import pathlib
import resource
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("attentive_probe", REPO / "experiments/EVAL/attentive_probe.py")
AP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AP)

SIZES = (1_000, 10_000, 100_000)
UPDATES = 2_110
CHECKS = (10, 20, 50, 100) + tuple(range(211, UPDATES + 1, 211))


def cache_tokens(model, tap, cache: dict, names: list, batch: int, chunk: int, device) -> tuple:
    """(tokens (n, P, C) float32, padding mask (n, P)) of every jet, on the CPU, padded to the inputs' length P."""
    n, p = cache[names[0]].shape[0], cache[names[0]].shape[-1]
    tokens, pads = None, torch.ones(n, p, dtype=torch.bool)
    for i in range(0, n, batch):
        tok, pad = AP.trunk_tokens(model, tap, [cache[k][i:i + batch].to(device) for k in names], chunk)
        if tokens is None:
            tokens = torch.zeros(n, p, tok.shape[2])
        tokens[i:i + batch, :tok.shape[1]] = tok.cpu()
        pads[i:i + batch, :pad.shape[1]] = pad.cpu()
    return tokens, pads


def batches(tokens, pads, y_t, rows: np.ndarray, size: int, device):
    """(tokens, padding mask, labels) of rows in order, each batch cut to its last real particle."""
    for i in range(0, rows.size, size):
        idx = torch.from_numpy(rows[i:i + size])
        pad = pads[idx]
        p = int((~pad).any(0).nonzero().max()) + 1
        yield tokens[idx, :p].to(device), pad[:, :p].to(device), y_t[idx].to(device)


def validate(probe, tokens, pads, y_t, rows, size: int, device) -> tuple:
    """(mean cross-entropy, accuracy) of the probe on rows."""
    probe.eval()
    ce, correct = 0.0, 0
    with torch.no_grad():
        for tok, pad, y in batches(tokens, pads, y_t, rows, size, device):
            z = probe(tok, pad)
            ce += float(torch.nn.functional.cross_entropy(z, y, reduction="sum"))
            correct += int((z.argmax(1) == y).sum())
    return ce / rows.size, correct / rows.size


def fit_cached(probe, tokens, pads, y_all: np.ndarray, tr: np.ndarray, va: np.ndarray, a, device, updates: int = UPDATES,
               checks=CHECKS, log=print) -> dict:
    """attentive_probe.fit on stored tokens, counted in updates: the same permutation per pass, batches and steps."""
    if max(checks) > updates or not va.size:
        raise SystemExit(f"FATAL: checks {checks} beyond {updates} updates, or no validation jets")
    opt, y_t = AP.make_optimizer(probe, a.lr, a.weight_decay), torch.from_numpy(y_all)
    size = min(a.batch_size, tr.size)
    per_pass = -(-tr.size // size)
    curve, best, best_state, losses, done, n_pass, t0 = [], None, None, [], 0, 0, time.time()
    while done < updates:
        n_pass += 1
        order = np.random.default_rng([a.seed, 2, n_pass]).permutation(tr)
        for tok, pad, y in batches(tokens, pads, y_t, order, size, device):
            losses.append(AP.train_step(probe, opt, tok, pad, y))
            done += 1
            if done in checks:
                ce, acc = validate(probe, tokens, pads, y_t, va, a.batch_size, device)
                rec = {"epoch": done / per_pass, "update": done, "train_loss_mean": float(np.mean(losses)), "val_ce": ce,
                       "val_accuracy": acc, "seconds": round(time.time() - t0, 1)}
                curve.append(rec)
                losses = []
                log(json.dumps(rec), flush=True)
                if best is None or ce < best["val_ce"]:
                    best, best_state = rec, copy.deepcopy(probe.state_dict())
            if done == updates:
                break
    probe.load_state_dict(best_state)
    return {"val_curve": curve, "chosen_epoch": best["epoch"], "chosen_update": best["update"],
            "val_ce_chosen": best["val_ce"], "val_accuracy_chosen": best["val_accuracy"], "batch_size_used": size,
            "batches_per_pass": per_pass, "last_batch_of_a_pass": int(tr.size - (per_pass - 1) * size)}


def score(model, tap, probes: dict, stream, chunk: int) -> tuple:
    """({key: float16 logits}, {key: correct, from the float32 logits}, labels) of one pass over the test stream."""
    zs, correct, ys = {k: [] for k in probes}, dict.fromkeys(probes, 0), []
    with torch.no_grad():
        for inputs, y in stream:
            tok, pad = AP.trunk_tokens(model, tap, inputs, chunk)
            for k, probe in probes.items():
                z = probe.eval()(tok, pad)
                correct[k] += int((z.argmax(1) == y).sum())
                zs[k].append(z.float().cpu().numpy().astype(np.float16))
            ys.append(y.cpu().numpy())
    return {k: np.concatenate(v) for k, v in zs.items()}, correct, np.concatenate(ys)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", required=True, type=pathlib.Path)
    ap.add_argument("--num-classes", type=int, required=True, help="the checkpoint's output layer; 0 for none")
    ap.add_argument("--num-reg", type=int, default=0)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--train", default="/data/finetune/jc2_bal/train_N{n}_s1.parquet", help="{n}: the size")
    ap.add_argument("--test", required=True, type=pathlib.Path)
    ap.add_argument("--data-config", default=str(REPO / "configs/data/JetClassII_massreg.yaml"))
    ap.add_argument("--check-labels", required=True, type=pathlib.Path)
    ap.add_argument("--out-root", required=True, type=pathlib.Path)
    # attentive_probe.py's recipe, not options
    ap.set_defaults(batch_size=4096, trunk_chunk=512, lr=1e-3, weight_decay=1e-4, val_fraction=0.1, seed=1)
    a = ap.parse_args(argv)
    out = {n: a.out_root / f"N{n}" / a.model for n in a.sizes}
    todo = [n for n in a.sizes if not (out[n] / "metrics.json").exists()]
    if not todo:
        print(f"{a.model}: every size done")
        return 0

    from weaver.utils.data.config import DataConfig
    xv = AP._load("extract_v2", "experiments/EVAL/extract_v2.py")
    ex = AP._load("extract_features", "experiments/EVAL/extract_features.py")
    tf32 = ex.strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    # the trunk, as attentive_probe.main loads it
    dc = DataConfig.load(a.data_config, load_observers=True)
    names, label_name = list(dc.input_names), dc.label_names[0]
    (tag, path), = xv.resolve_checkpoints(a.run_dir, [a.checkpoint])
    model = ex.build_model(dc, a.num_classes + a.num_reg if a.num_classes else 1)
    headless = tag in xv.HEADLESS_TAGS or a.num_classes == 0
    prov = xv.load_headless(model, path) if headless else ex.load_trunk_or_die(model, path, a.num_classes, a.num_reg)
    model = AP.freeze(model.to(device))
    tap = AP.TokenTap(model)
    before = AP.state_hash(model)
    print(f"{a.model}: {tag} = {path} on {ex.device_name(device)}, sizes {todo}", flush=True)

    probes, recs = {}, {}
    for n in todo:
        t0 = time.time()
        cache, y_all = AP.read_all([a.train.format(n=n)], a.data_config, names, label_name)
        t_read = time.time() - t0
        if y_all.min() < 0 or y_all.max() >= AP.N_CLASSES:
            raise SystemExit(f"FATAL: labels outside 0..{AP.N_CLASSES - 1}")
        isval = np.random.default_rng([a.seed, 1]).random(y_all.size) < a.val_fraction
        tr, va = np.flatnonzero(~isval), np.flatnonzero(isval)
        print(f"N={n}: read {y_all.size:,} jets in {t_read:.0f} s ({tr.size:,} train, {va.size:,} val)", flush=True)
        tokens, pads = cache_tokens(model, tap, cache, names, a.batch_size, a.trunk_chunk, device)
        del cache
        torch.manual_seed(a.seed)
        probes[n] = AP.AttentiveProbe().to(device)
        rec = fit_cached(probes[n], tokens, pads, y_all, tr, va, a, device)
        del tokens, pads
        recs[n] = {"n_read": int(y_all.size), "n_train": int(tr.size), "n_val": int(va.size), **rec,
                   "timing": {"read_train_s": round(t_read, 1), "fit_s": round(time.time() - t0 - t_read, 1)}}

    t1 = time.time()
    stream = (([X[k].to(device, non_blocking=True) for k in names], y[label_name].to(device, non_blocking=True).long())
              for X, y, _z in AP.loader([a.test], a.data_config, a.batch_size))
    logits, correct, y_test = score(model, tap, probes, stream, a.trunk_chunk)
    t_test = time.time() - t1
    if not np.array_equal(np.load(a.check_labels).astype(np.int64), y_test):
        raise SystemExit(f"FATAL: the test stream's labels differ from {a.check_labels}: not the same jets in order")
    if AP.state_hash(model) != before:
        raise SystemExit("FATAL: the frozen trunk's state changed during the fit")

    t_all = time.time() - t_start
    sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()     # noqa: E731
    for n in todo:
        rec = recs[n]
        if logits[n].shape != (y_test.size, AP.N_CLASSES) or not np.isfinite(logits[n]).all():
            raise SystemExit(f"FATAL: N={n}: test logits {logits[n].shape} for {y_test.size} jets, or not finite")
        out[n].mkdir(parents=True, exist_ok=True)
        tmp = out[n] / "test_logits.tmp.npz"
        np.savez(tmp, rows=np.arange(y_test.size, dtype=np.int64), y=y_test.astype(np.int16), logits=logits[n])
        tmp.replace(out[n] / "test_logits.npz")
        torch.save(probes[n].state_dict(), out[n] / "probe.pt")
        timing = {**rec.pop("timing"), "test_s": round(t_test, 1), "total_s": round(t_all / len(todo), 1),
                  "pod_total_s": round(t_all, 1), "sizes_in_pod": todo}
        doc = {"model": a.model, "readout": "attentive probe on the frozen particle tokens (one learned query, one "
                                             f"{AP.HEADS}-head cross-attention, LayerNorm, linear to {AP.N_CLASSES})",
               "n_nominal": n, "run_dir": str(a.run_dir), "checkpoint_tag": tag, "checkpoint": str(path),
               "checkpoint_sha256": prov["sha256"], "checkpoint_format": prov.get("format", "classifier"),
               "num_classes": a.num_classes, "num_reg": a.num_reg, "data_config": a.data_config,
               "train_file": a.train.format(n=n), "test_file": str(a.test),
               "recipe": {"optimizer": "AdamW", "lr": a.lr, "weight_decay": a.weight_decay, "batch_size": a.batch_size,
                          "epochs": UPDATES / rec["batches_per_pass"], "updates": UPDATES, "checks": list(CHECKS),
                          "val_fraction": a.val_fraction, "selection": "lowest validation CE", "seed": a.seed,
                          "trunk_chunk": a.trunk_chunk, "precision": "float32, TF32 off"},
               "probe_parameters": int(sum(p.numel() for p in probes[n].parameters())),
               "trunk_state_sha256": before, "trunk_unchanged": True, "n_test": int(y_test.size),
               "test_accuracy": correct[n] / y_test.size,
               "test_label188_sha256": hashlib.sha256(y_test.astype(np.int16).tobytes()).hexdigest(),
               "labels_checked_against": str(a.check_labels), **rec, "timing": timing,
               "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
               "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.type == "cuda" else None,
               "device": str(device), "gpu": ex.device_name(device), "tf32": tf32, "torch": torch.__version__,
               "script_sha256": sha(__file__), "attentive_probe_sha256": sha(AP.__file__)}
        tmp = out[n] / "metrics.tmp.json"
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(out[n] / "metrics.json")
        print(f"{a.model} N={n}: test accuracy {doc['test_accuracy']:.5f} (update {rec['chosen_update']})", flush=True)
    print(f"ATTENTIVE PROBE, SMALL SIZES COMPLETE: {t_all / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

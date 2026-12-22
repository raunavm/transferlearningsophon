#!/usr/bin/env python3
"""Size of the particle tokens the attentive probe reads, and how its fixed recipe trains on them (22 Dec 2026).

attentive_probe.py feeds the tokens before the first class-attention block to the probe as they are and uses one learning
rate for every model. This diagnostic asks whether that recipe trains one model's probe worse than another's. It reads
validation and training jets only, never the test set, on CPU, and writes no number the paper reads.

  scale   per model, on --n jets of the class-balanced validation file: L2 norm per real token, spread of each channel
          over the tokens, the largest channel, the participation ratio of the token covariance (how many directions carry
          the spread); the fresh probe's attention entropy (divided by the log of the particle count) and gradient norms
          on those jets; for a model with a stored probe.pt, the same of the trained probe.
  fit     the probe's own recipe and number of updates (2,110, batch 4,096) on the tokens of --fit-n jets of the 10^5-jet training
          file, a tenth held out by the probe's rule, for the input as it is (as_is), every channel standardized over the training
          tokens (standardized), and the input as it is at three times the rate (lr3e-3).

    python3 experiments/EVAL/token_scale.py --out DIR
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
V2, BAL, ATTN = "/data/results/mtx_v2", "/data/finetune/jc2_bal", pathlib.Path("/data/results/eval/v2_attn")
# {model: (run directory, classes, checkpoint)}, as scripts/build_jc2bal_jobs.py attn_models lists the stored probes'
MODELS = {**{f"mtx-l188-s{s}": (f"mtx-l188-s{s}", 188, "best70") for s in (1, 2, 3)},
          **{f"mtx-r16q1-s{s}": (f"mtx-r16q1-s{s}", 17, "best70") for s in (1, 2, 3)},
          **{f"initbn-s{s}": (f"mtx-l188-s{s}", 0, "init_bn") for s in (1, 2, 3)},
          "mtx-mpmcfm-s1-epoch10": ("mtx-mpmcfm-s1", 0, f"{V2}/mtx-mpmcfm-s1/net_epoch-9_state.pt")}
FIT = ("mtx-l188-s1", "mtx-r16q1-s1", "initbn-s1", "mtx-mpmcfm-s1-epoch10")
VARIANTS = {"as_is": (False, 1e-3), "standardized": (True, 1e-3), "lr3e-3": (False, 3e-3)}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AP = _load("attentive_probe", "experiments/EVAL/attentive_probe.py")


def trunk(name: str, dc):
    """The model loaded as attentive_probe.main loads it, and its token tap."""
    xv = _load("extract_v2", "experiments/EVAL/extract_v2.py")
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    run, k, ck = MODELS[name]
    (tag, path), = xv.resolve_checkpoints(pathlib.Path(V2) / run, [ck])
    model = ex.build_model(dc, k or 1)
    prov = xv.load_headless(model, path) if k == 0 else ex.load_trunk_or_die(model, path, k, 0)
    return AP.freeze(model), {"checkpoint": str(path), "sha256": prov["sha256"]}


def tokens(model, cache, names, rows, chunk=512):
    """(tokens (n, 128, 128) float32, padding (n, 128)) of the rows, padded positions zero."""
    tap = AP.TokenTap(model)
    out, pads = np.zeros((rows.size, 128, 128), np.float32), np.ones((rows.size, 128), bool)
    for i in range(0, rows.size, chunk):
        idx = torch.from_numpy(rows[i:i + chunk])
        t, p = AP.trunk_tokens(model, tap, [cache[k][idx] for k in names], chunk)
        out[i:i + idx.numel(), :t.shape[1]], pads[i:i + idx.numel(), :t.shape[1]] = t.numpy(), p.numpy()
    tap.close()
    return torch.from_numpy(out), torch.from_numpy(pads)


def entropy(probe, tok, pad) -> float:
    """Mean over jets and heads of the attention entropy divided by the log of the jet's particle count (1: uniform)."""
    with torch.no_grad():
        _, w = probe.attn(probe.query.expand(tok.shape[0], -1, -1), tok, tok, key_padding_mask=pad, need_weights=True,
                          average_attn_weights=False)
    w = w[:, :, 0].double().clamp(min=1e-300)
    h = -(w * w.log()).masked_fill(pad[:, None], 0.0).sum(-1)
    n = (~pad).sum(1).double()
    keep = n > 1
    return float((h[keep] / n[keep, None].log()).mean())


def gradients(probe, tok, pad, y) -> dict:
    probe.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(probe(tok, pad), y)
    loss.backward()
    out = {"loss": float(loss)}
    for part in ("query", "attn", "norm", "head"):
        ps = [p for n, p in probe.named_parameters() if n.startswith(part)]
        out[f"grad_{part}"] = math.sqrt(sum(float((p.grad.double() ** 2).sum()) for p in ps))
        out[f"weight_{part}"] = math.sqrt(sum(float((p.detach().double() ** 2).sum()) for p in ps))
    probe.zero_grad(set_to_none=True)
    return out


def scale(tok, pad) -> dict:
    x = tok[~pad].double()
    sd, mu, norm = x.std(0), x.mean(0), x.norm(dim=1)
    ev = torch.linalg.eigvalsh(torch.cov(x.T)).clamp(min=0)
    return {"tokens": int(x.shape[0]), "norm_mean": float(norm.mean()), "norm_sd": float(norm.std()),
            "rms": float((x ** 2).mean().sqrt()), "channel_sd_median": float(sd.median()), "channel_sd_min": float(sd.min()),
            "channel_sd_max": float(sd.max()), "largest_channel": int(sd.argmax()), "channel_mean_abs_max": float(mu.abs().max()),
            "share_of_variance_in_largest_channel": float(sd.max() ** 2 / (sd ** 2).sum()),
            "offset_norm": float(mu.norm()), "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum())}


def fresh(seed=1):
    torch.manual_seed(seed)
    return AP.AttentiveProbe()


def fit(tok, pad, y, tr, va, lr, updates=2110, every=211, batch=4096) -> list:
    probe = fresh()
    opt = AP.make_optimizer(probe, lr, 1e-4)
    curve, losses, step, epoch, t0 = [], [], 0, 0, time.time()
    while step < updates:
        epoch += 1
        order = np.random.default_rng([1, 2, epoch]).permutation(tr)
        for i in range(0, order.size - batch + 1, batch):
            b = torch.from_numpy(order[i:i + batch])
            losses.append(AP.train_step(probe, opt, tok[b], pad[b], y[b]))
            step += 1
            if step % every == 0 or step in (20, 50, 100):
                probe.eval()
                ce = ok = 0
                with torch.no_grad():
                    for j in range(0, va.size, batch):
                        v = torch.from_numpy(va[j:j + batch])
                        z = probe(tok[v], pad[v])
                        ce += float(torch.nn.functional.cross_entropy(z, y[v], reduction="sum"))
                        ok += int((z.argmax(1) == y[v]).sum())
                s = torch.from_numpy(va[:2048])
                curve.append({"updates": step, "train_loss_mean": float(np.mean(losses)), "val_ce": ce / va.size,
                              "val_accuracy": ok / va.size, "attention_entropy": entropy(probe, tok[s], pad[s]),
                              **{k: v for k, v in gradients(probe, tok[s], pad[s], y[s]).items() if k != "loss"},
                              "seconds": round(time.time() - t0)})
                losses = []
            if step == updates:
                break
    return curve


def save(path, doc):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(path)


def run_scale(a, dc, names, label, tf32) -> None:
    cache, y = AP.read_all([f"{BAL}/val.parquet"], a.data_config, names, label)
    rows = np.sort(np.random.default_rng(22).choice(y.size, a.n, replace=False))
    yv, doc = torch.from_numpy(y[rows]), {"file": f"{BAL}/val.parquet", "jets": int(a.n), "tf32": tf32, "models": {}}
    for name in MODELS:
        t0 = time.time()
        model, prov = trunk(name, dc)
        tok, pad = tokens(model, cache, names, rows)
        rec = {**prov, **scale(tok, pad), "fresh_probe": {"attention_entropy": entropy(fresh(), tok, pad),
                                                          **gradients(fresh(), tok, pad, yv)}}
        if (ATTN / name / "probe.pt").exists():
            p = fresh()
            p.load_state_dict(torch.load(ATTN / name / "probe.pt", map_location="cpu", weights_only=True))
            rec["stored_probe"] = {"attention_entropy": entropy(p.eval(), tok, pad), **gradients(p, tok, pad, yv)}
        doc["models"][name] = rec
        save(a.out / "scale.json", doc)
        print(name, json.dumps(rec), round(time.time() - t0), "s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--fit-n", type=int, default=60000, help="jets of the 10^5-jet training file the fits use (CPU time)")
    ap.add_argument("--part", choices=("all", "fit"), default="all")
    ap.add_argument("--data-config", default=str(REPO / "configs/data/JetClassII_massreg.yaml"))
    ap.add_argument("--fit-models", nargs="+", choices=FIT, default=list(FIT))
    a = ap.parse_args(argv)
    tf32 = _load("extract_features", "experiments/EVAL/extract_features.py").strict_fp32()
    from weaver.utils.data.config import DataConfig
    dc = DataConfig.load(a.data_config, load_observers=True)
    names, label = list(dc.input_names), dc.label_names[0]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.part == "all":
        run_scale(a, dc, names, label, tf32)
    cache, y = AP.read_all([f"{BAL}/train_N100000_s1.parquet"], a.data_config, names, label)
    keep = np.sort(np.random.default_rng(23).choice(y.size, min(a.fit_n, y.size), replace=False))
    cache, y = {k: v[torch.from_numpy(keep)] for k, v in cache.items()}, y[keep]
    isval = np.random.default_rng([1, 1]).random(y.size) < 0.1
    tr, va, yt = np.flatnonzero(~isval), np.flatnonzero(isval), torch.from_numpy(y)
    for name in a.fit_models:
        t0 = time.time()
        model, prov = trunk(name, dc)
        tok, pad = tokens(model, cache, names, np.arange(y.size))
        print(name, "tokens", round(time.time() - t0), "s", flush=True)
        doc = {**prov, "tf32": tf32, "n_train": int(tr.size), "n_val": int(va.size), "curves": {}}
        ntok = (~pad[tr]).sum().double()
        mu = sum(tok[tr[i:i + 4096]].double().sum((0, 1)) for i in range(0, tr.size, 4096)) / ntok
        var = sum(((tok[tr[i:i + 4096]].double() - mu) ** 2).masked_fill(pad[tr[i:i + 4096]].unsqueeze(-1), 0).sum((0, 1))
                  for i in range(0, tr.size, 4096)) / ntok
        for v in ("as_is", "lr3e-3", "standardized"):   # standardized last: it rescales the tokens in place
            std, lr = VARIANTS[v]
            if std:
                tok.sub_(mu.float()).div_(var.sqrt().clamp(min=1e-8).float()).masked_fill_(pad.unsqueeze(-1), 0.0)
            doc["curves"][v] = fit(tok, pad, yt, tr, va, lr)
            save(a.out / f"fit_{name}.json", doc)
            print(name, v, json.dumps(doc["curves"][v][-1]), flush=True)
        del tok, pad
    print("TOKEN SCALE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

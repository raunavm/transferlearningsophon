#!/usr/bin/env python3
"""Attentive probe on the frozen particle tokens, the same readout for every model (debate must-do 3; ledger
2026-12-18 ~22:0x item 3; docs/ops/ssl_downstream_plan_1218.txt A6 and section 2).

Trunk: the pretrained network loaded exactly as extract_v2.py loads it (same data config, resolve_checkpoints:
'best70' for trained runs, the SSL runs included; 'init' / 'init_bn' for the untrained network; load_headless for a
checkpoint without an output layer, load_trunk_or_die otherwise), TF32 off (extract_features.strict_fp32). Frozen:
eval mode (BatchNorm statistics and dropout fixed), requires_grad False, forward under torch.no_grad; its state is
hashed before and after training and must not change.

Readout input: the per-particle tokens after the last particle-attention block, where the first class-attention
block reads them (a forward pre-hook on mod.cls_blocks[0], the tap of extract_v2.PooledTap), so before the class
attention and the final norm, with the padding mask. Padded positions are zeroed and masked as keys.

Probe: one learned query, one multi-head cross-attention layer (8 heads, width 128), LayerNorm, linear layer to the
188 JetClass-II classes. AdamW (lr 1e-3, weight decay 1e-4, batch 4,096: the MLP probe's recipe, Appendix B),
constant rate, a fixed number of epochs; a random tenth of the training file held out for validation; the epoch
with the lowest validation cross-entropy is kept and scored on the class-balanced test set.

The training inputs are read once through weaver (as extract_v2 reads them) and kept in memory; the trunk runs on
them every epoch (the tokens, 1e6 x 128 x 128, are not cached). The test file is streamed once, in file order, so
its rows are the linear probes' test rows (--check-labels compares the labels with a stored label188.npy).

Writes to --out: test_logits.npz (rows int64, y int16, logits float16 [n, 188]; storage, 18 Dec), probe.pt (the kept probe's
state) and metrics.json (last, the completion marker).

    python3 experiments/EVAL/attentive_probe.py --model mtx-l188-s1 --run-dir /data/results/mtx_v2/mtx-l188-s1 \\
        --num-classes 188 --checkpoint best70 --train /data/finetune/jc2_bal/train_N1000000_s1.parquet \\
        --test /data/finetune/jc2_bal/test.parquet --out /data/results/eval/v2_attn/mtx-l188-s1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import pathlib
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
N_CLASSES = 188
WIDTH, HEADS = 128, 8


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class AttentiveProbe(torch.nn.Module):
    """One learned query cross-attending to the particle tokens, LayerNorm, linear layer."""

    def __init__(self, dim: int = WIDTH, heads: int = HEADS, n_classes: int = N_CLASSES):
        super().__init__()
        self.query = torch.nn.Parameter(torch.zeros(1, 1, dim))
        torch.nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = torch.nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = torch.nn.LayerNorm(dim)
        self.head = torch.nn.Linear(dim, n_classes)

    def forward(self, tokens, padding_mask):
        """tokens (N, P, C), padding_mask (N, P) True on padded particles -> logits (N, classes)."""
        q = self.query.expand(tokens.shape[0], -1, -1)
        z, _ = self.attn(q, tokens, tokens, key_padding_mask=padding_mask, need_weights=False)
        return self.head(self.norm(z[:, 0]))


def batch_first(x, padding_mask, x_cls):
    """(tokens (N, P, C), padding mask (N, P) bool) from the first class-attention block's input, in either weaver
    layout: 0.4.17 (the image) passes x sequence-first (P, N, C) with the class token (1, N, C), later weavers
    batch-first (N, P, C) with (N, 1, C) (as extract_v2.pooled_mean)."""
    n, p = padding_mask.shape
    if tuple(x_cls.shape[:2]) == (1, n) and tuple(x.shape[:2]) == (p, n):
        x = x.transpose(0, 1)
    elif not (tuple(x_cls.shape[:2]) == (n, 1) and tuple(x.shape[:2]) == (n, p)):
        raise SystemExit(f"FATAL: class-attention input {tuple(x.shape)} with class token {tuple(x_cls.shape)} "
                         f"fits neither layout of padding mask {(n, p)}")
    return x, padding_mask.bool()


class TokenTap:
    """The particle tokens where the first class-attention block reads them (forward pre-hook)."""

    def __init__(self, model):
        self.buf = None
        mod = getattr(model, "mod", model)
        self.handle = mod.cls_blocks[0].register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, _module, args, kwargs):
        x, pad = batch_first(args[0], kwargs["padding_mask"], kwargs["x_cls"])
        self.buf = (x.detach().float(), pad.detach())

    def close(self):
        self.handle.remove()


def freeze(model):
    """Eval mode (BatchNorm statistics, dropout and the trimmer's eval path) and no gradients, for good."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def state_hash(model) -> str:
    """sha256 over every parameter and persistent buffer (BatchNorm running statistics included), except the
    sequence trimmer's call counter (its warm-up count, which every forward advances whatever the mode)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if k.endswith("trimmer._counter"):
            continue
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def trunk_tokens(model, tap: TokenTap, inputs: list, chunk: int):
    """Tokens (N, P, C) and padding mask (N, P) of one batch, the trunk run in chunks of `chunk` jets under no_grad.
    Each chunk is trimmed to its own longest jet; shorter chunks are padded (mask True) to the batch's longest.
    Padded positions are zeroed: the particle-attention blocks write them (masked as keys, not as queries)."""
    toks, pads = [], []
    with torch.no_grad():
        for i in range(0, inputs[0].shape[0], chunk):
            tap.buf = None
            model(*[x[i:i + chunk] for x in inputs])
            if tap.buf is None:
                raise SystemExit("FATAL: the token tap did not fire")
            toks.append(tap.buf[0])
            pads.append(tap.buf[1])
    p = max(t.shape[1] for t in toks)
    tok = torch.cat([torch.nn.functional.pad(t, (0, 0, 0, p - t.shape[1])) for t in toks])
    pad = torch.cat([torch.nn.functional.pad(m, (0, p - m.shape[1]), value=True) for m in pads])
    if bool(pad.all(1).any()):
        raise SystemExit("FATAL: a jet without a real particle")
    return tok.masked_fill(pad.unsqueeze(-1), 0.0), pad


def train_step(probe, opt, tokens, pad, y) -> float:
    probe.train()
    opt.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(probe(tokens, pad), y)
    loss.backward()
    opt.step()
    return float(loss)


def make_optimizer(probe, lr: float, wd: float):
    return torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)


def evaluate(model, tap, probe, batches, chunk: int, keep: bool = False):
    """(summed cross-entropy, correct, n, logits float32, labels) over batches of (inputs, labels tensor); logits
    and labels None unless keep."""
    probe.eval()
    ce, correct, n, zs, ys = 0.0, 0, 0, [], []
    with torch.no_grad():
        for inputs, y in batches:
            tok, pad = trunk_tokens(model, tap, inputs, chunk)
            z = probe(tok, pad)
            ce += float(torch.nn.functional.cross_entropy(z, y, reduction="sum"))
            correct += int((z.argmax(1) == y).sum())
            n += int(y.numel())
            if keep:
                zs.append(z.float().cpu().numpy())
                ys.append(y.cpu().numpy())
    return ce, correct, n, (np.concatenate(zs) if keep else None), (np.concatenate(ys) if keep else None)


def fit(model, tap, probe, cache: dict, names: list, y_all: np.ndarray, tr: np.ndarray, va: np.ndarray, a,
        device, log=print) -> dict:
    """Train for a.epochs on rows tr of the in-memory inputs, validate on rows va after each epoch; returns the
    record and leaves the probe at the epoch with the lowest validation cross-entropy."""
    opt = make_optimizer(probe, a.lr, a.weight_decay)
    y_t = torch.from_numpy(y_all)

    def batches(rows):
        for i in range(0, rows.size, a.batch_size):
            idx = torch.from_numpy(rows[i:i + a.batch_size])
            yield ([cache[k][idx].to(device, non_blocking=True) for k in names],
                   y_t[idx].to(device, non_blocking=True))

    curve, best, best_state = [], None, None
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        order = np.random.default_rng([a.seed, 2, epoch]).permutation(tr)
        losses = []
        for inputs, y in batches(order):
            tok, pad = trunk_tokens(model, tap, inputs, a.trunk_chunk)
            losses.append(train_step(probe, opt, tok, pad, y))
        t1 = time.time()
        ce, correct, n, _, _ = evaluate(model, tap, probe, batches(va), a.trunk_chunk)
        rec = {"epoch": epoch, "train_loss_mean": float(np.mean(losses)), "val_ce": ce / n,
               "val_accuracy": correct / n, "train_seconds": round(t1 - t0, 1),
               "val_seconds": round(time.time() - t1, 1)}
        curve.append(rec)
        log(json.dumps(rec), flush=True)
        if best is None or rec["val_ce"] < best["val_ce"]:
            best, best_state = rec, copy.deepcopy(probe.state_dict())
    probe.load_state_dict(best_state)
    return {"val_curve": curve, "chosen_epoch": best["epoch"], "val_ce_chosen": best["val_ce"],
            "val_accuracy_chosen": best["val_accuracy"]}


def loader(files, data_config: str, batch: int):
    """weaver's test-mode stream, as extract_v2 reads it: one file at a time, in order, one worker."""
    from weaver.utils.dataset import SimpleIterDataset
    ds = SimpleIterDataset({"_": [str(f) for f in files]}, data_config, for_training=False, fetch_by_files=True, fetch_step=1,
                           name="attentive_probe")
    return torch.utils.data.DataLoader(ds, batch_size=batch, drop_last=False, num_workers=1, pin_memory=True,
                                       persistent_workers=False)


def read_all(files, data_config: str, names: list, label_name: str) -> tuple[dict, np.ndarray]:
    """Every jet's inputs (float32 CPU tensors, one per input name) and labels, in stream order."""
    parts, ys = {k: [] for k in names}, []
    for X, y, _z in loader(files, data_config, 4096):
        for k in names:
            parts[k].append(X[k].float().numpy())
        ys.append(y[label_name].cpu().numpy().astype(np.int64))
    cache = {}
    for k in names:
        cache[k] = torch.from_numpy(np.concatenate(parts.pop(k)))
    return cache, np.concatenate(ys)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the model's id, for the record (e.g. mtx-l188-s1, initbn-s1)")
    ap.add_argument("--run-dir", required=True, type=pathlib.Path)
    ap.add_argument("--num-classes", type=int, required=True, help="the checkpoint's output layer; 0 for none")
    ap.add_argument("--num-reg", type=int, default=0)
    ap.add_argument("--checkpoint", required=True, help="best70, init, init_bn, ... (extract_v2.resolve_checkpoints)")
    ap.add_argument("--train", required=True, type=pathlib.Path)
    ap.add_argument("--test", required=True, type=pathlib.Path)
    ap.add_argument("--data-config", default=str(REPO / "configs/data/JetClassII_massreg.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--trunk-chunk", type=int, default=512, help="jets per trunk forward (extract_v2's batch)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check-labels", type=pathlib.Path, default=None,
                    help="a label188.npy the test stream's labels must equal (the linear probes' test rows)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    if (a.out / "metrics.json").exists():
        print(f"{a.out}/metrics.json exists")
        return 0

    from weaver.utils.data.config import DataConfig
    xv = _load("extract_v2", "experiments/EVAL/extract_v2.py")
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    tf32 = ex.strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    # the trunk, exactly as extract_v2.main loads it
    dc = DataConfig.load(a.data_config, load_observers=True)
    names, label_name = list(dc.input_names), dc.label_names[0]
    (tag, path), = xv.resolve_checkpoints(a.run_dir, [a.checkpoint])
    model = ex.build_model(dc, a.num_classes + a.num_reg if a.num_classes else 1)
    headless = tag in xv.HEADLESS_TAGS or a.num_classes == 0
    prov = xv.load_headless(model, path) if headless else ex.load_trunk_or_die(model, path, a.num_classes, a.num_reg)
    model = freeze(model.to(device))
    tap = TokenTap(model)
    before = state_hash(model)
    print(f"{a.model}: {tag} = {path} on {ex.device_name(device)}", flush=True)

    t0 = time.time()
    cache, y_all = read_all([a.train], a.data_config, names, label_name)
    t_read = time.time() - t0
    if y_all.min() < 0 or y_all.max() >= N_CLASSES:
        raise SystemExit(f"FATAL: labels outside 0..{N_CLASSES - 1}")
    rows = np.arange(y_all.size)
    isval = np.random.default_rng([a.seed, 1]).random(y_all.size) < a.val_fraction
    tr, va = rows[~isval], rows[isval]
    print(f"read {y_all.size:,} training jets in {t_read:.0f} s ({tr.size:,} train, {va.size:,} val)", flush=True)

    torch.manual_seed(a.seed)
    probe = AttentiveProbe().to(device)
    rec = fit(model, tap, probe, cache, names, y_all, tr, va, a, device)
    t_fit = time.time() - t0 - t_read
    del cache

    t1 = time.time()

    def test_batches():
        for X, y, _z in loader([a.test], a.data_config, a.batch_size):
            yield ([X[k].to(device, non_blocking=True) for k in names],
                   y[label_name].to(device, non_blocking=True).long())
    _ce, correct, n_test, logits, y_test = evaluate(model, tap, probe, test_batches(), a.trunk_chunk, keep=True)
    t_test = time.time() - t1
    if logits.shape != (n_test, N_CLASSES):
        raise SystemExit(f"FATAL: test logits {logits.shape} for {n_test} jets")
    if a.check_labels is not None and not np.array_equal(np.load(a.check_labels).astype(np.int64), y_test):
        raise SystemExit(f"FATAL: the test stream's labels differ from {a.check_labels}: not the same jets in order")
    if state_hash(model) != before:
        raise SystemExit("FATAL: the frozen trunk's state changed during the fit")

    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "test_logits.tmp.npz"
    np.savez(tmp, rows=np.arange(n_test, dtype=np.int64), y=y_test.astype(np.int16), logits=logits.astype(np.float16))
    tmp.replace(a.out / "test_logits.npz")
    torch.save(probe.state_dict(), a.out / "probe.pt")
    t_all = time.time() - t_start
    jet_passes = a.epochs * y_all.size
    doc = {"model": a.model, "readout": "attentive probe on the frozen particle tokens (one learned query, one "
                                         f"{HEADS}-head cross-attention, LayerNorm, linear to {N_CLASSES})",
           "run_dir": str(a.run_dir), "checkpoint_tag": tag, "checkpoint": str(path),
           "checkpoint_sha256": prov["sha256"], "checkpoint_format": prov.get("format", "classifier"),
           "num_classes": a.num_classes, "num_reg": a.num_reg, "data_config": a.data_config,
           "train_file": str(a.train), "test_file": str(a.test),
           "recipe": {"optimizer": "AdamW", "lr": a.lr, "weight_decay": a.weight_decay, "batch_size": a.batch_size,
                      "epochs": a.epochs, "val_fraction": a.val_fraction, "selection": "lowest validation CE",
                      "seed": a.seed, "trunk_chunk": a.trunk_chunk, "precision": "float32, TF32 off"},
           "probe_parameters": int(sum(p.numel() for p in probe.parameters())),
           "trunk_state_sha256": before, "trunk_unchanged": True,
           "n_read": int(y_all.size), "n_train": int(tr.size), "n_val": int(va.size), "n_test": int(n_test),
           "test_accuracy": correct / n_test,
           "test_accuracy_stored": float((logits.astype(np.float16).argmax(1) == y_test).mean()),      # what the bootstrap reads
           "test_label188_sha256": hashlib.sha256(y_test.astype(np.int16).tobytes()).hexdigest(),
           "labels_checked_against": None if a.check_labels is None else str(a.check_labels),
           **rec,
           "timing": {"read_train_s": round(t_read, 1), "fit_s": round(t_fit, 1), "test_s": round(t_test, 1),
                      "total_s": round(t_all, 1), "read_jets_per_s": round(y_all.size / t_read, 1),
                      "fit_jet_passes_per_s": round(jet_passes / t_fit, 1),
                      "test_jets_per_s": round(n_test / t_test, 1)},
           "device": str(device), "gpu": ex.device_name(device), "tf32": tf32, "torch": torch.__version__,
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    tmp = a.out / "metrics.tmp.json"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(a.out / "metrics.json")
    print(f"{a.model}: test accuracy {doc['test_accuracy']:.5f} (epoch {rec['chosen_epoch']}), {t_all / 3600:.2f} h")
    print("ATTENTIVE PROBE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

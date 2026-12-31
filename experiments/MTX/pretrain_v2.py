#!/usr/bin/env python3
"""v2 pretraining driver for weaver 0.4.17 (audit 2026-09-29, items 1-3).

v1 ran weaver's own `train.py:_main` through experiments/E1/seed_weaver.py.
The audit found (B1, B4, Strand C):
  * the data order and the dropout masks restart from their epoch-0 state at
    every resume, because nothing was derived from the epoch number and weaver
    restores only model and optimizer (weaver train.py:488-500, 822-826);
  * the Lookahead slow weights (Lookahead.state_dict returns only RAdam's
    state, lookahead.py:59-64, and load_state_dict resets the slow weights to
    the fast ones), the AMP GradScaler (created fresh, train.py:811) and
    SequenceTrimmer's warm-up counter (module state outside state_dict) reset
    at every resume;
  * two of the four recorded seeds were inert, and the class token was drawn
    after the output layer, so its value depended on the vocabulary size
    (weaver ParticleTransformer.py:528-529);
  * validation read a rotating reweighted draw from 335 files, so no two epochs
    validated on the same jets, and the best-validation copy was reset by
    every resume (train.py:806);
  * the loader read 5 whole files of one family at a time (stream_v2.py).

This driver keeps weaver's model, loss, optimizer, schedule and data
preprocessing, and replaces the loop around them:
  * trunk_init seeds every trunk tensor (class token included) through a
    trunk-only build; head_init seeds the rest (output layer, mass node, or
    the self-supervised decoder). Neither depends on the output width.
  * data_sampling seeds stream_v2's per-epoch, per-worker, per-fetch draws.
  * dropout reseeds torch, numpy and python at the start of every epoch from
    (dropout seed, epoch): dropout masks, SequenceTrimmer's random trimming and
    the self-supervised masks. Validation reseeds from a fixed value.
  * each epoch writes <out>/metrics/epoch-EEE.json, <out>/stream/epoch-EEE.json,
    net_epoch-E_state.pt and, LAST, net_epoch-E_resume.pt (model, RAdam,
    Lookahead slow weights and counter, GradScaler, scheduler, trimmer counters,
    best-so-far). A restart resumes from the newest complete epoch.
  * the best epoch on the fixed validation sample is copied to
    net_best_epoch_state.pt; --keep-checkpoints decides what else stays
    (window: the best epoch, EARLY_KEEP, the last ten epochs, the newest resume file).
  * a gradient diagnostic on one fixed batch of validation jets with the training class
    mix (diag_batch, grad_diag) is recorded at initialisation, every epoch, and every
    --log-every steps in epochs 0-4. It leaves the weights, the optimizer and the streams
    bitwise unchanged.
  * the run ends with best_window_epoch.json (the first maximum of the selection
    metric within the last ten epochs), the weight average, and DONE.
    experiments/MTX/finalize_v2.py redoes that end step for a run whose epochs all
    finished.
Exit codes: EXIT_RETRY (a non-finite loss: the attempt failed, a retry resumes from
the last complete epoch), EXIT_NO_GPU (--device cuda without a usable GPU, nothing
written), EXIT_HALT (do not retry: recipe mismatch, sidecar).

Run (in the job spec):
  python3 experiments/MTX/pretrain_v2.py --seed S --out /data/results/mtx_v2/RUN \\
      --data-train Res2P:... Res34P:... QCD:... --data-val <25 files> \\
      --data-config configs/arms/ARM.yaml --network-config experiments/MTX/ParT_sophon_arch_mtx.py \\
      -o num_classes K -o fc_params '[(512,0.1)]' --use-amp --batch-size 512 --start-lr 5e-4 \\
      --num-epochs 80 --samples-per-epoch 10240000 --num-workers 5 --fetch-step 1.0 --data-split-num 200
  plus --mass-lambda 5.0 (mass arch), --mpm [--mpm-mask-rate R] (self-supervised arch) or --gen-match 0.5
  --gen-match-s 0.4 (configs/arms/gen, ParT_sophon_arch_gen.py: labels and matching to the generator particles).
"""
from __future__ import annotations

import argparse
import ast
import copy
import glob
import hashlib
import inspect
import json
import math
import os
import pathlib
import random
import shutil
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

EXIT_HALT = 42          # the job's pod failure policy fails the Job on this code
EXIT_RETRY = 3          # a non-finite training loss: a counted failure that may be retried
EXIT_NO_GPU = 4         # --device cuda and no usable GPU: a fault of the node, not of the run
_MASK63 = (1 << 63) - 1
OBJECTIVES = ("classification", "mass", "mpm", "genmatch")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--data-train", nargs="+", required=True, help="family:path ...")
    ap.add_argument("--data-val", nargs="+", required=True)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--extra-selection", default=None,
                    help="ANDed onto the config's selection for training and validation, "
                         "after the reweighting histograms (weaver's --extra-selection)")
    ap.add_argument("--network-config", required=True)
    ap.add_argument("-o", "--network-option", nargs=2, action="append", default=[])
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--start-lr", type=float, default=5e-4)
    ap.add_argument("--num-epochs", type=int, default=80)
    ap.add_argument("--samples-per-epoch", type=int, required=True)
    ap.add_argument("--num-workers", type=int, default=5)
    ap.add_argument("--fetch-step", type=float, default=1.0)
    ap.add_argument("--data-split-num", type=int, default=200)
    ap.add_argument("--data-fraction", type=float, default=1.0,
                    help="1/k: each epoch reads a random 1/k of every file, all rows once per k epochs")
    ap.add_argument("--data-windows", type=int, default=None,
                    help="k, in place of --data-fraction 1/k: the same windows in integer arithmetic "
                         "(stream_v2.window_of); recorded as data_fraction 1/k and data_windows k")
    ap.add_argument("--optimizer", default="ranger", choices=["ranger"])
    ap.add_argument("--lr-scheduler", default="flat+decay", choices=["flat+decay"])
    ap.add_argument("--mass-lambda", type=float, default=None)
    ap.add_argument("--mpm", action="store_true")
    ap.add_argument("--mpm-mask-rate", type=float, default=None)
    ap.add_argument("--gen-match", type=float, default=None,
                    help="weight of the matching loss beside the cross-entropy (experiments/MTX/gen_match.py)")
    ap.add_argument("--gen-match-s", type=float, default=None,
                    help="target weight of other jets of the same class relative to the jet's own particles")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="end with exit 0 once this epoch's records are written (not part of the recipe: the same "
                         "command without it resumes the same run; the flow-matching smoke is run 1's first epochs)")
    ap.add_argument("--keep-checkpoints", default="all", choices=["all", "states", "window"],
                    help="all: every epoch's state and resume files (default, ~46 MB per epoch). "
                         "states: every state file and the newest resume file (~9 MB per epoch). "
                         "window: the best epoch, the epochs in EARLY_KEEP, the last ten epochs "
                         "and the newest resume file.")
    ap.add_argument("--select-on", default="acc", choices=["acc", "head_top1_acc"],
                    help="best-validation metric (first maximum): acc = top-1 weighted by the training "
                         "reweighting weights, Sophon's rule (draft A8, default); head_top1_acc = "
                         "unweighted top-1 on the fixed sample. Both are recorded every epoch. "
                         "Self-supervised: -val.loss.")
    ap.add_argument("--deterministic", action="store_true",
                    help="torch.use_deterministic_algorithms (smoke and numerics checks)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--log-every", type=int, default=2000)
    ap.add_argument("--fast", type=int, default=0, choices=[0, 1, 2],
                    help="flow-matching run only: the same training step made faster, on this many GPUs "
                         "(experiments/MTX/ssl_fast.py; not part of the recipe, recorded in every epoch's metrics)")
    return ap


# ---------------------------------------------------------------- seeds
def epoch_seed(sub_seed: int, tag: str, epoch: int) -> int:
    """A 63-bit seed for (stream sub-seed, tag, epoch), stable across processes."""
    d = hashlib.sha256(f"seed-stream|v2|{sub_seed}|{tag}|{epoch}".encode()).digest()
    return int.from_bytes(d[:8], "big") & _MASK63


def seed_all(value: int) -> None:
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value % 2 ** 32)
    torch.manual_seed(value)           # every CUDA device too


# ---------------------------------------------------------------- model
def _import(path: str, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def part_of(model):
    """The ParticleTransformer inside a classifier wrapper or an MPMNet."""
    import torch
    wrapper = model.trunk if isinstance(getattr(model, "trunk", None), torch.nn.Module) else model
    return wrapper.mod


def build_model(network_config: str, data_config, options: dict, seeds: dict):
    """Build the arch's model with the trunk from trunk_init and the rest from
    head_init. Returns (model, loss_func)."""
    from weaver.nn.model.ParticleTransformer import ParticleTransformer
    module = _import(network_config, "_network_module")
    seed_all(seeds["head_init"])
    model, _ = module.get_model(data_config, **copy.deepcopy(options))
    part = part_of(model)
    keys = set(inspect.signature(ParticleTransformer.__init__).parameters) - {"self", "kwargs"}
    trunk_opts = {k: v for k, v in options.items() if k in keys and k not in ("num_classes", "fc_params")}
    base = _import(str(HERE / "ParT_sophon_arch_mtx.py"), "_trunk_only_arch")
    seed_all(seeds["trunk_init"])
    ref, _ = base.get_model(data_config, num_classes=None, fc_params=None, **trunk_opts)
    if ref.mod.fc is not None:
        raise RuntimeError("trunk-only build carries an output layer")
    missing, unexpected = part.load_state_dict(ref.mod.state_dict(), strict=False)
    if unexpected or any(not k.startswith("fc.") for k in missing):
        raise RuntimeError(f"trunk copy mismatch: missing={missing} unexpected={unexpected}")
    loss_func = module.get_loss(data_config, **copy.deepcopy(options))
    return model, loss_func


def trunk_state(model) -> dict:
    return {k: v for k, v in part_of(model).state_dict().items() if not k.startswith("fc.")}


def trimmer_counters(model) -> dict:
    return {n: m._counter for n, m in model.named_modules() if type(m).__name__ == "SequenceTrimmer"}


def set_trimmer_counters(model, counters: dict) -> None:
    mods = dict(model.named_modules())
    for n, c in counters.items():
        mods[n]._counter = c


# ---------------------------------------------------------------- optimizer
def make_optimizer(model, lr: float, num_epochs: int):
    """weaver 0.4.17 train.py optim() for `--optimizer ranger --lr-scheduler
    flat+decay` with no --optimizer-option: Ranger over model.parameters() and
    MultiStepLR over the last 30% of the epochs down to 1% of the rate."""
    import torch
    from weaver.utils.nn.optimizer.ranger import Ranger
    opt = Ranger(model.parameters(), lr=lr)
    n_decay = max(1, int(num_epochs * 0.3))
    milestones = list(range(num_epochs - n_decay, num_epochs))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.01 ** (1.0 / n_decay))
    return opt, sched


def optimizer_state(opt) -> dict:
    """RAdam's state (what weaver saved) plus the Lookahead state it did not."""
    params = [p for g in opt.optimizer.param_groups for p in g["params"]]
    return {"inner": opt.state_dict(),
            "slow": [opt.state[p]["cached_params"].detach().clone() for p in params],
            "step_counter": opt.step_counter, "alpha": opt.alpha, "k": opt.k}


def load_optimizer_state(opt, st: dict) -> None:
    opt.load_state_dict(st["inner"])          # Lookahead.reset(): slow := fast
    params = [p for g in opt.optimizer.param_groups for p in g["params"]]
    if len(params) != len(st["slow"]):
        raise RuntimeError("slow-weight count does not match the model")
    for p, s in zip(params, st["slow"]):
        opt.state[p]["cached_params"].copy_(s)
    opt.step_counter = st["step_counter"]


# ---------------------------------------------------------------- objectives
MPM_GATE_ROWS = 500_000      # dropped particles kept at validation for the predict-the-mean smoke gate
MPM_GATE_STRIDE = 80        # every 80th dropped particle: ~41M per validation pass -> ~0.5M over the whole set
class Objective:
    """The training loss of one arm and its validation metrics. The train step
    is weaver 0.4.17's train_classification step (utils/nn/tools.py), the hybrid
    step of hybrid_mass.py, or the MPM step of mpm.py, unchanged."""

    def __init__(self, kind, data_config, loss_func, model, lam=None, native_map=None,
                 select_on="acc", match=None):
        self.select_on = select_on
        if kind == "genmatch":
            self.beta, self.s = match
            self.match_loss = _import(str(HERE / "gen_match.py"), "_gen_match_v2").match_loss
        import torch
        self.kind, self.cfg, self.loss_func, self.lam = kind, data_config, loss_func, lam
        self.label = data_config.label_names[0] if kind in ("classification", "genmatch") else None
        if kind == "mass":
            self.hm = _import(str(HERE / "hybrid_mass.py"), "_hybrid_mass_v2")
            self.k = self.hm.num_cls(model)
            self.label = self.hm.LABEL_CLS
        self.qcd_cls = None
        if kind != "mpm" and native_map is not None:
            self.qcd_cls = torch.tensor(sorted(set(native_map[161:].tolist())), dtype=torch.long)
        # the flow-matching model (experiments/MTX/mpm_cfm.py, loaded by its network config only) computes its own
        # terms and validation records; every other model takes the branches below unchanged
        self.cfm = model if getattr(model, "objective_name", None) == "mpm_cfm" else None

    def train_loss(self, model, inputs, y, dev):
        """-> (loss, {name: detached scalar tensor}, n_correct or None)"""
        if self.kind == "classification":
            label = y[self.label].long().to(dev)
            out = model(*inputs)
            loss = self.loss_func(out, label)
            return loss, {"loss": loss.detach()}, (out.argmax(1) == label).sum()
        if self.kind == "genmatch":
            label = y[self.label].long().to(dev)
            out, z_jet, z_gen = model(*inputs)
            lc = self.loss_func(out, label)
            lm, hits = self.match_loss(z_jet, z_gen, label, self.s)
            loss = lc + self.beta * lm
            return loss, {"loss": loss.detach(), "loss_cls": lc.detach(), "loss_match": lm.detach(),
                          "match_top1": hits.double() / len(label)}, (out.argmax(1) == label).sum()
        if self.kind == "mass":
            out = model(*inputs)
            loss, lc, lr_, logits, label = self.hm.hybrid_loss(self.loss_func, out, y, self.k, self.lam, dev)
            return loss, {"loss": loss.detach(), "loss_cls": lc.detach(), "loss_reg": lr_.detach()}, \
                (logits.argmax(1) == label).sum()
        if getattr(self, "cfm", None) is not None:
            return model.train_loss(*inputs)
        net = model
        pc, pi, tc, ti = model(*inputs)
        loss, lc, li = net.loss(pc, pi, tc, ti)
        return loss, {"loss": loss.detach(), "loss_l1": lc.detach(), "loss_ce": li.detach()}, None

    def grad_terms(self, model, inputs, y, dev) -> dict:
        """The terms of the training loss as they enter it (weights applied), with their
        graphs, for the gradient diagnostic: {name: scalar}, summing to the loss."""
        if self.kind == "classification":
            return {"loss_cls": self.loss_func(model(*inputs), y[self.label].long().to(dev))}
        if self.kind == "genmatch":
            label = y[self.label].long().to(dev)
            out, z_jet, z_gen = model(*inputs)
            return {"loss_cls": self.loss_func(out, label),
                    "beta_loss_match": self.beta * self.match_loss(z_jet, z_gen, label, self.s)[0]}
        if self.kind == "mass":
            _, lc, lr_, _, _ = self.hm.hybrid_loss(self.loss_func, model(*inputs), y, self.k, self.lam, dev)
            return {"loss_cls": lc, "lambda_loss_reg": self.lam * lr_}
        if getattr(self, "cfm", None) is not None:
            return model.grad_terms(*inputs)
        _, lc, li = model.loss(*model(*inputs))
        return {"loss_l1": lc, "id_weight_loss_ce": model.id_weight * li}

    def val_batch(self, model, inputs, y, Z, dev, acc: dict):
        import torch
        import torch.nn.functional as F
        if self.kind == "mpm":
            if getattr(self, "cfm", None) is not None:
                return model.val_batch(inputs, Z, dev, acc)
            pc, pi, tc, ti = model(*inputs)
            loss, lc, li = model.loss(pc, pi, tc, ti)
            for k, v in (("loss", loss), ("loss_l1", lc), ("loss_ce", li)):
                acc[k] = acc.get(k, 0.0) + v.double()
            acc["id_correct"] = acc.get("id_correct", 0) + (pi.argmax(1) == ti).sum()
            acc["n_drop"] = acc.get("n_drop", 0) + ti.shape[0]
            acc["batches"] = acc.get("batches", 0) + 1
            acc["n"] = acc.get("n", 0) + inputs[0].shape[0]
            # label-free smoke gates (user 18 Dec): the ID classes and per-class hits of every dropped particle,
            # and every MPM_GATE_STRIDE-th dropped particle's targets and predictions (up to MPM_GATE_ROWS, spread
            # over the whole validation set) for constant-predictor L1s on the same rows, per feature
            nid = pi.shape[1]
            acc["id_counts"] = acc.get("id_counts", 0) + torch.bincount(ti, minlength=nid).double()
            hit = ti[pi.argmax(1) == ti]
            acc["id_hits"] = acc.get("id_hits", 0) + torch.bincount(hit, minlength=nid).double()
            have = sum(t.shape[0] for t in acc.setdefault("gate_t", []))
            if have < MPM_GATE_ROWS:
                k = MPM_GATE_ROWS - have
                acc["gate_t"].append(tc[::MPM_GATE_STRIDE][:k].float().cpu())
                acc.setdefault("gate_p", []).append(pc[::MPM_GATE_STRIDE][:k].float().cpu())
            return
        out = model(*inputs)
        if self.kind == "mass":
            logits, pred = self.hm.split_output(out, self.k)
            tgt = y[self.hm.LABEL_REG].float().to(dev)
            valid = y[self.hm.LABEL_VALID].bool().to(dev)
            reg = self.hm.logcosh(pred.float() - tgt)
            acc["reg_sum"] = acc.get("reg_sum", 0.0) + (reg * valid).double().sum()
            acc["reg_n"] = acc.get("reg_n", 0) + valid.sum()
        elif self.kind == "genmatch":
            logits, z_jet, z_gen = out
            lm, hits = self.match_loss(z_jet, z_gen, y[self.label].long().to(dev), self.s)
            for k, v in (("match_sum", lm.double() * len(z_jet)), ("match_hits", hits)):
                acc[k] = acc.get(k, 0) + v
        else:
            logits = out
        logits = logits.float()
        label = y[self.label].long().to(dev)
        w = Z["_weight"].to(dev).double()
        ce = F.cross_entropy(logits, label, reduction="none").double()
        correct = (logits.argmax(1) == label).double()
        pq = torch.softmax(logits, 1)[:, self.qcd_cls.to(dev)].sum(1).double()
        is_qcd = (Z["_jet_label"].to(dev) >= 161)
        for k, v in (("n", torch.tensor(float(len(label)), device=dev, dtype=torch.float64)),
                     ("ce", ce.sum()), ("correct", correct.sum()), ("w", w.sum()),
                     ("w_ce", (w * ce).sum()), ("w_correct", (w * correct).sum()),
                     ("n_qcd", is_qcd.double().sum()), ("pq_qcd", (pq * is_qcd).sum()),
                     ("pq_res", (pq * ~is_qcd).sum())):
            acc[k] = acc.get(k, 0.0) + v

    def val_summary(self, acc: dict) -> dict:
        if getattr(self, "cfm", None) is not None:
            return self.cfm.val_summary(acc)
        f = {k: (v.item() if hasattr(v, "item") and v.numel() == 1 else v) for k, v in acc.items()}
        if self.kind == "mpm":
            import torch
            b = f["batches"]
            t, p = torch.cat(acc["gate_t"]), torch.cat(acc["gate_p"])
            counts = acc["id_counts"]
            return {"loss": f["loss"] / b, "loss_l1": f["loss_l1"] / b, "loss_ce": f["loss_ce"] / b,
                    "id_acc": f["id_correct"] / max(f["n_drop"], 1), "n_jets": int(f["n"]),
                    "gate_rows": int(t.shape[0]),
                    "gate_l1_model": (p - t).abs().mean().item(),
                    "gate_l1_mean_predictor": (t - t.mean(0)).abs().mean().item(),
                    "gate_l1_median_predictor": (t - t.median(0).values).abs().mean().item(),
                    "gate_l1_model_per_feature": (p - t).abs().mean(0).tolist(),
                    "gate_l1_mean_per_feature": (t - t.mean(0)).abs().mean(0).tolist(),
                    "gate_l1_median_per_feature": (t - t.median(0).values).abs().mean(0).tolist(),
                    "id_majority_share": (counts.max() / counts.sum()).item(),
                    "id_counts": counts.tolist(),
                    "id_recall_per_class": (acc["id_hits"] / counts.clamp(min=1)).tolist()}
        n, nq = f["n"], f["n_qcd"]
        out = {"acc": f["w_correct"] / f["w"], "loss": f["w_ce"] / f["w"],
               "head_top1_acc": f["correct"] / n, "loss_unweighted": f["ce"] / n,
               "p_qcd_resonant": f["pq_res"] / (n - nq) if n > nq else None,
               "p_qcd_qcd": f["pq_qcd"] / nq if nq else None,
               "n_jets": int(n), "n_qcd": int(nq), "sum_weights": f["w"]}
        if self.kind == "mass":
            out["loss_reg"] = f["reg_sum"] / max(f["reg_n"], 1)
        if self.kind == "genmatch":           # within the validation batches, whose mix of classes is not training's
            out["loss_match"], out["match_top1"] = f["match_sum"] / n, f["match_hits"] / n
        return out

    def selection(self, val: dict):
        """(name, value): higher is better."""
        if self.kind == "mpm":
            return "-val.loss", -val["loss"]
        return f"val.{self.select_on}", val[self.select_on]


# ---------------------------------------------------------------- records
class StreamRecord:
    """sha256 of the jets one epoch consumed, in the order it consumed them."""

    def __init__(self, n_native: int = 188):
        import numpy as np
        self.h = hashlib.sha256()
        self.n = 0
        self.native = np.zeros(n_native, dtype=np.int64)
        self.native_last = np.zeros(n_native, dtype=np.int64)   # the epoch's last 20% of batches
        self.files = set()

    def update(self, Z, last: bool = False) -> None:
        import numpy as np
        rid = Z["_rowid"].numpy().astype("<i8", copy=False)
        self.h.update(np.ascontiguousarray(rid).tobytes())
        self.n += len(rid)
        c = np.bincount(Z["_jet_label"].numpy(), minlength=len(self.native))[:len(self.native)]
        self.native += c
        if last:
            self.native_last += c
        self.files.update(np.unique(rid >> 20).tolist())

    def record(self, run: str, epoch: int, seed_data: int, seed_dropout: int, files_sha256: str) -> dict:
        rows = self.h.hexdigest()
        return {"run": run, "epoch": epoch, "seed_data": seed_data, "seed_dropout": seed_dropout,
                "files_sha256": files_sha256, "rows_sha256": rows,
                "sha256": hashlib.sha256((files_sha256 + rows).encode()).hexdigest(),
                "n_jets": int(self.n)}


def _anon_bytes():
    for path, key in (("/sys/fs/cgroup/memory.stat", "anon"),
                      ("/sys/fs/cgroup/memory/memory.stat", "total_rss")):
        try:
            with open(path) as f:
                for line in f:
                    k, v = line.split()
                    if k == key:
                        return int(v)
        except OSError:
            continue
    return None


class MemMonitor(threading.Thread):
    """Peak cgroup anonymous memory (all processes of the pod), sampled every 5 s."""

    def __init__(self, period: float = 5.0):
        super().__init__(daemon=True)
        self.period, self.peak = period, None
        self.start()

    def run(self):
        while True:
            v = _anon_bytes()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            time.sleep(self.period)

    def take(self):
        p, self.peak = self.peak, None
        return None if p is None else round(p / 2 ** 30, 2)


# ---------------------------------------------------------------- weight average (amendment A8)
WAVG_EPOCHS = 10          # the robustness checkpoint: the last ten epochs (70-79 of 80)
BN_JETS = 200_000         # BatchNorm statistics recomputed on this many training jets


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def average_states(paths) -> dict:
    """Mean of each floating tensor over the state dicts; other tensors (the
    BatchNorm batch counters) from the last one."""
    import torch
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    out = {}
    for k, v in states[-1].items():
        if v.is_floating_point():
            out[k] = (sum(s[k].double() for s in states) / len(states)).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def recompute_bn(model, batches, n_jets: int, dev, amp: bool, input_names) -> int:
    """Running statistics of every BatchNorm layer from scratch: reset, cumulative
    average (momentum None), forward passes in train mode without gradients over
    the first n_jets jets of `batches`; nothing else changes. Returns the number
    of BatchNorm layers."""
    import torch
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    seen = 0
    with torch.no_grad():
        for X, y, Z in batches:
            take = min(len(Z["_rowid"]), n_jets - seen)
            inputs = [X[k][:take].to(dev, non_blocking=True) for k in input_names]
            with torch.cuda.amp.autocast(enabled=amp):
                model(*inputs)
            seen += take
            if seen >= n_jets:
                break
    for m, mom in zip(bns, momenta):
        m.momentum = mom
    return len(bns)


def write_weight_average(out: pathlib.Path, a, model, ds_train, seeds, dev, amp, loader_kw, input_names,
                         code=None):
    """net_wavg<F>-<L>_state.pt: the weight average of the last WAVG_EPOCHS epochs'
    state files (70-79 of 80), BatchNorm statistics recomputed on BN_JETS training jets
    drawn by the stream of epoch num_epochs (the epoch-80 stream; its rows are training
    rows, read in earlier epochs too), and
    net_wavg<F>-<L>.json recording the inputs' sha256, the file's sha256, the
    BatchNorm sample and the code that wrote it (`code`, else this driver). The format
    is the one experiments/FT/ft_v2.py resolve_wavg reads."""
    import torch
    from torch.utils.data import DataLoader
    first = max(0, a.num_epochs - WAVG_EPOCHS)
    epochs = list(range(first, a.num_epochs))
    name = f"net_wavg{first}-{a.num_epochs - 1}"
    meta = out / f"{name}.json"
    if meta.exists():
        return
    paths = [out / f"net_epoch-{e}_state.pt" for e in epochs]
    model.load_state_dict(average_states(paths))
    seed_all(epoch_seed(seeds["dropout"], "bn-recompute", 0))
    ds_train.set_epoch(a.num_epochs)
    rec = StreamRecord()

    def recorded(it):
        seen = 0
        for X, y, Z in it:
            take = min(len(Z["_rowid"]), BN_JETS - seen)
            rec.update({k: v[:take] for k, v in Z.items()})
            seen += take
            yield X, y, Z
    it = iter(DataLoader(ds_train, **loader_kw))
    n_bn = recompute_bn(model, recorded(it), BN_JETS, dev, amp, input_names)
    del it
    state = out / f"{name}_state.pt"
    torch_save(model.state_dict(), state)
    names = {v: k for k, v in ds_train.file_index.items()}
    write_json(meta, {
        "inputs": {str(e): sha256_file(p) for e, p in zip(epochs, paths)},
        "sha256": sha256_file(state),
        "bn_recompute": {"n_jets": int(rec.n), "batchnorm_layers": n_bn, "stream_epoch": a.num_epochs,
                         "seed_data": seeds["data_sampling"], "rows_sha256": rec.h.hexdigest(),
                         "files": sorted(names[i] for i in rec.files),
                         "dropout_seed": epoch_seed(seeds["dropout"], "bn-recompute", 0),
                         "mode": "train, no gradient, cumulative average (momentum None)"},
        "code": code or {"repo_ref": os.environ.get("REPO_REF"), "driver": "experiments/MTX/pretrain_v2.py"}})
    print(f"[pretrain_v2] {state.name}: mean of epochs {first}-{a.num_epochs - 1}, "
          f"{n_bn} BatchNorm layers recomputed on {rec.n} jets", flush=True)


def last_epochs(num_epochs: int) -> range:
    """The last WAVG_EPOCHS epochs (70-79 of 80): the weight average's inputs and the window
    of the primary checkpoint."""
    return range(max(0, num_epochs - WAVG_EPOCHS), num_epochs)


def write_window_best(out: pathlib.Path, num_epochs: int, code: dict) -> dict:
    """best_window_epoch.json: the first maximum of the selection value within the last ten
    epochs, read from metrics/epoch-EEE.json. Higher is better, so for the self-supervised
    run (value = -validation loss) it is the first minimum of the validation loss."""
    window = list(last_epochs(num_epochs))
    sel = {e: json.loads((out / "metrics" / f"epoch-{e:03d}.json").read_text())["selection"] for e in window}
    top = max(s["value"] for s in sel.values())
    epoch = min(e for e in window if sel[e]["value"] == top)
    rec = {"epoch": epoch, "metric": sel[epoch]["metric"], "value": top, "window": [window[0], window[-1]],
           "values": {str(e): sel[e]["value"] for e in window}, "code": code}
    write_json(out / "best_window_epoch.json", rec)
    return rec


# ---------------------------------------------------------------- gradient diagnostic (amendment A14)
DIAG_JETS = 4096          # jets in the diagnostic's fixed batch
DIAG_EPOCHS = 5           # within-epoch points, every --log-every steps, in epochs 0-4
# Every DIAG_STRIDE-th row of the fixed validation sample is a candidate for the batch. The
# sample holds 2,058,293 selected jets whose reweighting weights sum to 99,360.8, a mean of
# 0.048 (val.n_jets and val.sum_weights of experiments/FIGS/data/v2_loader/smoke/*/metrics/
# epoch-000.json; the weights block is the same in every arm). reweight_indices keeps a mean
# below 1/10, so it repeats each candidate max_resample = 10 times and accepts about
# 10 x 99,360.8 / 64 = 15,500 rows: 3.8 times DIAG_JETS, and about 2.9 times for a
# leave-one-family-out run, whose sample loses the four-prong family's 22% of the weight.
# The 32,161 candidates' inputs (24 x 128 float32 per jet, 12 KiB) take 395 MB at most.
DIAG_STRIDE = 64
DIAG_SEED = 20261002      # the batch's reweighting draw: its own generator, never a run's seeds
_GRAD_DIAG = True         # tests only: False gives the same run without the diagnostic
DIAG_FILE = "grad_diag_batch.pt"   # the batch, saved at the first start (about 48 MiB)


def diag_batch(ds_val, piece: int, torch_seed: int) -> dict:
    """The diagnostic's fixed batch, drawn from the fixed validation sample as training
    draws its jets. One pass over the sample in its own order (files in sorted order, rows
    in file order, after the selection) by one loader worker, so no reading thread outlives
    it in this process, keeps every DIAG_STRIDE-th row as a candidate. weaver's reweighting
    (stream_v2.reweight_indices) then accepts candidates by their weights with a generator
    seeded by DIAG_SEED, the accepted rows are permuted by the same generator and the first
    DIAG_JETS taken: the training class mix, and the same batch for every vocabulary and run
    index. No global generator is drawn from. `torch_seed` seeds torch during the diagnostic
    (the self-supervised masks). Kept on the CPU in pieces of the training batch size."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    import stream_v2 as sv
    cands, pos = [], 0               # the candidates of each loader batch, copied out of it
    for X, y, Z in DataLoader(ds_val, batch_size=None, num_workers=1, multiprocessing_context="fork",
                              generator=torch.Generator()):    # its worker seed: not from the global generator
        n = len(Z["_rowid"])
        at = torch.nonzero(torch.arange(pos, pos + n) % DIAG_STRIDE == 0).flatten()   # multiples of the stride
        if len(at):
            cands.append(tuple({k: v[at] for k, v in d.items()} for d in (X, y, Z)))
        pos += n
    rng = np.random.default_rng(DIAG_SEED)
    idx = sv.reweight_indices(torch.cat([c[2]["_weight"] for c in cands]).numpy(), rng)
    rng.shuffle(idx)
    take = idx[:DIAG_JETS]
    starts = np.cumsum([0] + [len(c[2]["_rowid"]) for c in cands])
    rows = [(cands[b], int(t - starts[b])) for t, b in zip(take, np.searchsorted(starts, take, side="right") - 1)]
    X, y, Z = ({k: torch.stack([c[j][k][r] for c, r in rows]) for k in cands[0][j]} for j in range(3))
    n = len(take)
    rid = Z["_rowid"].numpy().astype("<i8")
    family = np.bincount(np.searchsorted((0, 15, 161), Z["_jet_label"].numpy(), side="right") - 1, minlength=3)
    names = {v: k for k, v in ds_val.file_index.items()}
    pieces = [({k: v[i:i + piece] for k, v in X.items()}, {k: v[i:i + piece] for k, v in y.items()})
              for i in range(0, n, piece)]
    return {"pieces": pieces, "definition": {
        "jets": f"{n} jets of the fixed validation sample, drawn as training draws: the rows at positions "
                f"0, {DIAG_STRIDE}, {2 * DIAG_STRIDE}, ... of the sample (files in sorted order, rows in file "
                f"order, after the selection) are the candidates; weaver's reweighting "
                f"(stream_v2.reweight_indices) accepts candidates, with repeats as it upsamples, by a "
                f"generator of its own seeded by `seed`, which then permutes the accepted rows; the first "
                f"{DIAG_JETS} are taken. The same for every vocabulary and run index; a leave-one-family-out "
                f"run's sample (extra_selection) lacks the family, so its batch differs",
        "stride": DIAG_STRIDE, "seed": DIAG_SEED, "candidates": int(starts[-1]), "accepted": len(idx),
        "n_jets": n, "qcd_share": float(family[2]) / n,
        "family_counts": dict(zip(("two-prong", "three/four-prong", "QCD"), family.tolist())),
        "extra_selection": ds_val.extra_selection,
        "files": sorted({names[i] for i in np.unique(rid >> 20).tolist()}),
        "rows_sha256": hashlib.sha256(np.ascontiguousarray(rid).tobytes()).hexdigest(),
        "pieces": len(pieces), "piece_jets": piece,
        "loss": "each training-loss term, averaged over the pieces",
        "mode": "evaluation mode, float32, no autocast", "torch_seed": torch_seed,
        "parameters": "every parameter except the output layer (the class nodes and the mass node) "
                      "and the self-supervised decoder"}}


def load_or_build_diag(out: pathlib.Path, ds_val, piece: int, torch_seed: int) -> dict:
    """The diagnostic's batch, built once per run by diag_batch and saved in the run
    directory, so a restart reloads it instead of reading the whole validation sample again
    with one loader worker (minutes of an idle GPU at every start). The saved batch is used
    only if its definition is what this start would build (stride, seed, piece size, torch
    seed, extra selection); the files and the rows' hash travel with it. Anything else halts,
    as a changed recipe does."""
    import torch
    path = out / DIAG_FILE
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        want = {"stride": DIAG_STRIDE, "seed": DIAG_SEED, "piece_jets": piece, "torch_seed": torch_seed,
                "extra_selection": ds_val.extra_selection}
        got = {k: saved["definition"].get(k) for k in want}
        if got != want:
            print(f"FATAL: {path} was built as {got}, this start would build {want}", flush=True)
            raise SystemExit(EXIT_HALT)
        return saved
    diag = diag_batch(ds_val, piece, torch_seed)
    torch_save(diag, path)
    return diag


def halved(diag: dict) -> dict:
    """The same diagnostic batch in pieces of half the size (the matching loss then ranks half as many partners)."""
    pieces = []
    for X, y in diag["pieces"]:
        n = len(next(iter(X.values())))
        h = (n + 1) // 2
        pieces += [tuple({k: v[i:i + h] for k, v in d.items()} for d in (X, y)) for i in range(0, n, h)]
    return {"pieces": pieces, "definition": dict(diag["definition"], pieces=len(pieces),
                                                 piece_jets=(diag["definition"]["piece_jets"] + 1) // 2)}


def diag_params(model) -> list:
    """The trunk the gradient diagnostic differentiates: every parameter of the model except
    the output layer (the last layer of the fc head, whose rows are the class nodes and, in
    the mass-output model, the mass node), for the self-supervised model its decoder, and for
    the model with generator matching everything beside the jet network.
    The fc head's hidden layer, which the class nodes and the mass node share, is included."""
    fc = part_of(model).fc
    skip = set() if fc is None else {id(p) for p in fc[-1].parameters()}
    decoder = getattr(model, "decoder", None)
    if decoder is not None:
        skip |= {id(p) for p in decoder.parameters()}
    if getattr(model, "objective_name", None) == "gen_match":
        skip |= {id(p) for n, p in model.named_parameters() if not n.startswith("mod.")}
    return [p for p in model.parameters() if id(p) not in skip]


def grad_diag(model, obj, diag: dict, dev, input_names) -> dict:
    """Trunk-gradient L2 norm of each loss term on the diagnostic batch, of their sum and,
    for two terms, their cosine. Evaluation mode (no BatchNorm update, no dropout; the
    trimmer's evaluation path is deterministic), float32 without autocast, and
    torch.autograd.grad, so .grad, the optimizer and the GradScaler are untouched. The
    torch generators (the self-supervised masks draw from them), the trimmer counters,
    the train mode and the model's own autocast flag are restored: the run is bitwise
    the same with or without it."""
    import torch
    part = part_of(model)
    params = diag_params(model)
    was_training, own_amp = model.training, part.use_amp
    counters = copy.deepcopy(trimmer_counters(model))     # a tensor updated in place in some weaver versions
    grads, values = {}, {}
    model.eval()
    part.use_amp = False                                   # the ParticleTransformer opens its own autocast
    try:
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(diag["definition"]["torch_seed"])
            for X, y in diag["pieces"]:
                terms = obj.grad_terms(model, [X[k].to(dev) for k in input_names], y, dev)
                for i, (name, t) in enumerate(terms.items()):
                    g = torch.autograd.grad(t, params, retain_graph=i + 1 < len(terms), allow_unused=True)
                    flat = torch.cat([(gi if gi is not None else torch.zeros_like(p)).double().flatten()
                                      for gi, p in zip(g, params)])
                    grads[name] = grads.get(name, 0.0) + flat / len(diag["pieces"])
                    values[name] = values.get(name, 0.0) + t.item() / len(diag["pieces"])
    finally:
        part.use_amp = own_amp
        set_trimmer_counters(model, counters)
        model.train(was_training)
    rec = {"value": dict(values), "grad_norm": {k: g.norm().item() for k, g in grads.items()}}
    if len(grads) == 2:
        g1, g2 = grads.values()
        rec["value"]["loss"] = sum(values.values())
        rec["grad_norm"]["loss"] = (g1 + g2).norm().item()
        rec["cosine"] = (g1 @ g2 / (g1.norm() * g2.norm())).item()
    return rec


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def torch_save(obj, path: pathlib.Path) -> None:
    import torch
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def latest_complete_epoch(out: pathlib.Path):
    """Newest epoch whose resume file (written last) and state file exist."""
    best = None
    for p in out.glob("net_epoch-*_resume.pt"):
        e = int(p.name[len("net_epoch-"):-len("_resume.pt")])
        if (out / f"net_epoch-{e}_state.pt").exists() and (best is None or e > best):
            best = e
    return best


EARLY_KEEP = (0, 2, 4, 9, 19, 29, 39, 49, 55, 62, 69)   # early states --keep-checkpoints window keeps


def window_epochs(num_epochs: int) -> list:
    """The fixed epochs whose state files --keep-checkpoints window keeps (the best epoch
    comes on top): EARLY_KEEP, for the training phase, and the last ten epochs."""
    return sorted({e for e in EARLY_KEEP if e < num_epochs} | set(last_epochs(num_epochs)))


def prune(out: pathlib.Path, keep_epochs, newest_resume: int) -> None:
    """Delete resume files other than the newest and, unless keep_epochs is
    None, state files of epochs not in keep_epochs. The newest resume epoch's
    state file always stays: latest_complete_epoch needs both to restart there."""
    for p in out.glob("net_epoch-*_state.pt"):
        e = int(p.name[len("net_epoch-"):-len("_state.pt")])
        if keep_epochs is not None and e not in keep_epochs and e != newest_resume:
            p.unlink()
    for p in out.glob("net_epoch-*_resume.pt"):
        e = int(p.name[len("net_epoch-"):-len("_resume.pt")])
        if e != newest_resume:
            p.unlink()


# ---------------------------------------------------------------- data
def to_file_dict(entries) -> dict:
    """weaver train.py to_filelist(): 'family:glob' or a bare path (family '_')."""
    out = {}
    for f in entries:
        name, fp = f.split(":", 1) if ":" in f else ("_", f)
        out.setdefault(name, []).extend(glob.glob(fp))
    return {k: sorted(v) for k, v in out.items()}


def sidecar(path: str) -> str:
    """The arm config's reweighting sidecar, refused (exit 42) unless it is the
    config plus reweighting histograms. Never rebuilt here."""
    import stream_v2 as sv
    side = sv.sidecar_path(path)
    if not os.path.exists(side):
        print(f"FATAL: no reweighting sidecar {side}", flush=True)
        raise SystemExit(EXIT_HALT)
    bad = sv.sidecar_mismatch(path, side)
    if bad:
        print(f"FATAL: {side} is not {path} plus reweighting histograms: differs in {bad}", flush=True)
        raise SystemExit(EXIT_HALT)
    return side


def load_data_config(path: str):
    import stream_v2 as sv
    return sv.load_config(sidecar(path))


RECIPE_ARGS = ("seed", "data_config", "extra_selection", "network_config", "network_option", "use_amp", "batch_size",
               "start_lr", "num_epochs", "samples_per_epoch", "num_workers", "fetch_step",
               "data_split_num", "data_fraction", "data_windows", "optimizer", "lr_scheduler", "mass_lambda", "mpm",
               "mpm_mask_rate", "gen_match", "gen_match_s", "deterministic", "select_on", "keep_checkpoints")


def recipe_of(a) -> dict:
    r = {k: getattr(a, k) for k in RECIPE_ARGS}
    r["keep_epochs"] = window_epochs(a.num_epochs) if a.keep_checkpoints == "window" else None
    r["data_train"] = list(a.data_train)          # finalize_v2 rebuilds the training stream from it
    r["data_train_n"] = {k: len(v) for k, v in to_file_dict(a.data_train).items()}
    r["data_val"] = sorted(os.path.basename(p) for p in to_file_dict(a.data_val).get("_", []))
    r["device"] = device_name(a.device)
    r["code"] = code_version()
    return r


# Commits whose training code is byte-identical to this one: `git diff <commit> HEAD` touches
# none of stream_v2.py, the network configs or the data configs, and in this file only
# recipe_change. A run started under one of them may resume under this code.
SAME_TRAINING_AS = {"c521c8634a7c564ef8607d6fad84bbeebf9154c8"}      # mtx-s1.98, the v2 grid
# The flow-matching runs' commit (mtx-cfm.5): --fast resumes them with the same losses and gradients
# (experiments/MTX/check_ssl_fast.py); the one-GPU step is unchanged.
FAST_RESUMES = {"96f75d82a3c07400e2ef8b6e028a2f165f79149c"}
# The first commit of the runs with generator matching (mtx-gm.1). Since then only ParT_sophon_arch_gen.finite_rapidity
# was added, which changes nothing but the batches on which that commit's loss was not finite.
GEN_RESUMES = {"3bb8ca5a1b30a9567db0d9b9b3fc9264ba4258b8"}


def recipe_change(saved: dict, now: dict, same=frozenset()) -> list:
    """The recipe keys that forbid resuming `saved` as `now`. The GPU product may change
    (PI, 2026-10-21: any GPU type, reported per run; every epoch's metrics record its
    device). The code may change only to a commit with the same training code."""
    bad = sorted(k for k in set(saved) | set(now)
                 if k not in ("device", "code") and saved.get(k) != now.get(k))
    old, new = (saved.get("code") or {}).get("commit"), (now.get("code") or {}).get("commit")
    if old != new and old not in SAME_TRAINING_AS | same:
        bad.append("code")
    return bad


def code_version() -> dict:
    """The tag the job cloned (REPO_REF) and the commit checked out: resuming under
    other code would blend two programs into one run."""
    import subprocess
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"repo_ref": os.environ.get("REPO_REF"), "commit": commit}


def stream_window(a) -> dict:
    """The window arguments of the training stream: the integer count when given
    (data_fraction is then only its record), else the fraction."""
    if a.data_windows is not None:
        return {"data_windows": a.data_windows}
    return {"data_fraction": a.data_fraction}


def device_name(device=None) -> str:
    """The GPU product, recorded in the recipe and in every epoch's metrics (a run may
    resume on another product: recipe_change)."""
    import torch
    if (device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda"):
        return torch.cuda.get_device_name(0)
    return "cpu"


def gpu_missing(device: str):
    """None if the CUDA device can be used, else the reason. Nothing falls back to the CPU."""
    import torch
    try:
        if not torch.cuda.is_available():
            return "torch.cuda.is_available() is False"
        torch.zeros(1, device=device)
    except Exception as e:      # any failure to start the device is a fault of the node
        return f"{type(e).__name__}: {e}"
    return None


def set_numerics(a) -> None:
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def objective_kind(a) -> str:
    """classification, mass, mpm or genmatch, with the environment the mass and self-supervised
    arch files and losses require."""
    kind = "mpm" if a.mpm else ("mass" if a.mass_lambda is not None else "classification")
    if getattr(a, "gen_match", None) is not None:
        if kind != "classification" or getattr(a, "gen_match_s", None) is None:
            raise SystemExit("pretrain_v2: --gen-match needs --gen-match-s, and neither --mpm nor --mass-lambda")
        kind = "genmatch"
    if kind == "mass":
        os.environ["HYBRID_MASS_INSTALLED"] = "1"
    if kind == "mpm":
        mpm = _import(str(HERE / "mpm.py"), "_mpm_v2")
        rate = a.mpm_mask_rate if a.mpm_mask_rate is not None else mpm.DEFAULT_MASK_RATE
        if not 0.0 < rate < 1.0:
            raise SystemExit("pretrain_v2: --mpm-mask-rate must be in (0, 1)")
        os.environ[mpm.ENV_FLAG] = "1"
        os.environ["MPM_MASK_RATE"] = repr(float(rate))
    return kind


def train_stream(a, side: str, seeds: dict):
    import stream_v2 as sv
    return sv.StreamDataset(to_file_dict(a.data_train), side, mode="train", batch_size=a.batch_size,
                            seed=seeds["data_sampling"], split_num=a.data_split_num,
                            fetch_step=a.fetch_step, extra_selection=a.extra_selection,
                            **stream_window(a))


def make_model(a, kind: str, data_config, seeds: dict, dev):
    options = {k: ast.literal_eval(v) for k, v in a.network_option}
    if a.use_amp:
        options["use_amp"] = True
    if kind == "mpm":
        options["mask_rate"] = float(os.environ["MPM_MASK_RATE"])
    model, loss_func = build_model(a.network_config, data_config, options, seeds)
    return model.to(dev), loss_func


def loader_kwargs(a, dev) -> dict:
    kw = dict(batch_size=None, num_workers=a.num_workers, pin_memory=dev.type == "cuda",
              persistent_workers=False)
    if a.num_workers:
        kw["multiprocessing_context"] = "fork"    # Linux's default, explicit for laptops
    return kw


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.mpm and a.mass_lambda is not None:
        raise SystemExit("pretrain_v2: --mpm and --mass-lambda are exclusive")
    if a.mpm_mask_rate is not None and not a.mpm:
        raise SystemExit("pretrain_v2: --mpm-mask-rate without --mpm")
    if a.data_windows is not None:
        if a.data_fraction != 1.0 or a.data_windows < 1:
            raise SystemExit("pretrain_v2: --data-windows k replaces --data-fraction 1/k")
        a.data_fraction = 1.0 / a.data_windows        # recorded; the stream uses the integer count
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from src.utils.reproducibility import derive_all
    sys.path.insert(0, str(HERE))
    import stream_v2 as sv

    set_numerics(a)
    if a.device and a.device.startswith("cuda"):
        why = gpu_missing(a.device)
        if why:
            print(f"FATAL: --device {a.device} and no usable GPU ({why}); nothing written", flush=True)
            return EXIT_NO_GPU

    kind = objective_kind(a)
    if a.fast:
        import ssl_fast
        if ssl_fast.rank():                              # the second GPU's process, started by the first
            torch.cuda.set_device(ssl_fast.rank() % torch.cuda.device_count())
            model, _ = make_model(a, kind, sv.load_config(sidecar(a.data_config), a.extra_selection),
                                  derive_all(a.seed), torch.device("cuda", torch.cuda.current_device()))
            return ssl_fast.worker(model, a.fast)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = out.name
    recipe = recipe_of(a)
    rpath = out / "recipe.json"
    if rpath.exists():
        bad = recipe_change(json.loads(rpath.read_text()), recipe, FAST_RESUMES if a.fast else GEN_RESUMES if kind == "genmatch" else frozenset())
        if bad:
            print(f"FATAL: {out} holds a different recipe ({', '.join(bad)}):\n  on disk "
                  f"{rpath.read_text()}\n  this run {json.dumps(recipe)}", flush=True)
            return EXIT_HALT
    else:
        write_json(rpath, recipe)

    seeds = derive_all(a.seed)
    print(f"[pretrain_v2] run={run} seed={a.seed} objective={kind} seeds={seeds}", flush=True)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    side = sidecar(a.data_config)
    data_config = sv.load_config(side, a.extra_selection)
    train_files = to_file_dict(a.data_train)
    val_files = to_file_dict(a.data_val)
    ds_val = sv.StreamDataset(val_files, side, mode="val", batch_size=a.batch_size,
                              extra_selection=a.extra_selection)
    diag = None                     # read before the training stream exists; its draw has its own generator
    if _GRAD_DIAG:
        diag = load_or_build_diag(out, ds_val, a.batch_size, epoch_seed(seeds["dropout"], "grad-diag", 0))
        if kind == "genmatch":      # its two terms in float32 take over 22 GiB at 512 jets; half the piece fits 24 GB cards
            diag = halved(diag)
    ds_train = train_stream(a, side, seeds)

    model, loss_func = make_model(a, kind, data_config, seeds, dev)
    obj = Objective(kind, data_config, loss_func, model, lam=a.mass_lambda, select_on=a.select_on,
                    match=(a.gen_match, a.gen_match_s),
                    native_map=sv.native_to_class(data_config) if kind != "mpm" else None)
    opt, sched = make_optimizer(model, a.start_lr, a.num_epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=a.use_amp and dev.type == "cuda")
    amp = a.use_amp and dev.type == "cuda"
    steps = a.samples_per_epoch // a.batch_size
    best = {"epoch": None, "metric": None, "value": None}

    start = 0
    last = latest_complete_epoch(out)
    if last is not None:
        st = torch.load(out / f"net_epoch-{last}_resume.pt", map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        load_optimizer_state(opt, st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if st["scaler"]:
            scaler.load_state_dict(st["scaler"])
        set_trimmer_counters(model, st["trimmer_counters"])
        best = st["best"]
        start = last + 1
        print(f"[pretrain_v2] resumed after epoch {last}: lr={opt.param_groups[0]['lr']:.4e} "
              f"lookahead_counter={opt.step_counter} scale={scaler.get_scale() if amp else None} "
              f"best={best}", flush=True)
    else:
        print("[pretrain_v2] fresh start", flush=True)
        torch_save({"trunk": trunk_state(model)}, out / "init_trunk.pt")

    if a.stop_after_epoch is not None and start > a.stop_after_epoch:
        print(f"[pretrain_v2] epoch {a.stop_after_epoch} is complete: stopping (--stop-after-epoch)", flush=True)
        return 0
    mem = MemMonitor()
    loader_kw = loader_kwargs(a, dev)
    input_names = list(data_config.input_names)
    fast = ssl_fast.Fast(model, opt, scaler, amp, a.fast) if a.fast and start < a.num_epochs else None
    for epoch in range(start, a.num_epochs):
        lr = opt.param_groups[0]["lr"]
        seed_all(epoch_seed(seeds["dropout"], "train", epoch))
        ds_train.set_epoch(epoch)
        rec = StreamRecord()
        model.train()
        if fast is not None:
            fast.set_epoch(epoch_seed(seeds["dropout"], "train-gpu1", epoch))
        points = []                                     # the diagnostic within the epoch
        if diag is not None and epoch == 0:
            points.append({"step": 0, **grad_diag(model, obj, diag, dev, input_names)})   # before any step
        sums, n_correct, t0, t_diag = {}, 0, time.time(), 0.0
        it = iter(DataLoader(ds_train, **loader_kw))
        for step in range(steps):
            X, y, Z = next(it)
            if step == 0:
                t_first, n_first, max_fetch = time.time(), len(Z["_rowid"]), 0
            max_fetch = max(max_fetch, int(Z["_fetch"].max()))
            rec.update(Z, last=step >= int(0.8 * steps))
            inputs = [X[k].to(dev, non_blocking=True) for k in input_names]
            if fast is not None:
                parts, corr = fast.step(inputs), None
            else:
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=amp):
                    loss, parts, corr = obj.train_loss(model, inputs, y, dev)
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.double()
            if corr is not None:
                n_correct = n_correct + corr
            if a.log_every and (step + 1) % a.log_every == 0:
                avg = {k: v.item() / (step + 1) for k, v in sums.items()}
                if not all(math.isfinite(v) for v in avg.values()):
                    print(f"FATAL: non-finite training loss at epoch {epoch} step {step + 1}: {avg}", flush=True)
                    return EXIT_RETRY
                print(f"[pretrain_v2] epoch {epoch} step {step + 1}/{steps} "
                      f"avg loss {avg['loss']:.5f} "
                      f"{rec.n / (time.time() - t0 - t_diag):.0f} jets/s", flush=True)
                if diag is not None and epoch < DIAG_EPOCHS:
                    t2 = time.time()
                    points.append({"step": step + 1, **grad_diag(model, obj, diag, dev, input_names)})
                    t_diag += time.time() - t2
        del it
        sched.step()
        t_train = time.time() - t0 - t_diag
        train = {k: v.item() / steps for k, v in sums.items()}
        if not all(math.isfinite(v) for v in train.values()):
            print(f"FATAL: non-finite training loss at epoch {epoch} step {steps}: {train}", flush=True)
            return EXIT_RETRY
        epoch_diag = grad_diag(model, obj, diag, dev, input_names) if diag is not None else None
        if kind != "mpm":
            train["acc"] = float(n_correct) / rec.n
        train.update(n_jets=rec.n, qcd_share=float(rec.native[161:].sum()) / rec.n,
                     native_counts=rec.native.tolist(), native_counts_last20=rec.native_last.tolist(),
                     qcd_share_last20=float(rec.native_last[161:].sum()) / max(int(rec.native_last.sum()), 1),
                     seconds=round(t_train, 1),
                     jets_per_s=round(rec.n / t_train, 1),
                     startup_seconds=round(t_first - t0, 1), max_fetch_id=max_fetch,
                     jets_per_s_after_first_batch=round((rec.n - n_first) / max(t0 + t_train - t_first, 1e-9), 1))

        seed_all(epoch_seed(seeds["dropout"], "validation", 0))
        model.eval()
        t1, vacc = time.time(), {}
        with torch.no_grad():
            for X, y, Z in DataLoader(ds_val, **loader_kw):
                inputs = [X[k].to(dev, non_blocking=True) for k in input_names]
                with torch.cuda.amp.autocast(enabled=amp):
                    obj.val_batch(model, inputs, y, Z, dev, vacc)
        val = obj.val_summary(vacc)
        val["seconds"] = round(time.time() - t1, 1)
        if not math.isfinite(val["loss"]):
            print(f"FATAL: epoch {epoch}: validation loss {val['loss']} is not finite", flush=True)
            return EXIT_RETRY
        name, value = obj.selection(val)
        is_best = best["value"] is None or value > best["value"]
        if is_best:
            best = {"epoch": epoch, "metric": name, "value": value}

        files_sha = sv.plan_sha256(train_files, seeds["data_sampling"], epoch, a.num_workers,
                                   a.data_split_num, a.fetch_step, a.data_fraction, a.data_windows)
        stream = rec.record(run, epoch, seeds["data_sampling"], seeds["dropout"], files_sha)
        metrics = {
            "run": run, "epoch": epoch, "objective": kind, "lr": lr, "train": train, "val": val,
            "selection": {"metric": name, "value": value, "is_best": is_best, "best": best},
            "stream_sha256": stream["sha256"], "peak_anon_gb": mem.take(),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
        if obj.cfm is not None:
            metrics["mpm_objective"] = obj.cfm.objective_name
        if a.fast:
            metrics["fast_gpus"] = a.fast
        if diag is not None:
            metrics["grad_diag"] = {**epoch_diag, "batch": diag["definition"]}
            if points:
                write_json(out / "metrics" / f"grad_diag-{epoch:03d}.json", {
                    "run": run, "epoch": epoch, "log_every": a.log_every, "batch": diag["definition"],
                    "points": points})
        write_json(out / "metrics" / f"epoch-{epoch:03d}.json", metrics)
        write_json(out / "stream" / f"epoch-{epoch:03d}.json", stream)
        torch_save(model.state_dict(), out / f"net_epoch-{epoch}_state.pt")
        if is_best:
            shutil.copy2(out / f"net_epoch-{epoch}_state.pt", out / "net_best_epoch_state.tmp")
            os.replace(out / "net_best_epoch_state.tmp", out / "net_best_epoch_state.pt")
            write_json(out / "best_epoch.json", best)
        torch_save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer_state(opt),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if amp else {},
                    "trimmer_counters": trimmer_counters(model), "best": best},
                   out / f"net_epoch-{epoch}_resume.pt")
        if a.keep_checkpoints == "window":
            prune(out, {best["epoch"]} | set(window_epochs(a.num_epochs)), epoch)
        elif a.keep_checkpoints == "states":
            prune(out, None, epoch)
        print(f"[pretrain_v2] epoch {epoch} done: lr {lr:.4e} train {train['loss']:.5f} "
              f"val {name}={value:.5f} best={best['epoch']} stream {stream['sha256'][:12]} "
              f"{train['jets_per_s']:.0f} jets/s", flush=True)
        if a.stop_after_epoch is not None and epoch >= a.stop_after_epoch:
            print(f"[pretrain_v2] stopping after epoch {epoch} (--stop-after-epoch)", flush=True)
            if fast is not None:
                fast.close()
            return 0
    if fast is not None:
        fast.close()
    write_window_best(out, a.num_epochs, {**code_version(), "driver": "experiments/MTX/pretrain_v2.py"})
    write_weight_average(out, a, model, ds_train, seeds, dev, amp, loader_kw, input_names)
    (out / "DONE").write_text(json.dumps(best) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

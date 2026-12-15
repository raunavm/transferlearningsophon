#!/usr/bin/env python3
"""RW-C step 2 (user 2026-12-15): facts read from /data, printed as FACT lines. CPU, nothing trained.
(a) particle-attention and class-attention blocks and parameters of our 188-class network and of Sophon's released one;
(b) quark-gluon, 162 classes, fine-tuned on the full set: each run's correct test jets and how often the runs disagree;
(d) the test-set sizes of the evaluation tasks and the binomial SD of an accuracy there, in points."""
import re
import sys

import numpy as np
import torch

OURS = "/data/results/mtx_v2/mtx-l188-s1/net_epoch-79_state.pt"
QG = "/data/results/ft_v2/best70/leg_qg/l162-s{}/N1600000/s1/features"
TOP = "/data/results/ft_v2/best70/leg_top/l188-s1/N1200000/s1/features"
JC2 = "/data/results/ft_v2/fixed_rate/leg_jc2b/l188-s1/N1000000/s1/features"


def arch(path: str, tag: str) -> None:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    tensors = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    blocks = {int(m.group(1)) for k in tensors for m in [re.search(r"(?<!cls_)blocks\.(\d+)\.", k)] if m}
    cls = {int(m.group(1)) for k in tensors for m in [re.search(r"cls_blocks\.(\d+)\.", k)] if m}
    total = sum(v.numel() for v in tensors.values() if v.is_floating_point())
    head = sum(v.numel() for k, v in tensors.items() if re.search(r"(^|\.)fc\.", k) and v.is_floating_point())
    buf = sum(v.numel() for k, v in tensors.items() if re.search(r"running_|num_batches", k))
    print(f"FACT a {tag}: particle blocks {len(blocks)} {sorted(blocks)}, class blocks {len(cls)}, "
          f"float tensors {total:,} (of which BN buffers {buf:,}), output layer {head:,}, "
          f"trainable without output layer {total - buf - head:,}", flush=True)
    print(f"FACT a {tag} top-level modules: {sorted({k.split('.')[0] + ('.' + k.split('.')[1] if k.split('.')[0] == 'mod' else '') for k in tensors})}")


def qg() -> None:
    z = [np.load(QG.format(s) + "/logits.npy").astype(np.float64) for s in (1, 2, 3)]
    y = [np.load(QG.format(s) + "/label188.npy").astype(np.int64) for s in (1, 2, 3)]
    if not all(np.array_equal(y[0], t) for t in y):
        sys.exit("FATAL: the three runs' test labels differ")
    p = [t.argmax(1) for t in z]
    n = y[0].size
    for s, q in zip((1, 2, 3), p):
        print(f"FACT b run s{s}: {int((q == y[0]).sum()):,} of {n:,} correct ({100 * (q == y[0]).mean():.4f}%)")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        print(f"FACT b runs {i + 1},{j + 1} differ on {int((p[i] != p[j]).sum()):,} jets ({100 * (p[i] != p[j]).mean():.2f}%)")
    any_ = (p[0] != p[1]) | (p[0] != p[2])
    print(f"FACT b some pair differs on {int(any_.sum()):,} jets ({100 * any_.mean():.2f}%)")


def sizes() -> None:
    for tag, d, acc in (("quark-gluon", QG.format(1), 0.8433), ("top", TOP, 0.9400), ("JetClass-II balanced", JC2, 0.433)):
        n = np.load(d + "/label188.npy", mmap_mode="r").shape[0]
        print(f"FACT d {tag}: {n:,} test jets; binomial SD at {acc:.3f}: {100 * (acc * (1 - acc) / n) ** 0.5:.3f} points")


if __name__ == "__main__":
    arch(OURS, "ours l188-s1 best70 (epoch 79)")
    arch(sys.argv[1], "Sophon released")
    qg()
    sizes()

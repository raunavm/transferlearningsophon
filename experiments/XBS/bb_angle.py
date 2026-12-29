#!/usr/bin/env python3
"""The opening angle of the two b quarks in X->bb, read from frozen features (the "angular substructure" test of
Sophon++, arXiv:2612.37540 Sec. III B and App. B 3): ten bins of Delta R between the two generator b quarks, edges
0, 0.1, ..., 0.9, infinity.

  labels   Delta R of every X->bb jet of the training pair PAIRS/xbb. stage_xbx.pair() is repeated without writing (same
           files, same random numbers) with the generator columns beside the jet's own, and each staged jet's pT and
           soft-drop mass must come out equal, row by row. Written once: OUT/labels.npz (dr, NaN for QCD; source, the index
           of the source file, -1 for QCD).
  fit      a readout on a model's stored features of those jets. The jets of a source file stay together, as two jets of
           one event are neighbours in a file: files 0 to 3 of every 6 train, 4 selects the epoch, 5 tests. Network and
           schedule are theirs: 128 -> 256 -> 512 -> 256 -> 10, ReLU, dropout 0.1, cross-entropy, RAdam with Lookahead,
           batch 1,024, rate 1e-3 flat for 70% of 20 epochs and then falling to 1% of it. Features are standardised.
           Model "kinematics" is the same readout on the jet's pT and soft-drop mass alone.

    python3 experiments/XBS/bb_angle.py labels
    python3 experiments/XBS/bb_angle.py fit --models kinematics mtx-l188-s1 ... [--checkpoint best70] [--readout class|pooled]
         (a model already fitted, or without features yet, is left out)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

ROOT = pathlib.Path("/data/xbx/v3")
FEATURES = pathlib.Path("/data/results/eval/xbx_v3")
EDGES = np.arange(1, 10) / 10
GEN = ["genpart_pid", "genpart_eta", "genpart_phi"]
CHECKED = ["jet_pt", "jet_sdmass"]
HIDDEN, BATCH, EPOCHS, RATE = (256, 512, 256), 1024, 20, 1e-3


def delta_r(pid, eta, phi) -> np.ndarray:
    """Delta R of the two generator particles; every jet must have exactly a b and an anti-b quark."""
    pid, eta, phi = (np.asarray(v, np.float64) for v in (pid, eta, phi))
    if pid.ndim != 2 or pid.shape[1] != 2 or not (np.sort(pid, 1) == [-5, 5]).all():
        raise SystemExit("FATAL: a jet without exactly one b and one anti-b quark")
    dphi = (phi[:, 0] - phi[:, 1] + math.pi) % (2 * math.pi) - math.pi
    return np.hypot(eta[:, 0] - eta[:, 1], dphi)


def bins(dr: np.ndarray) -> np.ndarray:
    return np.digitize(dr, EDGES)


def part_of(file: np.ndarray) -> np.ndarray:
    """0 training, 1 validation, 2 test, by source file; -1 for QCD."""
    return np.where(file < 0, -1, np.array([0, 0, 0, 0, 1, 2])[file % 6])


def labels(root: pathlib.Path, out: pathlib.Path) -> None:
    import pyarrow.parquet as pq
    import stage_xbx as S
    if out.exists():
        raise SystemExit(f"FATAL: {out} exists; never overwritten")
    man = json.loads((root / "pairs/xbb/manifest.json").read_text())
    if man["salt"] != S.SALT:
        raise SystemExit("FATAL: the staging's random numbers have changed")
    sig, qcd = S.pool_index("xbb", root, man["signal_files"]), S.pool_index("qcd", root)
    if qcd[0] != man["qcd_files"]:
        raise SystemExit("FATAL: the QCD files are not the ones of the staging")
    # as in stage_xbx.pair
    rng = np.random.default_rng([S.SALT, zlib.crc32(b"xbb")])
    vs, vb, _ = S.X.matched_draw(sig[3], sig[4], qcd[3], qcd[4], man["n_val_requested"], rng)
    left_s, left_b = np.setdiff1d(np.arange(sig[1].size), vs), np.setdiff1d(np.arange(qcd[1].size), vb)
    ts, tb, info = S.X.matched_draw(sig[3][left_s], sig[4][left_s], qcd[3][left_b], qcd[4][left_b], man["n_train_requested"], rng)
    if info != man["train_draw"]:
        raise SystemExit("FATAL: the draw is not the staging's")
    ts, tb = left_s[ts], left_b[tb]

    # Delta R of the drawn signal jets, file by file
    dr = np.full(sig[1].size, np.nan)
    drawn = np.sort(np.concatenate([ts, vs]))
    for i in np.unique(sig[1][drawn]):
        rows = drawn[sig[1][drawn] == i]
        t = S.read_table(sig[0][i], GEN, S.BRANCH_MAP)
        pid, eta, phi = (t.column(c).to_pylist() for c in GEN)
        take = sig[2][rows]
        dr[rows] = delta_r(*([v[r] for r in take] for v in (pid, eta, phi)))
        print(f"  file {i}: {rows.size:,} jets", flush=True)

    k = len(man["train_shards"])
    parts = [(s, cs, cb) for s, cs, cb in zip(man["train_shards"], np.array_split(ts, k), np.array_split(tb, k))]
    got = {"train": [], "val": []}
    for name, cs, cb in parts + [("val.parquet", vs, vb)]:
        order = rng.permutation(cs.size + cb.size)
        staged = pq.read_table(root / "pairs/xbb" / name, columns=CHECKED)
        for c, col in ((CHECKED[0], 3), (CHECKED[1], 4)):
            mine = np.concatenate([sig[col][cs], qcd[col][cb]])[order]
            if not np.array_equal(np.asarray(staged.column(c), np.float64), mine):
                raise SystemExit(f"FATAL: {name}: {c} differs from the staged jets")
        got["val" if name == "val.parquet" else "train"].append(
            (np.concatenate([dr[cs], np.full(cb.size, np.nan)])[order], np.concatenate([sig[1][cs], np.full(cb.size, -1)])[order]))
    out.parent.mkdir(parents=True, exist_ok=True)
    d, f = (np.concatenate([g[j] for g in got["train"]]) for j in (0, 1))
    if np.isnan(d[f >= 0]).any():
        raise SystemExit("FATAL: a signal jet without a Delta R")
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, dr=d.astype(np.float32), source=f.astype(np.int16))
    os.replace(tmp, out)
    n = np.bincount(bins(d[f >= 0]), minlength=10)
    print(f"[labels] {d.size:,} rows, {(f >= 0).sum():,} X->bb; jets a bin {n.tolist()}", flush=True)


def readout(n_in: int, hidden=HIDDEN):
    import torch
    layers, d = [], n_in
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(0.1)]
        d = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, 10))


def rate(step: int, total: int) -> float:
    """Flat for 70% of the steps, then exponentially down to 1% of the start (weaver's flat+decay)."""
    return RATE * 0.01 ** max(0.0, (step / total - 0.7) / 0.3)


def train(x, y, part, epochs: int = EPOCHS, seed: int = 1) -> tuple[dict, np.ndarray]:
    import torch
    from xbx import Lookahead
    mean, std = x[part == 0].mean(0), x[part == 0].std(0)
    x = torch.as_tensor((x - mean) / np.where(std > 0, std, 1), dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.long)
    tr, va, te = (torch.as_tensor(np.flatnonzero(part == p)) for p in (0, 1, 2))
    torch.manual_seed(seed)
    net = readout(x.shape[1])
    inner = torch.optim.RAdam(net.parameters(), lr=RATE, betas=(0.95, 0.999), eps=1e-5)
    opt, lossf = Lookahead(inner), torch.nn.CrossEntropyLoss()
    steps = max(1, len(tr) // BATCH)
    best, history = (-1.0, None, None), []

    def predict(rows):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(x[r]).argmax(1) for r in rows.split(100_000)])

    for e in range(epochs):
        net.train()
        order = tr[torch.randperm(len(tr))]
        for i in range(steps):
            for g in inner.param_groups:
                g["lr"] = rate(e * steps + i, epochs * steps)
            pick = order[i * BATCH:(i + 1) * BATCH]
            opt.zero_grad()
            lossf(net(x[pick]), y[pick]).backward()
            opt.step()
        acc = float((predict(va) == y[va]).double().mean())
        history.append(acc)
        if acc > best[0]:
            best = (acc, e, {k: v.clone() for k, v in net.state_dict().items()})
        print(f"  epoch {e}: validation accuracy {acc:.4f}", flush=True)
    net.load_state_dict(best[2])
    p, t = predict(te).numpy(), y[te].numpy()
    acc = float((p == t).mean())
    return {"accuracy": acc, "accuracy_err_test": math.sqrt(acc * (1 - acc) / t.size), "within_one_bin": float((abs(p - t) <= 1).mean()),
            "largest_bin": float(np.bincount(t, minlength=10).max() / t.size), "best_epoch": best[1], "validation": history,
            "confusion": np.histogram2d(t, p, bins=(np.arange(11), np.arange(11)))[0].astype(int).tolist(),
            "n": [len(tr), len(va), len(te)], "correct_sha256": hashlib.sha256(np.packbits(p == t).tobytes()).hexdigest()}, p == t


def fit(model: str, checkpoint: str, which: str, root: pathlib.Path, lab: pathlib.Path, out: pathlib.Path, staged: pathlib.Path) -> None:
    if out.exists():
        raise SystemExit(f"FATAL: {out} exists; never overwritten")
    import pyarrow.parquet as pq
    L = np.load(lab)
    dr, file = L["dr"], L["source"].astype(int)
    keep, rec = file >= 0, {"model": model, "checkpoint": checkpoint, "readout": which, "hidden": list(HIDDEN), "epochs": EPOCHS}
    names = json.loads((staged / "manifest.json").read_text())["train_shards"]
    jets = {c: np.concatenate([np.asarray(pq.read_table(staged / n, columns=[c]).column(c)) for n in names]) for c in CHECKED}
    if model == "kinematics":
        x = np.log(np.stack([np.maximum(jets[c], 1.0) for c in CHECKED], 1))
    else:
        d = root / model / "xbb/train" / checkpoint
        obs = np.load(d / "observers.npz")
        for c in CHECKED:
            if not np.allclose(obs[c], jets[c], rtol=1e-6, atol=0):
                raise SystemExit(f"FATAL: {d}: {c} is not the staged jets', in order")
        x = np.load(d / ("pooled.npy" if which == "pooled" else "features.npy"))
        rec["checkpoint_sha256"] = json.loads((d / "manifest.json").read_text())["checkpoint_sha256"]
    if x.shape[0] != keep.size:
        raise SystemExit(f"FATAL: {x.shape[0]} feature rows for {keep.size} jets")
    res, correct = train(x[keep].astype(np.float32), bins(dr[keep]), part_of(file[keep]))
    rec |= res | {"labels_sha256": hashlib.sha256(lab.read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".correct.npy"), correct)        # for the test error of a difference of two models
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, out)
    print(f"[fit] {model} {which}: accuracy {rec['accuracy']:.4f} +- {rec['accuracy_err_test']:.4f} (test jets)", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("labels", "fit"))
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--checkpoint", default="best70")
    ap.add_argument("--readout", choices=("class", "pooled"), default="class")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    ap.add_argument("--features", type=pathlib.Path, default=FEATURES)
    a = ap.parse_args(argv)
    base = a.features / "bb_angle"
    if a.what == "labels":
        labels(a.root, base / "labels.npz")
    else:
        for m in a.models:
            out, have = base / a.readout / f"{m}.json", a.features / m / "xbb/train" / a.checkpoint / "manifest.json"
            if out.exists() or (m != "kinematics" and not have.exists()):
                print(f"[fit] {m}: {'done before' if out.exists() else 'no features yet'}", flush=True)
                continue
            fit(m, a.checkpoint, a.readout, a.features, base / "labels.npz", out, a.root / "pairs/xbb")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The three readouts of figure 2 on the large pair samples (audit 22 Dec 2026, both referees): X->bb against X->cc and
QCD jets with a b quark against light QCD jets, up to 200,000 background test jets in place of the 5,000 a class of the balanced
test set, so that the rejection at 90% signal efficiency can be given for every readout. Nothing is trained: the linear
and attentive probes and the fine-tuned networks are the stored ones. CPU, float32, no autocast.

    score of a pair = logsumexp(z over the signal classes) - logsumexp(z over the background classes), z the 188 logits
                      (experiments/FT/roc_points.py pair188_curves)

  frozen__<model>   one pass of the pretrained network: the class token -> the linear probe (fits_v5_probs), the
                    particle tokens -> the attentive probe (v2_attn/<model>/probe.pt)
  ft__<model>       the fine-tuned network's own output

Before the large samples each network scores the first CHECK_JETS jets of the balanced test set and must reproduce the
stored logits of that readout (the median and largest difference are recorded; more than CHECK_TOL in the median stops it).

    python3 experiments/EVAL/large_pair_scores.py --out /data/results/eval/large_pairs --group labelsets --shard 0 13

Writes <out>/<network>__<pair>.npz: row (in its source file), side (1 signal, 0 background) and one float32 score array per
readout; <network>.json (last): checkpoints, check, sample sizes. A restarted pod goes on with the next pair.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import tempfile
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
BAL = pathlib.Path("/data/finetune/jc2_bal")
PROBES, ATTN = pathlib.Path("/data/results/eval/v2_linprobe_bal"), pathlib.Path("/data/results/eval/v2_attn")
CONFIG = str(REPO / "configs/data/JetClassII_base.yaml")
PAIRS = ("bb_vs_cc", "qcd_b_vs_light")
NESTED = [f"mtx-{a}-s{k}" for a in ("l188", "l162", "r42q1", "r16q1") for k in (1, 2, 3)]
RANDOM = ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"]
FLAVOR = [f"mtx-{a}-s{k}" for a in ("flavf0", "flavf1r", "flavf1") for k in (1, 2)]
SCRATCH = [f"scratch-s{k}" for k in (1, 2, 3)]
SSL = [f"mtx-mpmcfm-s{k}" for k in (1, 2, 3)]
UNTRAINED = [f"initbn-s{k}" for k in (1, 2, 3)]
GROUPS = {"labelsets": [("frozen", m) for m in NESTED + RANDOM] + [("ft", m) for m in NESTED + RANDOM + SCRATCH],
          "flavor": [(f, m) for f in ("frozen", "ft") for m in FLAVOR],
          # the flavor-boundary runs that exist on 22 Dec and the untrained networks (user 22 Dec); the third runs later
          "added": [(f, m) for f in ("frozen", "ft") for m in FLAVOR] + [("frozen", m) for m in ["mtx-flavf0-s3"] + UNTRAINED],
          # the self-supervised runs, once the attentive probes and the fine-tuning rate (SSL_ROW_RATE) are in
          "ssl": [(f, m) for f in ("frozen", "ft") for m in SSL],
          "flavor3": [("frozen", "mtx-flavf1r-s3"), ("frozen", "mtx-flavf1-s3")],
          "flavor3-ft": [("ft", f"mtx-{a}-s3") for a in ("flavf0", "flavf1r", "flavf1")],
          # the nested sets fine-tuned on fewer jets (the networks kept: 1e4 and 1e5)
          "sizes": [("ft", f"{m}_N{n}") for n in (10_000, 100_000) for m in NESTED if "l162" not in m]}
# the runs with generator matching, a branch at a time (experiments/MTX/export_branch.py): gcont and gcls on frozen features,
# the matching branch fine-tuned too
for _r in (f"{a}{b}-s{k}" for a in ("l188", "r16q1") for b in ("gcont", "gcls") for k in (1, 2, 3)):
    GROUPS[_r] = [("frozen", f"mtx-{_r}")]
    if "gcont" in _r:
        GROUPS[f"{_r}-ft"] = [("ft", f"mtx-{_r}")]
SIDES = {"bb_vs_cc": (20_000, 200_000), "qcd_b_vs_light": (20_000, 100_000)}      # signal, background jets, drawn with SEED
SEED = 1222
CHECK_JETS, CHECK_TOL = 2048, 1e-2
BATCH, PIECE = 512, 20_000


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AP = _load("attentive_probe", "experiments/EVAL/attentive_probe.py")
EX = _load("extract_features", "experiments/EVAL/extract_features.py")
XV = _load("extract_v2", "experiments/EVAL/extract_v2.py")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def lse(z: np.ndarray) -> np.ndarray:
    m = z.max(1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]


def pair_score(z: np.ndarray, sides: tuple) -> np.ndarray:
    z = z.astype(np.float64)
    return (lse(z[:, list(sides[0])]) - lse(z[:, list(sides[1])])).astype(np.float32)


class Frozen:
    """A pretrained (or untrained) network with its two stored probes; a self-supervised one with the attentive probe
    alone, since its class token is untrained."""

    def __init__(self, model: str, dc):
        meta = json.loads((ATTN / model / "metrics.json").read_text())
        path = pathlib.Path(meta["checkpoint"])
        if sha256(path) != meta["checkpoint_sha256"]:
            raise SystemExit(f"FATAL: {path} is not the checkpoint the attentive probe was trained on")
        k = meta["num_classes"]
        self.net = EX.build_model(dc, k + meta["num_reg"] if k else 1)
        XV.load_headless(self.net, path) if k == 0 else EX.load_trunk_or_die(self.net, path, k, meta["num_reg"])
        AP.freeze(self.net)
        self.tok, self.cls = AP.TokenTap(self.net), EX.ClsTap(self.net)
        self.probe = AP.AttentiveProbe()
        self.probe.load_state_dict(torch.load(ATTN / model / "probe.pt", map_location="cpu", weights_only=True))
        self.probe.eval()
        self.meta = {"checkpoint": str(path), "checkpoint_sha256": meta["checkpoint_sha256"]}
        self.stored = {"attentive": lambda n: np.load(ATTN / model / "test_logits.npz")["logits"][:n]}
        self.lin = None
        if model in SSL:
            return
        name, ck = (model.replace("initbn", "init"), "init_bn") if model.startswith("initbn") else (model, "best70")
        self.lin = np.load(PROBES / "fits_v5_probs" / name / ck / "jc2bal_N1000000.npz")
        self.stored["linear"] = lambda n: self.linear(np.load(
            PROBES / name / "jc2bal/test" / ck / "features.npy", mmap_mode="r")[:n])

    def linear(self, x: np.ndarray) -> np.ndarray:
        z = np.full((len(x), AP.N_CLASSES), -np.inf)
        z[:, self.lin["classes"].astype(int)] = (
            (np.asarray(x, np.float64) - self.lin["scaler_mean"]) / self.lin["scaler_scale"]) @ self.lin["coef"].T + self.lin["intercept"]
        return z

    def __call__(self, inputs) -> dict:
        tok, pad = AP.trunk_tokens(self.net, self.tok, inputs, len(inputs[0]))
        with torch.no_grad():
            out = {"attentive": self.probe(tok, pad).numpy()}
        return out if self.lin is None else {**out, "linear": self.linear(self.cls.buf.float().numpy())}


def cell_dir(model: str) -> pathlib.Path:
    """The fine-tuning cell of a network; a self-supervised run's is the one the paper's table reads
    (build_ft_budget_jobs.ssl_readout_cells: run 1 from the rate search, runs 2 and 3 from their own root)."""
    run, _, n = model.removeprefix("mtx-").partition("_N")
    if model in SSL:
        key = f"leg_jc2b/{run}/N1000000/s1"
        cells = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py").ssl_readout_cells()
        if key not in cells:
            raise SystemExit(f"FATAL: {model}: the fine-tuning rate is not settled (SSL_ROW_RATE)")
        return pathlib.Path(cells[key])
    return pathlib.Path("/data/results/ft_v2/fixed_rate/leg_jc2b") / \
        (f"scratch/N1000000/{run.split('-')[1]}" if run.startswith("scratch") else f"{run}/N{n or 1000000}/s1")


class FineTuned:
    def __init__(self, model: str, dc):
        cell = cell_dir(model)
        path = cell / "net_best_epoch_state.pt"
        self.net = EX.build_model(dc, AP.N_CLASSES)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        AP.freeze(self.net)
        self.meta = {"checkpoint": str(path), "checkpoint_sha256": sha256(path),
                     "lr": json.loads((cell / "ft_manifest.json").read_text())["lr"]}
        self.stored = {"fine-tuned": lambda n: np.load(cell / "features/logits.npy", mmap_mode="r")[:n]}

    def __call__(self, inputs) -> dict:
        with torch.no_grad():
            return {"fine-tuned": self.net(*inputs).numpy()}


def stream(path, dc, tmp: pathlib.Path, first: int = 0):
    """(inputs, native labels) in file order, as the stored test scores were read; first > 0: the first jets only. The
    loader holds a whole file in memory, so the file goes through it in pieces of PIECE jets."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    names, label = list(dc.input_names), dc.label_names[0]
    piece = tmp / "piece.parquet"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=first or PIECE):
        pq.write_table(pa.Table.from_batches([batch]), piece)
        for X, y, _ in AP.loader([piece], CONFIG, BATCH):
            yield [X[k].float() for k in names], y[label].numpy().astype(np.int64)
        piece.unlink()
        if first:
            return


def check(nets: dict, dc, tmp: pathlib.Path) -> dict:
    """{network: {readout: {median and largest |difference| of the pair scores, share of equal top class}}}."""
    z = {k: {} for k in nets}
    for inputs, _ in stream(BAL / "test.parquet", dc, tmp, first=CHECK_JETS):
        for k, net in nets.items():
            for r, v in net(inputs).items():
                z[k].setdefault(r, []).append(v)
    out, sides = {}, pair_sides()
    for k, net in nets.items():
        out[k] = {}
        for r, v in z[k].items():
            v = np.concatenate(v)
            ref = np.asarray(net.stored[r](len(v)), np.float64)
            d = np.concatenate([np.abs(pair_score(v, s) - pair_score(ref, s)) for s in sides.values()])
            out[k][r] = {"jets": len(v), "median": float(np.median(d)), "largest": float(d.max()),
                         "same_top_class": float((v.argmax(1) == ref.argmax(1)).mean())}
            print("CHECK", k, r, out[k][r], flush=True)
            if not out[k][r]["median"] < CHECK_TOL:
                raise SystemExit(f"FATAL: {k} {r} does not reproduce its stored scores: {out[k][r]}")
    return out


def pair_sides() -> dict:
    """{pair: (signal native classes, background native classes)}."""
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    s = rp.pair_sides188()
    return {p: s[p] for p in PAIRS}


def sample(pair: str, tmp: pathlib.Path, limit: int, counts=None) -> tuple:
    """(parquet of the pair's test jets in file order, their rows in pairs_test, side of each)."""
    st = _load("stage_bbcc_pairs", "experiments/EVAL/stage_bbcc_pairs.py")
    with np.load(BAL / "pairs_index.npz") as z:
        sig, bkg = (z[f"test/{pair}/{s}"].astype(np.int64) for s in ("signal", "background"))
    rng = np.random.default_rng([SEED, PAIRS.index(pair)])
    sig, bkg = (rng.choice(x, min(limit or n, x.size), replace=False) for x, n in zip((sig, bkg), counts or SIDES[pair]))
    rows = np.sort(np.concatenate([sig, bkg]))
    if np.unique(rows).size != rows.size:
        raise SystemExit(f"FATAL: {pair}: a row on both sides")
    out = tmp / f"{pair}.parquet"
    st.subset([BAL / p for p in st.TEST_PARTS], rows, out)
    return out, rows, np.isin(rows, sig).astype(np.int8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--group", choices=sorted(GROUPS), required=True)
    ap.add_argument("--shard", type=int, nargs=2, required=True, metavar=("K", "N"))
    ap.add_argument("--limit", type=int, default=0, help="jets per side (a smoke run)")
    ap.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    ap.add_argument("--counts", type=int, nargs=2, metavar=("SIGNAL", "BACKGROUND"), help="jets drawn (default: SIDES)")
    a = ap.parse_args(argv)
    from weaver.utils.data.config import DataConfig
    tf32 = EX.strict_fp32()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [(f, m) for f, m in GROUPS[a.group][a.shard[0]::a.shard[1]] if not (a.out / f"{f}__{m}.json").exists()]
    if not todo:
        print("LARGE PAIR SCORES COMPLETE (nothing to do)")
        return 0
    dc = DataConfig.load(CONFIG, load_observers=True)
    nets = {f"{f}__{m}": (Frozen if f == "frozen" else FineTuned)(m, dc) for f, m in todo}
    tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")))
    chk = check(nets, dc, tmp)
    sides, jets = pair_sides(), {}
    for pair in a.pairs:
        path, rows, side = sample(pair, tmp, a.limit, a.counts)
        jets[pair] = {"signal": int((side == 1).sum()), "background": int((side == 0).sum()),
                      "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest()}
        out = {k: a.out / f"{k}__{pair}.npz" for k in nets}
        if all(f.exists() for f in out.values()):
            continue
        got, lab, t0 = {k: {} for k in nets}, [], time.time()
        for i, (inputs, y) in enumerate(stream(path, dc, tmp)):
            lab.append(y)
            for k, net in nets.items():
                for r, z in net(inputs).items():
                    got[k].setdefault(r, []).append(pair_score(z, sides[pair]))
            if i % 40 == 0:
                n = sum(map(len, lab))
                print(f"{pair} {n:,} jets, {n / (time.time() - t0):.0f} jets/s for {len(nets)} networks", flush=True)
        lab = np.concatenate(lab)
        if lab.size != rows.size or not np.array_equal(np.isin(lab, sides[pair][0]), side == 1) \
                or not np.array_equal(np.isin(lab, sides[pair][1]), side == 0):
            raise SystemExit(f"FATAL: {pair}: the streamed jets are not the staged rows with their labels")
        for k, f in out.items():
            t = f.with_suffix(".tmp.npz")
            np.savez(t, row=rows, side=side, **{r: np.concatenate(v) for r, v in got[k].items()})
            os.replace(t, f)
        path.unlink()
    for k, net in nets.items():
        doc = {"network": k, **net.meta, "check": chk[k], "jets": jets, "tf32": tf32, "script_sha256": sha256(__file__),
               "npz_sha256": {pair: sha256(a.out / f"{k}__{pair}.npz") for pair in a.pairs}}
        t = a.out / f"{k}.json.tmp"
        t.write_text(json.dumps(doc, indent=1))
        os.replace(t, a.out / f"{k}.json")
    print("LARGE PAIR SCORES COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

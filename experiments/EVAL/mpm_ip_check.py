#!/usr/bin/env python3
"""Did the masked-particle-modelling smoke encoder keep the impact parameters? (SSL re-decision, 19 Dec; zero GPU.)

The smoke failed gate 1 on d0 and dz: its L1 reconstruction of the dropped particles' signed impact parameters is no
better than the median. Two frozen checks of the 2-epoch smoke checkpoint (bestval) against its untrained start
(init_trunk.pt), on CPU; for the decision only, never a paper row.

  tokens  a ridge probe from each particle's frozen token (the trunk output after the eight particle-attention blocks,
          the input of the first class-attention block, where MPMNet.encode stops and extract_v2's pooled readout
          reads) to that particle's |tanh d0|, |tanh dz| (and, for the sign, tanh d0, tanh dz), on charged particles
          (charge != 0) of the balanced JetClass-II training set: up to --per-jet particles a jet, jets with index
          % 5 == 0 held out. Writes held-out R^2 per target for both checkpoints.
  rej     the smoke gate's X->bb vs X->cc probe on the mean token (mpm_smoke_gate's recipe and rej_at) from
          extract_v2 features with and without the input variant mqg (d0, d0err, dz, dzerr set to zero at inference,
          input_variants.py): Rej90 for bestval, init, bestval.mqg, init.mqg.
  subset  the X->bb and X->cc jets of the balanced test set, for that extraction.

    python3 experiments/EVAL/mpm_ip_check.py tokens --run-dir R --data F.parquet --out tokens.json
    python3 experiments/EVAL/mpm_ip_check.py rej --features FEAT --out rej90.json   (FEAT/{train,test}/<tag>/)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CKPTS = ("bestval", "init")
TAGS = ("bestval", "init", "bestval.mqg", "init.mqg")
TARGETS = ("abs_tanh_d0", "abs_tanh_dz", "tanh_d0", "tanh_dz")
HELD_EVERY = 5


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pick(charged: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """(N, P) bool: up to k charged particles of each jet, uniformly at random."""
    score = np.where(charged, rng.random(charged.shape), 2.0)
    rank = score.argsort(1).argsort(1)
    return charged & (rank < k)


class TokenTap:
    """The trimmed input of the embedding (N, C, P) and the per-particle tokens (N, P, C) with the real-particle mask
    (N, P), from forward pre-hooks on mod.embed and mod.cls_blocks[0] (extract_v2.PooledTap's place)."""

    def __init__(self, model):
        mod = getattr(model, "mod", model)
        self.x_in = self.tok = self.real = None
        mod.embed.register_forward_pre_hook(self._embed)
        mod.cls_blocks[0].register_forward_pre_hook(self._cls, with_kwargs=True)

    def _embed(self, _m, args):
        self.x_in = args[0].detach()

    def _cls(self, _m, args, kwargs):
        x, pad, x_cls = args[0], kwargs["padding_mask"], kwargs["x_cls"]
        n, p = pad.shape
        if tuple(x_cls.shape[:2]) == (1, n) and tuple(x.shape[:2]) == (p, n):
            x = x.transpose(0, 1)
        self.tok, self.real = x.detach().float(), ~pad.bool()


def tokens(a) -> dict:
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    from weaver.utils.data.config import DataConfig
    from weaver.utils.dataset import SimpleIterDataset
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    xv = _load("extract_v2", "experiments/EVAL/extract_v2.py")
    dc = DataConfig.load(a.data_config, load_observers=False)
    names = list(dc.input_dicts["pf_features"])
    iq, i0, iz = names.index("part_charge"), names.index("part_d0"), names.index("part_dz")
    models, taps, prov = {}, {}, {}
    for tag, path in xv.resolve_checkpoints(a.run_dir, list(CKPTS)):
        m = ex.build_model(dc, 1)
        prov[tag] = xv.load_headless(m, path)
        models[tag], taps[tag] = m.eval(), TokenTap(m)
    ds = SimpleIterDataset({"_": [str(a.data)]}, a.data_config, for_training=False, fetch_by_files=True,
                           fetch_step=1, name="mpm_ip_check")
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, num_workers=1)
    rng = np.random.default_rng(a.seed)
    feats, y, jet = {t: [] for t in models}, [], []
    n0, t0 = 0, time.time()
    with torch.no_grad():
        for X, _y, _z in loader:
            inputs = [X[k] for k in dc.input_names]
            for t, m in models.items():
                m(*inputs)
            ref = taps[CKPTS[0]]
            x_in, real = ref.x_in.numpy(), ref.real.numpy()
            sel = pick(real & (x_in[:, iq, :] != 0), a.per_jet, rng)
            for t in models:
                if taps[t].tok.shape[1] != real.shape[1] or not np.array_equal(taps[t].x_in.numpy(), x_in):
                    raise SystemExit(f"FATAL: {t} saw other inputs than {CKPTS[0]}")
                feats[t].append(taps[t].tok.numpy()[sel])
            d0, dz = x_in[:, i0, :][sel], x_in[:, iz, :][sel]
            y.append(np.stack([np.abs(d0), np.abs(dz), d0, dz], 1))
            jet.append(np.broadcast_to(np.arange(n0, n0 + sel.shape[0])[:, None], sel.shape)[sel])
            n0 += sel.shape[0]
            if a.max_jets and n0 >= a.max_jets:
                break
    y, jet = np.concatenate(y), np.concatenate(jet)
    held = jet % HELD_EVERY == 0
    out = {"run_dir": str(a.run_dir), "data": str(a.data), "n_jets": n0, "per_jet": a.per_jet,
           "n_particles_fit": int((~held).sum()), "n_particles_held": int(held.sum()),
           "targets": list(TARGETS), "target_mean_held": y[held].mean(0).round(5).tolist(),
           "target_sd_held": y[held].std(0).round(5).tolist(), "ridge_alpha": a.alpha,
           "seconds_stream": round(time.time() - t0, 1), "checkpoints": prov, "r2_held": {}}
    for t, f in feats.items():
        f = np.concatenate(f)
        sc = StandardScaler().fit(f[~held])
        r = Ridge(alpha=a.alpha).fit(sc.transform(f[~held]), y[~held])
        r2 = r2_score(y[held], r.predict(sc.transform(f[held])), multioutput="raw_values")
        out["r2_held"][t] = dict(zip(TARGETS, np.round(r2, 4).tolist()))
    return out


def rej(a) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    g = _load("mpm_smoke_gate", "experiments/MTX/mpm_smoke_gate.py")
    out = {"features": str(a.features), "probe": {"C": g.PROBE_C, "max_iter": g.PROBE_ITER}, "rej90_bb_vs_cc": {}}
    for t in TAGS:
        xa, ya = g._load(a.features / "train" / t)
        xb, yb = g._load(a.features / "test" / t)
        sc = StandardScaler().fit(xa)                       # as mpm_smoke_gate.probes: scaled on every train jet
        pa, pb = np.isin(ya, (g.BB, g.CC)), np.isin(yb, (g.BB, g.CC))
        clf = LogisticRegression(C=g.PROBE_C, max_iter=g.PROBE_ITER).fit(sc.transform(xa[pa]), (ya[pa] == g.BB))
        s = clf.decision_function(sc.transform(xb[pb]))
        sig, bkg = s[yb[pb] == g.BB], s[yb[pb] == g.CC]
        r = g.rej_at(sig, bkg)
        out["rej90_bb_vs_cc"][t] = {"rej90": round(r, 3), "n_bkg_pass": int(np.sum(bkg >= np.quantile(sig, 0.1))),
                                    "n_test_bb": int(sig.size), "n_test_cc": int(bkg.size), "n_train": int(pa.sum())}
    return out


def subset(a) -> dict:
    """The X->bb and X->cc jets of a parquet file, in order, one row group at a time (a whole-file weaver load of the
    balanced test set needs ~64Gi; these jets are the gate's Rej90 test jets)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    f = pq.ParquetFile(a.src)
    g = _load("mpm_smoke_gate", "experiments/MTX/mpm_smoke_gate.py")
    with pq.ParquetWriter(a.dst, f.schema_arrow) as w:
        n = 0
        for i in range(f.num_row_groups):
            t = f.read_row_group(i)
            t = t.filter(pc.is_in(t.column("jet_label"), pa.array([g.BB, g.CC], t.column("jet_label").type)))
            w.write_table(t)
            n += t.num_rows
    return {"src": str(a.src), "dst": str(a.dst), "labels": [g.BB, g.CC], "n_jets": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--run-dir", type=pathlib.Path, required=True)
    t.add_argument("--data", type=pathlib.Path, required=True)
    t.add_argument("--data-config", default=str(REPO / "configs/data/JetClassII_massreg.yaml"))
    t.add_argument("--max-jets", type=int, default=100_000)
    t.add_argument("--per-jet", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--alpha", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=20261219)
    r = sub.add_parser("rej")
    r.add_argument("--features", type=pathlib.Path, required=True)
    s = sub.add_parser("subset")
    s.add_argument("--src", type=pathlib.Path, required=True)
    s.add_argument("--dst", type=pathlib.Path, required=True)
    for p in (t, r, s):
        p.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    tf32 = _load("extract_features", "experiments/EVAL/extract_features.py").strict_fp32()
    doc = {"tokens": tokens, "rej": rej, "subset": subset}[a.cmd](a) | {"tf32": tf32}
    doc["script_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k in ("r2_held", "rej90_bb_vs_cc", "n_jets")}, indent=1))
    print(f"MPM IP CHECK {a.cmd.upper()} COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

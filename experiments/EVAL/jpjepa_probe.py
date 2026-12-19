#!/usr/bin/env python3
"""Frontier reference for the SSL re-decision (19 Dec): frozen linear probes on the released JetParticle-JEPA Mini
(arXiv:2606.14813; weights HF HadesGuigui/JetParticle-JEPA jpjepa_mini_pretrained.ckpt; code
github.com/Guigui14460/jetparticle-jepa) against a random-init Mini of the same code, on JetClass-I with THEIR
preprocessing (dataset._load_next) and THEIR embedding (inference.py: features reordered, jet_embedding =
all_layer_outputs[-1][0][0]). One run, different data from ours: for the decision only, never a paper row.

Readouts: cls (inference.py's jet_embedding), mean_b8 (mean over real particles after the last particle-attention
block, our pooled readout's place), mean_b7 (inference.py's part_embedding = all_layer_outputs[-4], averaged).
Probes (mpm_smoke_gate's recipe: StandardScaler + LogisticRegression C=1, 300 iterations; rej_at): H->bb vs H->cc on
--n-bbcc + --n-bbcc training jets (train_100M file --train-file), Rej at 50% and 90% signal efficiency on as many
test jets (test_20M file --test-file); 10-class accuracy on the first --n-other jets of every class in both files.

    python3 experiments/EVAL/jpjepa_probe.py --jepa-repo DIR --ckpt jpjepa_mini_pretrained.ckpt --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
import time
import types

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
BRANCHES = ["part_*", "jet_pt", "jet_energy", "jet_sdmass", "label_*"]
PER_FILE = 100_000
BB, CC = "HToBB", "HToCC"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def import_jepa(repo: pathlib.Path):
    """Their dataset.py and particle_transformer.py. dataset.py imports lightning only for its data-module class,
    which is not used here (only the module-level _load_next): a stub stands in if lightning is absent."""
    try:
        import lightning.pytorch  # noqa: F401
        stub = False
    except ImportError:
        pl = types.ModuleType("lightning.pytorch")
        pl.LightningDataModule = object
        top = types.ModuleType("lightning")
        top.pytorch = pl
        sys.modules.update({"lightning": top, "lightning.pytorch": pl})
        stub = True
    sys.path.insert(0, str(repo))
    import dataset
    import particle_transformer
    return dataset, particle_transformer, stub


def load(ds, root: pathlib.Path, folder: str, cls: str, fid: int, n: int) -> dict:
    path = root / folder / f"{cls}_{fid:03d}.root"
    a, _idx, _real = ds._load_next([str(path)], (0.0, n / PER_FILE), BRANCHES, ds.COLUMNS_GROUPS["pf_features"],
                                   maxlen=128)
    if len(a["label"]) != n:
        raise SystemExit(f"FATAL: {path}: {len(a['label'])} jets read, {n} wanted")
    return a


def embed(model, a: dict, pooled_mean, batch: int) -> dict:
    """inference.py's inputs and embedding, batch by batch; float32 (N, 128) per readout."""
    import torch
    f = a["pf_features"]
    f = torch.from_numpy(np.concatenate((f[:, :, -2:], f[:, :, :-2]), -1)).permute(0, 2, 1).contiguous()
    v = torch.from_numpy(a["pf_vectors"]).permute(0, 2, 1).contiguous()
    m = torch.from_numpy(a["pf_mask"]).permute(0, 2, 1).contiguous()
    out = {"cls": [], "mean_b8": [], "mean_b7": []}
    with torch.no_grad():
        for i in range(0, f.shape[0], batch):
            _, layers = model(f[i:i + batch], v[i:i + batch], m[i:i + batch])
            cls, pad = layers[-1][0], ~m[i:i + batch].squeeze(1).bool()
            out["cls"].append(cls[0].float().numpy())
            out["mean_b8"].append(pooled_mean(layers[-3][0], pad, cls).numpy())
            out["mean_b7"].append(pooled_mean(layers[-4][0], pad, cls).numpy())
    return {k: np.concatenate(x) for k, x in out.items()}


def probes(g, tr: dict, te: dict, ytr: np.ndarray, yte: np.ndarray, bbcc_tr, bbcc_te, ten_tr, ten_te) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    res = {}
    for k in tr:
        sc = StandardScaler().fit(tr[k][bbcc_tr])
        clf = LogisticRegression(C=g.PROBE_C, max_iter=g.PROBE_ITER).fit(sc.transform(tr[k][bbcc_tr]),
                                                                          ytr[bbcc_tr] == 1)
        s = clf.decision_function(sc.transform(te[k][bbcc_te]))
        sig, bkg = s[yte[bbcc_te] == 1], s[yte[bbcc_te] == 2]
        r = {"n_train": int(bbcc_tr.sum()), "n_test_bb": int(sig.size), "n_test_cc": int(bkg.size)}
        for eff in (0.5, 0.9):
            r[f"rej{round(eff * 100)}"] = round(g.rej_at(sig, bkg, eff), 3)
            r[f"n_bkg_pass{round(eff * 100)}"] = int(np.sum(bkg >= np.quantile(sig, 1.0 - eff)))
        sc = StandardScaler().fit(tr[k][ten_tr])
        clf = LogisticRegression(C=g.PROBE_C, max_iter=g.PROBE_ITER).fit(sc.transform(tr[k][ten_tr]), ytr[ten_tr])
        r["acc10"] = round(float(np.mean(clf.predict(sc.transform(te[k][ten_te])) == yte[ten_te])), 5)
        r["n_train10"], r["n_test10"] = int(ten_tr.sum()), int(ten_te.sum())
        res[k] = r
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jepa-repo", type=pathlib.Path, required=True)
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--jetclass", type=pathlib.Path, default=pathlib.Path("/data/JetClass/Pythia"))
    ap.add_argument("--train-file", type=int, default=0)
    ap.add_argument("--test-file", type=int, default=101)
    ap.add_argument("--n-bbcc", type=int, default=50_000)
    ap.add_argument("--n-other", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0, help="the random-init Mini's torch seed")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    import torch
    ds, pt, stub = import_jepa(a.jepa_repo)
    g = _load("mpm_smoke_gate", "experiments/MTX/mpm_smoke_gate.py")
    pooled_mean = _load("extract_v2", "experiments/EVAL/extract_v2.py").pooled_mean
    models = {"pretrained": pt.part_mini()}
    models["pretrained"].load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True)
    torch.manual_seed(a.seed)
    models["random_init"] = pt.part_mini()
    for m in models.values():
        m.eval()
    t0 = time.time()
    emb = {s: {t: [] for t in models} for s in ("train", "test")}
    lab, ten = {"train": [], "test": []}, {"train": [], "test": []}
    for split, folder, fid in (("train", "train_100M", a.train_file), ("test", "test_20M", a.test_file)):
        for cls in ds.JETCLASS_FILE_CLASS_NAMES:
            n = a.n_bbcc if cls in (BB, CC) else a.n_other
            arr = load(ds, a.jetclass, folder, cls, fid, n)
            y = arr["label"].argmax(1)
            if np.unique(y).size != 1:
                raise SystemExit(f"FATAL: {cls}_{fid:03d}.root holds labels {np.unique(y)}")
            lab[split].append(y)
            ten[split].append(np.arange(n) < a.n_other)
            for t, m in models.items():
                emb[split][t].append(embed(m, arr, pooled_mean, a.batch_size))
            print(f"{split} {cls}: {n} jets, {time.time() - t0:.0f} s", flush=True)
    y = {s: np.concatenate(lab[s]) for s in lab}
    ten = {s: np.concatenate(ten[s]) for s in ten}
    names = ds.JETCLASS_LABEL_LIST
    if names[1] != "label_Hbb" or names[2] != "label_Hcc":
        raise SystemExit(f"FATAL: label order {names[:3]}")
    bbcc = {s: np.isin(y[s], (1, 2)) for s in y}
    doc = {"jepa_repo": str(a.jepa_repo), "ckpt": str(a.ckpt),
           "ckpt_sha256": hashlib.sha256(a.ckpt.read_bytes()).hexdigest(), "lightning_stubbed": stub,
           "train": f"{a.jetclass}/train_100M/*_{a.train_file:03d}.root",
           "test": f"{a.jetclass}/test_20M/*_{a.test_file:03d}.root", "n_bbcc": a.n_bbcc, "n_other": a.n_other,
           "random_init_seed": a.seed, "probe": {"C": g.PROBE_C, "max_iter": g.PROBE_ITER},
           "seconds": None, "models": {},
           "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
           "note": "single run, JetClass-I, released code and weights: for the SSL decision only, never a paper row"}
    for t in models:
        tr = {k: np.concatenate([e[k] for e in emb["train"][t]]) for k in emb["train"][t][0]}
        te = {k: np.concatenate([e[k] for e in emb["test"][t]]) for k in emb["test"][t][0]}
        doc["models"][t] = probes(g, tr, te, y["train"], y["test"], bbcc["train"], bbcc["test"], ten["train"],
                                  ten["test"])
    doc["seconds"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["models"], indent=1))
    print("JPJEPA PROBE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

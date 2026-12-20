#!/usr/bin/env python3
"""Section 2 of the user's 20 Dec brief: checks of the flow-matching model on real data, CPU, read-only.

fitcount  2a: the pinned table's n_rows_per_target against an independent count of the fit's rows: the same files and
          jets per file through the same reader, charged = part_charge != 0 (raw -1/0/+1), against the type-based
          neutral rule the fit used (mpm.id_target in nhad, photon).
batch     2b (+ 2c's init check before the smoke): the model built by pretrain_v2's own functions from the smoke's
          arguments (seed 1) on CPU: its trunk against mtx-l188-s1's init_trunk.pt, tensor by tensor; the first
          batch (512 jets) of run 1's epoch-0 training stream through it: test 1a (blindness) on real jets, the share
          masked, mean and SD of the 7 transformed targets on charged rows, the share at the two clip values.
smoke     2c: the smoke's init_trunk.pt and epoch-0 stream record against mtx-l188-s1's.
signs     2d: on the precheck's charged tracks, how often the lifetime sign of d0 (absolute momenta, jetssl's formula)
          differs from sign(d0 sin(dphi)), and the same with the dz term removed (z0 = 0).

  python3 experiments/MTX/audit/realdata_checks.py fitcount --out F.json
  python3 experiments/MTX/audit/realdata_checks.py batch --out B.json -- <pretrain_v2 arguments of the smoke>
  python3 experiments/MTX/audit/realdata_checks.py smoke --run R --ref /data/results/mtx_v2/mtx-l188-s1 --out S.json
  python3 experiments/MTX/audit/realdata_checks.py signs --out D.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
MTX = HERE.parent
sys.path.insert(0, str(MTX))
sys.path.insert(0, str(MTX.parent.parent))
TABLE = pathlib.Path("/data/results/mtx_v2/ssl_cfm/quantiles_v1.npz")
PRECHECK = pathlib.Path("/data/results/mtx_v2/ssl_cfm/dips_precheck.json")
REF = pathlib.Path("/data/results/mtx_v2/mtx-l188-s1")


def _cfm():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mpm_cfm_checks", MTX / "mpm_cfm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, res):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


def fitcount(a) -> int:
    import torch
    import pretrain_v2 as pv
    import stream_v2 as sv
    cfm = _cfm()
    meta = json.loads(pathlib.Path(str(TABLE) + ".json").read_text())
    side = pv.sidecar(meta["data_config"])
    names = list(sv.load_config(side).input_dicts["pf_features"])
    _, type_idx, charge_idx, _ = cfm.mpm.feature_groups(names)
    n_all = n_charge = n_not_neutral = n_both = 0
    for base, jets in sorted(meta["jets_per_file"].items()):
        ds = sv.StreamDataset({"_": [f"/jc2/jet_data/{base}"]}, side, mode="val", batch_size=512)
        seen = 0
        for X, _y, z in torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0):
            take = min(len(z["_rowid"]), jets - seen)
            x, m = X["pf_features"][:take], X["pf_mask"][:take]
            real = m[:, 0, :] > 0
            ch = (x[:, charge_idx, :] != 0) & real
            nn_ = ~torch.isin(cfm.mpm.id_target(x, type_idx, charge_idx), torch.tensor(cfm.NEUTRAL_IDS)) & real
            n_all += int(real.sum()); n_charge += int(ch.sum()); n_not_neutral += int(nn_.sum())
            n_both += int((ch & nn_).sum())
            seen += take
            if seen >= jets:
                break
        print(f"{base}: {seen} jets", flush=True)
    rows = meta["n_rows_per_target"]
    _write(a.out, {"table": str(TABLE), "sha256": meta["sha256"], "n_particles_table": meta["n_particles"],
                   "n_rows_per_target": dict(zip(meta["targets"], rows)), "n_particles_recount": n_all,
                   "n_charge_nonzero": n_charge, "n_not_neutral_by_type": n_not_neutral, "n_both": n_both,
                   "ip_rows_equal_charge_nonzero": all(r == n_charge for r in rows[3:]),
                   "ip_rows_equal_not_neutral_by_type": all(r == n_not_neutral for r in rows[3:]),
                   "other_rows_equal_all": all(r == n_all for r in rows[:3])})
    return 0


def _set_trimmers(model, value):
    import torch
    for mm in model.modules():
        if type(mm).__name__ == "SequenceTrimmer":
            if torch.is_tensor(mm._counter):
                mm._counter.fill_(value)
            else:
                mm._counter = value


def batch(a) -> int:
    import torch
    from torch.utils.data import DataLoader
    import pretrain_v2 as pv
    import stream_v2 as sv
    from src.utils.reproducibility import derive_all
    cfm = _cfm()
    torch.set_num_threads(4)
    p = pv.build_parser().parse_args(a.train_args)
    p.device, p.use_amp = "cpu", False
    kind = pv.objective_kind(p)
    seeds = derive_all(p.seed)
    side = pv.sidecar(p.data_config)
    data_config = sv.load_config(side, p.extra_selection)
    ds_train = pv.train_stream(p, side, seeds)
    dev = torch.device("cpu")
    model, _ = pv.make_model(p, kind, data_config, seeds, dev)
    res = {"kind": kind, "seed": p.seed, "seeds": seeds}
    # 2c before the smoke: this model's initial trunk against the 188-class run 1's
    mine, ref = pv.trunk_state(model), torch.load(REF / "init_trunk.pt", map_location="cpu")["trunk"]
    differ = [k for k in ref if k not in mine or not torch.equal(mine[k].cpu(), ref[k].cpu())]
    res["init_trunk_vs_l188_s1"] = {"tensors": len(ref), "keys_equal": sorted(mine) == sorted(ref), "differ": differ}
    # the first batch of run 1's epoch-0 stream, as the training loop draws it
    pv.seed_all(pv.epoch_seed(seeds["dropout"], "train", 0))
    ds_train.set_epoch(0)
    X, y, Z = next(iter(DataLoader(ds_train, **pv.loader_kwargs(p, dev))))
    ins = [X[n] for n in data_config.input_names]
    res["batch"] = {"n_jets": int(ins[0].shape[0]), "rowid_first": Z["_rowid"][:5].tolist()}
    model.eval()
    _set_trimmers(model, 10 ** 6)
    with torch.no_grad():
        torch.manual_seed(5)
        o1 = model(*ins)
        torch.manual_seed(5)
        x, v, mk, _ = model.trunk.mod.trimmer(ins[1], ins[2], ins[3], None)
        drop = cfm.mpm.draw_mask(mk, model.mask_rate)
        P = ins[1].shape[-1]
        dm = torch.zeros(ins[1].shape[0], 1, P, dtype=torch.bool)
        dm[:, 0, :drop.shape[1]] = drop
        g = torch.Generator().manual_seed(9)
        f2 = torch.where(dm, ins[1] + torch.randn(ins[1].shape, generator=g), ins[1])
        f2[:, model.pt_idx] = ins[1][:, model.pt_idx]
        v2 = torch.where(dm, ins[2] * (1.5 + torch.rand(ins[2].shape[0], 1, P, generator=g)), ins[2])
        p2 = torch.where(dm, ins[0] + torch.randn(ins[0].shape, generator=g), ins[0])
        torch.manual_seed(5)
        o2 = model(p2, f2, v2, ins[3])
    real = mk[:, 0] > 0
    res["test_1a_real_batch"] = {"rows": int(drop.sum()),
                                 "decoder_output_bit_identical": bool(torch.equal(o1["sel"], o2["sel"])),
                                 "id_logits_bit_identical": bool(torch.equal(o1["id_logits"], o2["id_logits"])),
                                 "targets_changed": not bool(torch.equal(o1["raw"], o2["raw"]))}
    res["share_masked"] = {"dropped": int(drop.sum()), "real": int(real.sum()),
                           "share": float(drop.sum()) / float(real.sum())}
    z = model.decoder.qt.transform(o1["raw"])
    neutral = torch.isin(o1["tid"], torch.tensor(cfm.NEUTRAL_IDS))
    zc = z[~neutral]
    lo, hi = model.decoder.qt.clip
    res["targets_charged_rows"] = {"rows": int((~neutral).sum()), "clip": [lo, hi], "per_target": {
        name: {"mean": float(zc[:, c].mean()), "sd": float(zc[:, c].std()),
               "share_at_low_clip": float((zc[:, c] <= lo + 1e-9).double().mean()),
               "share_at_high_clip": float((zc[:, c] >= hi - 1e-9).double().mean())}
        for c, name in enumerate(cfm.TARGETS)}}
    rc, ends = o1["raw"][~neutral], (zc <= lo + 1e-9) | (zc >= hi - 1e-9)
    res["saturated_charged_rows"] = {                                       # user 20 Dec 2a: |tanh| > 1 - 1e-7
        name: {"share_saturated": float((rc[:, c].abs() > 1 - cfm.BOUNDS_THRESHOLD).double().mean()),
               "share_at_clip": float(ends[:, c].double().mean()),
               "share_saturated_and_at_clip": float(((rc[:, c].abs() > 1 - cfm.BOUNDS_THRESHOLD) & ends[:, c])
                                                    .double().mean())}
        for c, name in enumerate(cfm.TARGETS) if name in ("d0", "dz")}
    _write(a.out, res)
    return 0


def smoke(a) -> int:
    import torch
    run, ref = pathlib.Path(a.run), pathlib.Path(a.ref)
    res = {"run": str(run), "ref": str(ref)}
    if (run / "init_trunk.pt").exists():
        mine, theirs = (torch.load(d / "init_trunk.pt", map_location="cpu")["trunk"] for d in (run, ref))
        res["init_trunk"] = {"tensors": len(theirs), "keys_equal": sorted(mine) == sorted(theirs),
                             "differ": [k for k in theirs if k not in mine or not torch.equal(mine[k], theirs[k])]}
    s0 = run / "stream" / "epoch-000.json"
    if s0.exists():
        a0, b0 = (json.loads((d / "stream" / "epoch-000.json").read_text()) for d in (run, ref))
        res["stream_epoch0"] = {"run": a0["sha256"], "ref": b0["sha256"], "equal": a0["sha256"] == b0["sha256"],
                                "n_jets": [a0["n_jets"], b0["n_jets"]]}
    _write(a.out, res)
    return 0


def signs(a) -> int:
    import awkward as ak
    import torch
    cfm = _cfm()
    lut = cfm.flavour_lut().numpy()
    files = json.loads(PRECHECK.read_text())["files"]
    cols = ["part_px", "part_py", "part_pz", "part_dphi", "part_d0val", "part_dzval", "part_charge", "jet_eta",
            "jet_label"]
    keys = ("all", "bb", "b", "c", "light", "jet_eta_pos", "jet_eta_neg")
    cnt = {k: {"n": 0, "differ": 0, "differ_without_dz": 0} for k in keys}
    n_jets = 0
    for f in sorted(files):
        if n_jets >= a.max_jets:
            break
        arr = ak.from_parquet(f, columns=cols)[: a.max_jets - n_jets]
        n = len(arr)
        n_jets += n
        npart = ak.to_numpy(ak.num(arr["part_px"]))
        flat = {c: ak.to_numpy(ak.flatten(arr[c])).astype(np.float64) for c in cols if c.startswith("part_")}
        jet = np.repeat(np.arange(n), npart)
        px, py, pz = flat["part_px"], flat["part_py"], flat["part_pz"]
        jp = np.stack([np.bincount(jet, w, minlength=n) for w in (px, py, pz)], -1)
        ch = flat["part_charge"] != 0
        t = lambda z: torch.from_numpy(np.ascontiguousarray(z))                       # noqa: E731
        trk, axis = t(np.stack([px, py, pz], -1)[ch]), t(jp[jet[ch]])
        d0, dz, dphi = flat["part_d0val"][ch], flat["part_dzval"][ch], flat["part_dphi"][ch]
        s_d0 = cfm.lifetime_signs(t(d0), t(dz), trk, axis)[0].numpy()
        s_d0_nodz = cfm.lifetime_signs(t(d0), t(np.zeros_like(dz)), trk, axis)[0].numpy()
        naive = np.sign(d0 * np.sin(dphi))
        ok = (s_d0 != 0) & (naive != 0)
        fl = lut[ak.to_numpy(arr["jet_label"]).astype(np.int64)][jet[ch]]
        jeta = ak.to_numpy(arr["jet_eta"]).astype(np.float64)[jet[ch]]
        sel = {"all": ok, "jet_eta_pos": ok & (jeta > 0), "jet_eta_neg": ok & (jeta <= 0)}
        sel.update({f_: ok & (fl == i) for i, f_ in enumerate(cfm.FLAVOURS)})
        for k, s in sel.items():
            cnt[k]["n"] += int(s.sum())
            cnt[k]["differ"] += int((s_d0 != naive)[s].sum())
            cnt[k]["differ_without_dz"] += int((s_d0_nodz != naive)[s].sum())
        print(f"{f}: {n} jets", flush=True)
    for k, c in cnt.items():
        c["share_differ"] = c["differ"] / max(c["n"], 1)
        c["share_differ_without_dz"] = c["differ_without_dz"] / max(c["n"], 1)
    _write(a.out, {"files": files, "n_jets": n_jets, "rule": "lifetime sign of d0 (mpm_cfm.lifetime_signs, absolute "
                   "momenta, axis = sum of constituents) vs sign(d0 * sin(part_dphi)); tracks with either sign 0 left out",
                   "counts": cnt})
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    train_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("fitcount", "batch", "signs"):
        s = sub.add_parser(c)
        s.add_argument("--out", required=True)
        if c == "signs":
            s.add_argument("--max-jets", type=int, default=400_000)
    s = sub.add_parser("smoke")
    s.add_argument("--run", required=True)
    s.add_argument("--ref", default=str(REF))
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.train_args = train_args
    return {"fitcount": fitcount, "batch": batch, "smoke": smoke, "signs": signs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

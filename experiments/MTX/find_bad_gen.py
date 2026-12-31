#!/usr/bin/env python3
"""Which jets have generator inputs that are not finite or extreme? CPU only, reads the data, trains nothing.

    find_bad_gen.py scan  OUT.json PART PARTS          every jet of the training files (PART of PARTS)
    find_bad_gen.py replay OUT.json SEED EPOCH STEPS    the batches a run of that seed sees in that epoch, up to STEPS
"""
import glob
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import awkward as ak
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
DATA = {"Res2P": range(200), "Res34P": range(860), "QCD": range(280)}
GEN = ["aux_genpart_pt", "aux_genpart_eta", "aux_genpart_phi", "aux_genpart_mass", "aux_genpart_pid"]
JET = ["jet_pt", "jet_eta", "jet_sdmass", "jet_label"]


def scan_file(path):
    a = ak.from_parquet(path, columns=GEN + JET)
    keep = (a.jet_pt > 200) & (a.jet_pt < 2500) & (a.jet_sdmass > 20) & (a.jet_sdmass < 500)
    pt, eta, phi, m = (a[k] for k in GEN[:4])
    with np.errstate(all="ignore"):
        pz = pt * np.sinh(eta)
        f32 = np.float32(3.4e38)
        # weaver's rapidity, 0.5 log(1 + 2 pz / (E - pz)), in the float32 the network uses
        px, py = pt * np.cos(phi), pt * np.sin(phi)
        e = np.sqrt(px**2 + py**2 + pz**2 + m**2)
        n, z, e = ak.num(pt), *(np.asarray(ak.flatten(x), np.float32) for x in (pz, e))
        arg = 1 + (2 * z) / np.maximum(e - z, np.float32(1e-20))
        assert arg.dtype == np.float32
        bad = {"rapidity": ak.unflatten(~(arg > 0), n), "pz_not_finite": ~(np.abs(pz) < f32), "eta_over_10": ~(np.abs(eta) < 10), "pt_zero": ~(pt > 0),
               "other_not_finite": ~(np.isfinite(phi) & np.isfinite(m))}
    out = {"file": path.split("/")[-1], "jets": int(ak.sum(keep)), "max_abs_eta": float(ak.max(np.abs(eta))),
           "max_abs_pz": float(ak.max(np.abs(pz))), "empty": int(ak.sum(keep & (ak.num(pt) == 0))), "bad": []}
    for k, b in bad.items():
        j = np.flatnonzero(ak.to_numpy(ak.any(b, axis=1) & keep))
        out[k] = len(j)
        for i in j[:20]:
            out["bad"].append({"row": int(i), "why": k, "label": int(a.jet_label[i]), "jet_pt": float(a.jet_pt[i]),
                               **{g: ak.to_list(a[g][i]) for g in GEN}})
    return out


def scan(out, part, parts):
    files = [f"/jc2/jet_data/{k}_{i:04d}.parquet" for k, r in DATA.items() for i in r][part::parts]
    with ThreadPoolExecutor(3) as ex:
        rows = list(ex.map(scan_file, files))
    write(out, rows)
    print("files", len(rows), {k: sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k], int)}, flush=True)


def replay(out, seed, epoch, steps):
    import pretrain_v2 as P
    import torch
    from torch.utils.data import DataLoader
    import stream_v2 as sv
    from src.utils.reproducibility import derive_all
    side = glob.glob("/data/results/mtx_v2/mtx-r16q1gen-s%d/*.auto.yaml" % seed)[0]
    files = {k: [f"/jc2/jet_data/{k}_{i:04d}.parquet" for i in r] for k, r in DATA.items()}
    ds = sv.StreamDataset(files, side, mode="train", batch_size=512, seed=derive_all(seed)["data_sampling"], split_num=200,
                          fetch_step=1.0, data_fraction=0.2)
    ds.set_epoch(epoch)
    names, found = ["gen_points", "gen_features", "gen_vectors", "gen_mask"], []
    top = {n: 0.0 for n in names}
    for step, (X, y, Z) in enumerate(DataLoader(ds, batch_size=None, num_workers=5)):
        if step >= steps:
            break
        v = X["gen_vectors"].float()
        arg = 1 + (2 * v[:, 2]) / (v[:, 3] - v[:, 2]).clamp(min=1e-20)
        for i in (~(arg > 0)).any(1).nonzero().flatten().tolist():
            found.append({"step": step, "input": "rapidity", "in_batch": i, "rowid": int(Z["_rowid"][i]),
                          "values": str(v[i, :, ~(arg[i] > 0)].tolist())})
            print(found[-1], flush=True)
        for n in names:
            x = X[n].float()
            ok = torch.isfinite(x)
            top[n] = max(top[n], float(x[ok].abs().max()))
            for i in (~ok.flatten(1).all(1) | (x.abs().flatten(1).max(1).values > 1e6)).nonzero().flatten().tolist():
                found.append({"step": step, "input": n, "in_batch": i, "rowid": int(Z["_rowid"][i]), "values": str(x[i].tolist())})
                print(found[-1], flush=True)
        if step % 500 == 0:
            print("step", step, "largest finite values so far", top, flush=True)
    write(out, {"seed": seed, "epoch": epoch, "steps": steps, "largest": top, "found": found})
    print("REPLAY DONE", len(found), "entries", top, flush=True)


def write(out, obj):
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


if __name__ == "__main__":
    {"scan": scan, "replay": replay}[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))

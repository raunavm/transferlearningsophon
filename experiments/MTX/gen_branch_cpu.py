#!/usr/bin/env python3
"""The generator network of both saved runs of a seed over the jets of one epoch, on CPU in single precision: does any
batch give a value that is not finite, or one that half precision (65,504) could not hold?

    gen_branch_cpu.py REPORT.json SEED EPOCH FIRST LAST
"""
import glob
import json
import sys

import torch
from torch.utils.data import DataLoader

import find_bad_gen as F
import pretrain_v2 as P
import stream_v2 as sv
from src.utils.reproducibility import derive_all

report, (seed, epoch, first, last) = sys.argv[1], map(int, sys.argv[2:])
torch.set_num_threads(5)
nets, top, found, now = {}, {}, [], {}


def watch(run, name):
    def f(_, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        m = float(o.abs().max())
        now.setdefault(run, []).append((name, m))
        if m == m and m > top.get((run, name), (0, 0))[0]:
            top[run, name] = (m, step)
    return f


for run, k in (("l188gen", 188), ("r16q1gen", 17)):
    d = f"/data/results/mtx_v2/mtx-{run}-s{seed}"
    side = glob.glob(d + "/*.auto.yaml")[0]
    net, _ = P.build_model("experiments/MTX/ParT_sophon_arch_gen.py", sv.load_config(side),
                           {"num_classes": k, "fc_params": [(512, 0.1)]}, {"trunk_init": 1, "head_init": 2})
    net.load_state_dict(torch.load(f"{d}/net_epoch-{epoch - 1}_resume.pt", map_location="cpu", weights_only=False)["model"])
    net.train()
    for part in ("gen", "gen_proj"):
        for n, m in getattr(net, part).named_modules():
            if not list(m.children()):
                m.register_forward_hook(watch(run, f"{part}.{n}"))
    nets[run] = net
ds = sv.StreamDataset({k: [f"/jc2/jet_data/{k}_{i:04d}.parquet" for i in r] for k, r in F.DATA.items()}, side, mode="train",
                      batch_size=512, seed=derive_all(seed)["data_sampling"], split_num=200, fetch_step=1.0, data_fraction=0.2)
ds.set_epoch(epoch)
for step, (X, y, Z) in enumerate(DataLoader(ds, batch_size=None, num_workers=5)):
    if step >= last or len(found) >= 6:
        break
    if step < first:
        continue
    now.clear()
    for run, net in nets.items():
        with torch.no_grad():
            z = net.gen_proj(net.gen(X["gen_features"].float(), v=X["gen_vectors"].float(), mask=X["gen_mask"]))
        if not torch.isfinite(z).all():
            jets = (~torch.isfinite(z)).any(1).nonzero().flatten().tolist()
            found.append({"run": run, "step": step, "jets": len(jets), "first_module": next(((n, m) for n, m in now[run] if not m < float("inf")), None),
                          "rowids": [int(Z["_rowid"][j]) for j in jets[:4]]})
            print("BAD", found[-1], flush=True)
            torch.save({"X": X, "rowid": Z["_rowid"]}, report.replace(".json", f"_{run}_{step}.pt"))
    if step % 200 == 0:
        print("step", step, "largest", sorted(((round(v[0]), k, v[1]) for k, v in top.items()), reverse=True)[:4], flush=True)
rows = sorted(((v[0], *k, v[1]) for k, v in top.items()), reverse=True)
F.write(report, {"found": found, "largest": rows})
print("DONE", len(found), rows[:12], flush=True)

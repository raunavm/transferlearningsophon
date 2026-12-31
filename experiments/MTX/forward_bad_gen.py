#!/usr/bin/env python3
"""The saved networks of both runs of a seed, run forward in half precision over the jets of one epoch (no training):
which batch gives projections that are not finite, and which module first?

    forward_bad_gen.py REPORT.json SEED EPOCH STEPS      weights: after EPOCH - 1
"""
import glob
import json
import sys

import torch
from torch.utils.data import DataLoader

import catch_bad_gen as C
import find_bad_gen as F
import pretrain_v2 as P
import stream_v2 as sv
from src.utils.reproducibility import derive_all

report, (seed, epoch, steps) = sys.argv[1], map(int, sys.argv[2:])
dev = torch.device("cuda")
nets = {}
for run, k in (("l188gen", 188), ("r16q1gen", 17)):
    d = f"/data/results/mtx_v2/mtx-{run}-s{seed}"
    side = glob.glob(d + "/*.auto.yaml")[0]
    net, _ = P.build_model("experiments/MTX/ParT_sophon_arch_gen.py", sv.load_config(side),
                           {"num_classes": k, "fc_params": [(512, 0.1)], "use_amp": True}, {"trunk_init": 1, "head_init": 2})
    st = torch.load(f"{d}/net_epoch-{epoch - 1}_resume.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"])
    P.set_trimmer_counters(net, st["trimmer_counters"])
    nets[run] = net.to(dev).train()
names = list(sv.load_config(side).input_names)
ds = sv.StreamDataset({k: [f"/jc2/jet_data/{k}_{i:04d}.parquet" for i in r] for k, r in F.DATA.items()}, side, mode="train",
                      batch_size=512, seed=derive_all(seed)["data_sampling"], split_num=200, fetch_step=1.0, data_fraction=0.2)
ds.set_epoch(epoch)
top, found = {}, []
for step, (X, y, Z) in enumerate(DataLoader(ds, batch_size=None, num_workers=5)):
    if step >= steps or len(found) >= 6:
        break
    args = [X[n].to(dev) for n in names]
    for run, net in nets.items():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            big = torch.stack([o.abs().max().float() for o in net(*args)]).tolist()
        t = top.setdefault(run, [0.0] * 3)
        top[run] = [max(a, b) if b == b else a for a, b in zip(t, big)]
        if all(b < float("inf") for b in big):
            continue
        rows, out = C.first_bad(net, args)
        bad = [(~torch.isfinite(o)).flatten(1).any(1).nonzero().flatten().tolist() for o in out]
        i = next((i for i, r in enumerate(rows) if r["bad"]), 0)
        found.append({"run": run, "step": step, "largest": big, "again_bad": [len(b) for b in bad], "first": rows[max(0, i - 4):i + 3],
                      "rowids": [int(Z["_rowid"][j]) for b in bad for j in b][:8], "gen": {n: X[n][bad[2][0]].tolist() for n in names if n.startswith("gen") and bad[2]}})
        print("BAD", json.dumps(found[-1])[:6000], flush=True)
        torch.save({"X": X, "rowid": Z["_rowid"]}, report.replace(".json", f"_{run}_{step}.pt"))
    if step % 250 == 0:
        print("step", step, "largest class output, jet and generator projections", top, flush=True)
F.write(report, {"found": found, "largest": top})
print("FORWARD DONE", len(found), top, flush=True)

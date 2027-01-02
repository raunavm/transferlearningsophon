#!/usr/bin/env python3
"""CPU, read only: how large the jet projection of the matching gets in a saved network (half precision holds 65504).

    projection_range.py STATE.pt CLASSES JETS      training mode, full precision, on batches saved in gen_bad_1231
"""
import glob
import sys

import torch

import pretrain_v2 as P
import stream_v2 as sv

path, k, jets = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(1)
side = glob.glob("/data/results/mtx_v2/mtx-%s-s1/*.auto.yaml" % ("l188gen" if k == 188 else "r16q1gen"))[0]
net, _ = P.build_model("experiments/MTX/ParT_sophon_arch_gen.py", sv.load_config(side),
                       {"num_classes": k, "fc_params": [(512, 0.1)], "use_amp": False}, {"trunk_init": 1, "head_init": 2})
s = torch.load(path, map_location="cpu", weights_only=False)
net.load_state_dict(s.get("model", s))
net.train()
rows = {}
for name, m in [("branch", net.cont.norm)] + [(f"cont_proj.{i}", net.cont_proj[i]) for i in (0, 3, 6, 9)]:
    m.register_forward_hook(lambda _, i, o, n=name: rows.setdefault(n, []).append(o.detach().reshape(-1, o.shape[-1]).abs().max(1).values))
B = torch.load("/data/results/eval/gen_bad_1231/batches_s2_e14.pt", map_location="cpu", weights_only=False)
names = ("pf_points", "pf_features", "pf_vectors", "pf_mask")
n = 0
with torch.no_grad():
    for b in B.values():
        for i in range(0, 512, 128):
            if n < jets:
                net.cont_proj(net.branches(*(b[0][c][i:i + 128] for c in names[1:]))[1])
                n += 128
for name, v in rows.items():
    v = torch.cat(v)
    q = [round(float(torch.quantile(v, x)), 1) for x in (0.5, 0.9, 0.99)]
    print(path.split("mtx-")[-1], name, "jets", len(v), "median, 90%, 99%, largest", q, round(float(v.max()), 1), flush=True)

#!/usr/bin/env python3
"""The batch with the generator particle that has no finite rapidity (seed 2, epoch 14, step 3697), rebuilt by the training
loader, through the saved generator networks as in training, with and without finite_rapidity. CPU."""
import glob
import random

import torch
from torch.utils.data import DataLoader

import find_bad_gen as F
import ParT_sophon_arch_gen as A
import pretrain_v2 as P
import stream_v2 as sv
from src.utils.reproducibility import derive_all

SEED, EPOCH, STEP = 2, 14, 3697
torch.set_num_threads(2)
side = glob.glob(f"/data/results/mtx_v2/mtx-r16q1gen-s{SEED}/*.auto.yaml")[0]
ds = sv.StreamDataset({k: [f"/jc2/jet_data/{k}_{i:04d}.parquet" for i in r] for k, r in F.DATA.items()}, side, mode="train",
                      batch_size=512, seed=derive_all(SEED)["data_sampling"], split_num=200, fetch_step=1.0, data_fraction=0.2)
ds.set_epoch(EPOCH)
keep = {}
for step, (X, y, Z) in enumerate(DataLoader(ds, batch_size=None, num_workers=5)):
    if step >= STEP - 3:
        keep[step] = X, Z
    if step >= STEP + 3:
        break
    if step % 500 == 0:
        print("step", step, flush=True)
torch.save(keep, "/data/results/eval/gen_bad_1231/batches_s2_e14.pt")
for step, (X, Z) in keep.items():
    v = X["gen_vectors"].float()
    n = X["gen_mask"].sum((1, 2)).int()
    bad = ((v != A.finite_rapidity(v)).any(1) & X["gen_mask"].bool()[:, 0]).nonzero().tolist()
    print("step", step, "particles changed by the fix (jet, place)", bad, "particles in those jets", [int(n[i]) for i, _ in bad],
          "rows", [int(Z["_rowid"][i]) for i, _ in bad], "counts in the batch", torch.bincount(n.long()).tolist(), flush=True)
for run, k in (("l188gen", 188), ("r16q1gen", 17)):
    d = f"/data/results/mtx_v2/mtx-{run}-s{SEED}"
    net, _ = P.build_model("experiments/MTX/ParT_sophon_arch_gen.py", sv.load_config(glob.glob(d + "/*.auto.yaml")[0]),
                           {"num_classes": k, "fc_params": [(512, 0.1)]}, {"trunk_init": 1, "head_init": 2})
    state = torch.load(f"{d}/net_epoch-{EPOCH - 1}_resume.pt", map_location="cpu", weights_only=False)["model"]
    net.train()
    net.gen.trimmer._counter = 5                      # as in training after the first five batches
    for name, f in (("as it was", lambda v: v), ("with the fix", A.finite_rapidity)):
        out = []
        for t in range(20):
            net.load_state_dict(state)
            torch.manual_seed(t)
            random.seed(t)
            X = keep[STEP][0]
            with torch.no_grad():
                z = net.gen_proj(net.gen(X["gen_features"].float(), v=f(X["gen_vectors"].float()), mask=X["gen_mask"]))
            out.append(int((~torch.isfinite(z)).any(1).sum()))
        print(run, name, "jets without a finite result in 20 tries:", out, flush=True)
print("REPLAYED", flush=True)

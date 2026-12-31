#!/usr/bin/env python3
"""CPU, read only: how large the weights and batch-norm statistics of the matching parts are, epoch by epoch."""
import glob
import re
import torch

for run in ("l188gen-s1", "l188gen-s2", "l188gen-s3", "r16q1gen-s1", "r16q1gen-s2", "r16q1gen-s3"):
    fs = sorted(glob.glob(f"/data/results/mtx_v2/mtx-{run}/net_epoch-*_state.pt"), key=lambda f: int(re.search(r"epoch-(\d+)", f)[1]))
    for f in fs[:1] + fs[len(fs) // 2:len(fs) // 2 + 1] + fs[-1:]:
        s = torch.load(f, map_location="cpu", weights_only=False)
        s = s.get("model", s)
        s = {k: v.float() for k, v in s.items() if torch.is_tensor(v)}
        bad = [k for k, v in s.items() if not torch.isfinite(v).all()]
        lin = {k: round(float(torch.linalg.matrix_norm(v, 2)), 1) for k, v in s.items()
               if re.match(r"(cont_proj|gen_proj)\..*weight", k) and v.dim() == 2}
        top = sorted(((round(float(v.abs().max()), 1), k) for k, v in s.items() if k.split(".")[0] != "mod" and "num_batches" not in k), reverse=True)[:6]
        var = sorted((float(v.min()), k) for k, v in s.items() if "running_var" in k)[:3]
        print(run, f.split("/")[-1], "not finite:", bad, "\n   largest stretch of each layer", lin, "\n   largest entries", top, "\n   smallest variances", var, flush=True)

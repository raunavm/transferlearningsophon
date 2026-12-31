#!/usr/bin/env python3
"""How likely does the library's random trimming drop the generator particle that has no finite rapidity? CPU, reads one file."""
import awkward as ak
import numpy as np

RID = 390161409
f, row = RID >> 20, RID & (2**20 - 1)
names = [f"{k}_{i:04d}" for k, r in (("QCD", 280), ("Res2P", 200), ("Res34P", 860)) for i in range(r)]
a = ak.from_parquet(f"/jc2/jet_data/{names[f]}.parquet", columns=["aux_genpart_pt", "aux_genpart_eta", "jet_pt", "jet_sdmass", "jet_label"])
n = np.minimum(ak.to_numpy(ak.num(a.aux_genpart_pt)), 20)
print(names[f], "row", row, "eta", ak.to_list(a.aux_genpart_eta[row]), "label", int(a.jet_label[row]), "particles", int(n[row]))
keep = ak.to_numpy((a.jet_pt > 200) & (a.jet_sdmass > 20))
rng = np.random.default_rng(0)
p = []
for _ in range(4000):
    m = np.append(rng.choice(n[keep], 511), n[row])
    q = min(1, rng.uniform(0.9, 1.02))
    p.append(1 - min(1, int(np.quantile(m, q)) / n[row]))
print("counts", np.bincount(n[keep]).tolist(), "chance that the particle is dropped: %.2f" % np.mean(p))

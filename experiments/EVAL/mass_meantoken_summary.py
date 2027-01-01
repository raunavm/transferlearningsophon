"""Jet-mass resolution from the mean particle token (job mass-meantoken): each label set's runs, and the test sample's error of every difference,
200 resamplings of the same test jets for all models (ddof 1). Reads <dir>/<model>_perjet.npz and .json, writes OUT (<dir>/summary.json) once.
    python3 mass_meantoken_summary.py /data/results/eval/atlas_res_meantoken [OUT]"""
import itertools, json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

r3 = lambda s: [f"mtx-{s}-s{k}" for k in (1, 2, 3)]
SETS = {"188": r3("l188"), "162": r3("l162"), "43": r3("r42q1"), "17": r3("r16q1"), "ssl": r3("mpmcfm"),
        "random": ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"], "untrained": ["init-s1", "init-s2", "init-s3"]}
Q = (0.159, 0.5, 0.841)          # atlas_resolution.QUANTILES


def resolution(r):
    lo, mid, hi = np.quantile(r, Q)
    return 50 * (hi - lo) / mid


def main():
    d = pathlib.Path(sys.argv[1])
    to = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else d / "summary.json"
    if to.exists():
        sys.exit(f"{to} exists; not overwritten")
    R, val, rows = {}, {}, None
    for m in itertools.chain(*SETS.values()):
        z, j = np.load(d / f"{m}_perjet.npz"), json.loads((d / f"{m}.json").read_text())
        if rows is None:
            rows, mgen = z["rows"], z["genjet_sdmass"]
            soft = z["m_groomed"] / mgen
        assert (z["rows"] == rows).all() and (z["genjet_sdmass"] == mgen).all()
        R[m] = z["m_mlp"] / mgen
        val[m] = 100 * j["estimators"]["mlp"]["all"]["inclusive"]["resolution"]
        assert abs(resolution(R[m]) - val[m]) < 1e-6, (m, resolution(R[m]), val[m])
    def one(k):
        i = np.random.default_rng([20270101, k]).integers(0, len(rows), len(rows))
        return {**{m: resolution(r[i]) for m, r in R.items()}, "soft": resolution(soft[i])}
    with ThreadPoolExecutor(4) as ex:
        B = list(ex.map(one, range(200)))
    mean = {s: np.array([np.mean([b[m] for m in ms]) for b in B]) for s, ms in SETS.items()} | {"soft": np.array([b["soft"] for b in B])}
    out = {"what": "resolution (%) of the jet mass fitted from the mean particle token of frozen networks", "n_test": len(rows), "resamplings": len(B),
           "soft_drop": {"resolution": resolution(soft), "test": mean["soft"].std(ddof=1)},
           "sets": {s: {"models": ms, "resolution": [val[m] for m in ms], "test": mean[s].std(ddof=1)} for s, ms in SETS.items()},
           "test_difference": {f"{a}/{b}": (mean[a] - mean[b]).std(ddof=1) for a, b in itertools.combinations(mean, 2)}}
    to.write_text(json.dumps(out, indent=1))
    for a, b in itertools.combinations(SETS, 2):
        x, y = out["sets"][a]["resolution"], out["sets"][b]["resolution"]
        u = np.sqrt(np.var(x, ddof=1) + np.var(y, ddof=1) + out["test_difference"][f"{a}/{b}"] ** 2)
        print(f"{a} - {b}: {np.mean(x) - np.mean(y):+.2f} +- {u:.2f} (test {out['test_difference'][f'{a}/{b}']:.3f}) {'SIG' if abs(np.mean(x) - np.mean(y)) > 3 * u else 'ns'}")
    print("soft drop", out["soft_drop"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The flow-matching model's pinned quantile table, and the CPU pre-check of the lifetime signs (option H, 19 Dec).

fit       experiments/MTX/mpm_cfm.py's 7 targets, computed by mpm_cfm.raw_targets on exactly the inputs the trunk
          receives (the arm config through stream_v2's validation-mode reader: selection and transforms, no
          reweighting), from the first --jets-per-file selected jets of each TRAINING file given. As jetssl
          (notebooks/get_preprocessor.py): every real particle, the four impact-parameter columns of neutral particles
          NaN, 500 quantiles, no subsampling. Writes the table (refuses to overwrite one: it is pinned by sha256) and
          <table>.json with its inputs and <table>.ends.json with each target's share of rows at the table's two
          ends (audit S6); prints the sha256 to pin in scripts/build_mtx_launch.py.
ends      <table>.ends.json for a table fitted before fit wrote it: the same rows read again, checked against
          <table>.json, and the table's sha256.
precheck  on raw parquet (no weaver), for charged particles: the DIPS-signed d0 and dz positive fractions by QCD
          flavour (bb, b, c, light; qcd_hf_rejection's rule) and by |IP| bin, on absolute (eta, phi) from px, py, pz
          and the jet axis as the sum of the constituents (what the model does); and three checks of that choice:
          part_deta against (eta - jet_eta) * sign(jet_eta), the constituent axis against jet_eta (and jet_phi when
          the file has it), the signs from tanh-recovered values (what the model sees) against those from the raw
          d0val/dzval, and how many signs jetssl's is_centered path would get wrong if fed the flipped part_deta.
          Recorded, not decision-changing (docs/ops/ssl_redecision_1219.txt).

  python3 experiments/MTX/cfm_quantiles.py fit --data-config configs/arms/L188.yaml --files F1 F2 ... \\
      --jets-per-file 20000 --out /data/results/mtx_v2/ssl_cfm/quantiles_v1.npz
  python3 experiments/MTX/cfm_quantiles.py precheck --files Q1 Q2 ... --max-jets 400000 --out PRECHECK.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

IP_EDGES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, float("inf"))   # |d0val|, |dzval|, file units


def _cfm():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_mpm_cfm_fit", HERE / "mpm_cfm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(a, cfm):
    """(raw (M, 7) float64 with neutral IP columns NaN, {file basename: jets}): the fit's rows."""
    import torch
    import pretrain_v2 as pv
    import stream_v2 as sv
    side = pv.sidecar(a.data_config)
    dc = sv.load_config(side)
    names = list(dc.input_dicts["pf_features"])
    tidx = cfm.target_index(names)
    type_idx, charge_idx = cfm.mpm.feature_groups(names)[1:3]
    rows, per_file = [], {}
    for f in sorted(a.files):
        ds = sv.StreamDataset({"_": [f]}, side, mode="val", batch_size=a.batch_size)
        seen = 0
        for X, _y, _z in torch.utils.data.DataLoader(ds, batch_size=None, num_workers=0):
            take = min(len(_z["_rowid"]), a.jets_per_file - seen)
            x, v, m = (X[k][:take] for k in ("pf_features", "pf_vectors", "pf_mask"))
            raw = cfm.raw_targets(x, v, cfm.jet_momentum(v, m), tidx)       # (n, P, 7)
            real = m[:, 0, :] > 0
            r = raw[real].numpy()
            tid = cfm.mpm.id_target(x, type_idx, charge_idx)[real].numpy()
            neutral = np.isin(tid, cfm.NEUTRAL_IDS)
            r[np.ix_(neutral, list(cfm.IP_COLS))] = np.nan
            rows.append(r)
            seen += take
            if seen >= a.jets_per_file:
                break
        per_file[os.path.basename(f)] = seen
        print(f"{f}: {seen} jets", flush=True)
    return np.concatenate(rows), per_file


def end_shares(raw, q, cfm) -> dict:
    """Per target, the share of its rows at the table's two ends, where sklearn's bound rule (mpm_cfm.QuantileTransform)
    sends them to the clip value -5.2 / +5.2 sigma: x - 1e-7 < q[0] and x + 1e-7 > q[-1] (audit S6)."""
    out = {}
    for c, name in enumerate(cfm.TARGETS):
        x = raw[:, c][np.isfinite(raw[:, c])]
        out[name] = {"rows": int(len(x)), "q_first": float(q[c, 0]), "q_last": float(q[c, -1]),
                     "share_at_first": float(np.mean(x - cfm.BOUNDS_THRESHOLD < q[c, 0])),
                     "share_at_last": float(np.mean(x + cfm.BOUNDS_THRESHOLD > q[c, -1]))}
        if name in ("d0", "dz"):                                            # user 20 Dec 2a: saturated tanh
            sat = np.abs(x) > 1 - cfm.BOUNDS_THRESHOLD
            ends = (x - cfm.BOUNDS_THRESHOLD < q[c, 0]) | (x + cfm.BOUNDS_THRESHOLD > q[c, -1])
            out[name].update(share_saturated=float(sat.mean()), share_at_ends=float(ends.mean()),
                             share_saturated_and_at_ends=float((sat & ends).mean()))
    return out


def _write_ends(table: pathlib.Path, raw, q, sha, cfm) -> None:
    ends = {"table": str(table), "sha256": sha, "ends": end_shares(raw, q, cfm)}
    pathlib.Path(str(table) + ".ends.json").write_text(json.dumps(ends, indent=1) + "\n")
    for name, r in ends["ends"].items():
        print(f"ENDS {name}: {r['share_at_first']:.5f} at q[0] = {r['q_first']:.6g}, "
              f"{r['share_at_last']:.5f} at q[-1] = {r['q_last']:.6g} ({r['rows']} rows)", flush=True)


def fit(a) -> int:
    import pretrain_v2 as pv
    cfm = _cfm()
    out = pathlib.Path(a.out)
    if out.exists():
        print(f"FATAL: {out} exists and is pinned by its sha256; write a new version instead", flush=True)
        return 1
    raw, per_file = _rows(a, cfm)
    q, refs = cfm.fit_quantiles(raw)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = np.isfinite(raw).sum(0)
    sha = cfm.write_table(out, q, refs, n_rows=n_rows)
    meta = {"table": str(out), "sha256": sha, "targets": list(cfm.TARGETS), "target_vars": list(cfm.TARGET_VARS),
            "data_config": a.data_config, "jets_per_file": per_file, "n_particles": int(raw.shape[0]),
            "n_rows_per_target": n_rows.tolist(), "n_quantiles": cfm.N_QUANTILES,
            "neutral_ip": "NaN in the fit (charged only), as notebooks/get_preprocessor.py",
            "code": pv.code_version()}
    pathlib.Path(str(out) + ".json").write_text(json.dumps(meta, indent=1) + "\n")
    _write_ends(out, raw, q, sha, cfm)
    print(f"TABLE {out} sha256 {sha}", flush=True)
    return 0


def ends(a) -> int:
    """The end shares of a table fitted before fit wrote them: the fit's rows read again (the same files, jets per
    file and config, checked against <table>.json) against the table on disk (its sha256 checked too)."""
    cfm = _cfm()
    table = pathlib.Path(a.out)
    meta = json.loads(pathlib.Path(str(table) + ".json").read_text())
    sha = cfm.sha256_file(table)
    if sha != meta["sha256"] or a.data_config != meta["data_config"]:
        print(f"FATAL: {table} (sha256 {sha}, config {a.data_config}) is not the table of {table}.json", flush=True)
        return 1
    raw, per_file = _rows(a, cfm)
    if per_file != meta["jets_per_file"] or len(raw) != meta["n_particles"]:
        print(f"FATAL: these rows ({per_file}, {len(raw)} particles) are not the fit's "
              f"({meta['jets_per_file']}, {meta['n_particles']})", flush=True)
        return 1
    with np.load(table, allow_pickle=False) as f:
        q = f["quantiles"]
    _write_ends(table, raw, q, sha, cfm)
    return 0


def precheck(a) -> int:
    import awkward as ak
    import pyarrow.parquet as pq
    import torch
    cfm = _cfm()
    lut = cfm.flavour_lut().numpy()
    cols = ["part_px", "part_py", "part_pz", "part_deta", "part_dphi", "part_d0val", "part_dzval", "part_charge",
            "jet_eta", "jet_label"]
    nb = len(IP_EDGES) - 1
    cnt = {ip: np.zeros((len(cfm.FLAVOURS), nb, 3), dtype=np.int64) for ip in ("d0", "dz")}   # neg, zero, pos
    sum_abs_tanh_d0 = np.zeros(len(cfm.FLAVOURS))
    n_trk = np.zeros(len(cfm.FLAVOURS), dtype=np.int64)
    chk = {"n_jets": 0, "n_particles": 0, "n_charged": 0, "deta_flip_max_abs_diff": 0.0,
           "deta_unflipped_max_abs_diff": 0.0, "axis_eta_abs_diff_q99": [], "axis_phi_abs_diff_q99": [],
           "sign_d0_tanh_vs_raw_agree": 0, "sign_dz_tanh_vs_raw_agree": 0,
           "jetssl_flipped_deta_d0_sign_wrong": {"jet_eta_pos": [0, 0], "jet_eta_neg": [0, 0]},
           "jetssl_flipped_deta_dz_sign_wrong": {"jet_eta_pos": [0, 0], "jet_eta_neg": [0, 0]}}
    for f in sorted(a.files):
        if chk["n_jets"] >= a.max_jets:
            break
        use = cols + (["jet_phi"] if "jet_phi" in pq.read_schema(f).names else [])
        arr = ak.from_parquet(f, columns=use)[: a.max_jets - chk["n_jets"]]
        n = len(arr)
        chk["n_jets"] += n
        npart = ak.to_numpy(ak.num(arr["part_px"]))
        flat = {c: ak.to_numpy(ak.flatten(arr[c])).astype(np.float64) for c in cols if c.startswith("part_")}
        jet = np.repeat(np.arange(n), npart)
        jet_eta = ak.to_numpy(arr["jet_eta"]).astype(np.float64)
        px, py, pz = flat["part_px"], flat["part_py"], flat["part_pz"]
        pt = np.hypot(px, py)
        eta, phi = np.arcsinh(pz / np.maximum(pt, 1e-30)), np.arctan2(py, px)
        jp = np.stack([np.bincount(jet, w, minlength=n) for w in (px, py, pz)], -1)        # (n, 3) constituent axis
        ax_eta = np.arcsinh(jp[:, 2] / np.maximum(np.hypot(jp[:, 0], jp[:, 1]), 1e-30))
        ax_phi = np.arctan2(jp[:, 1], jp[:, 0])
        chk["n_particles"] += len(px)
        # part_deta = (eta - jet_eta) * sign(jet_eta) (scripts/stage_downstream.py), re-measured here
        flip = (eta - jet_eta[jet]) * np.sign(jet_eta[jet])
        chk["deta_flip_max_abs_diff"] = max(chk["deta_flip_max_abs_diff"], float(np.abs(flip - flat["part_deta"]).max()))
        chk["deta_unflipped_max_abs_diff"] = max(chk["deta_unflipped_max_abs_diff"],
                                                 float(np.abs(eta - jet_eta[jet] - flat["part_deta"]).max()))
        chk["axis_eta_abs_diff_q99"].append(float(np.quantile(np.abs(ax_eta - jet_eta), 0.99)))
        jet_phi = ak.to_numpy(arr["jet_phi"]).astype(np.float64) if "jet_phi" in arr.fields else None
        if jet_phi is not None:
            dphi = np.angle(np.exp(1j * (ax_phi - jet_phi)))
            chk["axis_phi_abs_diff_q99"].append(float(np.quantile(np.abs(dphi), 0.99)))
        ch = flat["part_charge"] != 0
        chk["n_charged"] += int(ch.sum())
        t = lambda z: torch.from_numpy(np.ascontiguousarray(z))                       # noqa: E731
        trk = t(np.stack([px, py, pz], -1)[ch])
        axis = t(jp[jet[ch]])
        d0, dz = flat["part_d0val"][ch], flat["part_dzval"][ch]
        s_d0, s_z0 = (s.numpy() for s in cfm.lifetime_signs(t(d0), t(dz), trk, axis))
        # what the model sees: atanh of the float32 tanh input, clamped (mpm_cfm.raw_targets)
        rec = lambda z: np.arctanh(np.clip(np.tanh(z.astype(np.float32)).astype(np.float64),          # noqa: E731
                                           -cfm.TANH_CLAMP, cfm.TANH_CLAMP))
        m_d0, m_z0 = (s.numpy() for s in cfm.lifetime_signs(t(rec(d0)), t(rec(dz)), trk, axis))
        chk["sign_d0_tanh_vs_raw_agree"] += int((m_d0 == s_d0).sum())
        chk["sign_dz_tanh_vs_raw_agree"] += int((m_z0 == s_z0).sum())
        # jetssl as written, fed JetClass-II's flipped part_deta with is_centered=True: trk_eta = part_deta + jet_eta
        jeta, jphi = jet_eta[jet[ch]], (jet_phi if jet_phi is not None else ax_phi)[jet[ch]]
        e2, p2 = flat["part_deta"][ch] + jeta, flat["part_dphi"][ch] + jphi
        trk2 = t(np.stack([pt[ch] * np.cos(p2), pt[ch] * np.sin(p2), pt[ch] * np.sinh(e2)], -1))
        jet2 = t(np.stack([np.cos(jphi), np.sin(jphi), np.sinh(jeta)], -1))
        w_d0, w_z0 = (s.numpy() for s in cfm.lifetime_signs(t(d0), t(dz), trk2, jet2))
        for key, wrong in (("jetssl_flipped_deta_d0_sign_wrong", w_d0 != s_d0),
                           ("jetssl_flipped_deta_dz_sign_wrong", w_z0 != s_z0)):
            for side, sel in (("jet_eta_pos", jeta > 0), ("jet_eta_neg", jeta <= 0)):
                chk[key][side][0] += int(wrong[sel].sum())
                chk[key][side][1] += int(sel.sum())
        fl = lut[ak.to_numpy(arr["jet_label"]).astype(np.int64)][jet[ch]]
        for ip, val, sgn in (("d0", d0, s_d0), ("dz", dz, s_z0)):
            b = np.clip(np.searchsorted(IP_EDGES, np.abs(val), side="right") - 1, 0, nb - 1)
            signed = np.abs(val) * sgn
            k = np.where(signed < 0, 0, np.where(signed > 0, 2, 1))
            q = fl >= 0
            np.add.at(cnt[ip], (fl[q], b[q], k[q]), 1)
        q = fl >= 0
        np.add.at(sum_abs_tanh_d0, fl[q], np.abs(np.tanh(d0[q])))
        np.add.at(n_trk, fl[q], 1)
        print(f"{f}: {n} jets", flush=True)
    res = {"files": sorted(a.files), "ip_edges": [e if np.isfinite(e) else "inf" for e in IP_EDGES],
           "flavours": list(cfm.FLAVOURS), "checks": chk, "by_flavour": {}}
    for i, fv in enumerate(cfm.FLAVOURS):
        rec = {"n_tracks": int(n_trk[i]), "mean_abs_tanh_d0": float(sum_abs_tanh_d0[i] / max(n_trk[i], 1))}
        for ip in ("d0", "dz"):
            c = cnt[ip][i]
            tot = c.sum(1)
            rec[ip] = {"positive_fraction_all": float(c[:, 2].sum() / max(c[:, [0, 2]].sum(), 1)),
                       "zero_count": int(c[:, 1].sum()),
                       "by_abs_bin": [{"n": int(tot[j]), "neg": int(c[j, 0]), "zero": int(c[j, 1]), "pos": int(c[j, 2]),
                                       "positive_fraction": float(c[j, 2] / max(c[j, 0] + c[j, 2], 1))}
                                      for j in range(nb)]}
        res["by_flavour"][fv] = rec
    nc = max(chk["n_charged"], 1)
    chk["sign_d0_tanh_vs_raw_agree"] /= nc
    chk["sign_dz_tanh_vs_raw_agree"] /= nc
    for key in ("jetssl_flipped_deta_d0_sign_wrong", "jetssl_flipped_deta_dz_sign_wrong"):
        chk[key] = {s: {"wrong": w, "n": n, "fraction": w / max(n, 1)} for s, (w, n) in chk[key].items()}
    chk["axis_eta_abs_diff_q99"] = max(chk["axis_eta_abs_diff_q99"] or [None])
    chk["axis_phi_abs_diff_q99"] = max(chk["axis_phi_abs_diff_q99"]) if chk["axis_phi_abs_diff_q99"] else None
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(chk, indent=1), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("fit", "ends"):
        f = sub.add_parser(cmd)
        f.add_argument("--data-config", required=True)
        f.add_argument("--files", nargs="+", required=True)
        f.add_argument("--jets-per-file", type=int, default=20_000)
        f.add_argument("--batch-size", type=int, default=512)
        f.add_argument("--out", required=True, help="the table (ends: the existing table)")
    p = sub.add_parser("precheck")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--max-jets", type=int, default=400_000)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"fit": fit, "ends": ends, "precheck": precheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

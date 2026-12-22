#!/usr/bin/env python3
"""Positive control of the self-supervised evaluation: two networks with stored results, the 188-class run 1 and the
untrained network, sent through the self-supervised path (their trunks in the self-supervised checkpoint's form,
experiments/EVAL/stage_ssl_rehearsal.py; no output layer; load_headless), on the first test jets of the stored results.

  tokens     the mean particle token of the 188-class run (extracted by the pooled-ssl job's own script) against the
             stored one, and its stored linear probe applied to it against that probe's stored probabilities
  attentive  the stored attentive probe on the tokens of the self-supervised path against its stored test logits
  route      the same network loaded as a classifier (188-class run) or as an initial trunk (untrained), on this GPU
  state      evaluation mode in every module, TF32 off, every real particle and no padded one read, the padded
             positions' contents without effect, labels in the stored order

The stored arrays are float16, written on other GPUs: a value may differ by one float16 step at its own size (0.0625
from 64 to 128) plus the float32 arithmetic of another GPU (FLOAT32_TOL; the tokens' root mean square is 16). Two logits
of a jet can be equal once stored as float16, so the largest logit's class is compared only through the logits. The two
routes on one GPU must agree exactly once both networks are warm: weaver leaves the first five calls untrimmed, and
torch runs the first calls of a scripted function unfused. The size of that effect is recorded. A failed check exits 1.

    python3 experiments/EVAL/ssl_path_control.py --out /data/control
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
EVAL, MTX = pathlib.Path("/data/results/eval"), pathlib.Path("/data/results/mtx_v2")
TEST = pathlib.Path("/data/finetune/jc2_bal/test.parquet")
CFG = "configs/data/JetClassII_massreg.yaml"
# control: (the network's stored attentive probe, its other route: checkpoint tag, classes)
CONTROLS = {"mtx-ctl188-s1": ("mtx-l188-s1", "best70", 188), "mtx-ctluntr-s1": ("initbn-s1", "init_bn", 0)}
AGREE, LOGIT_TOL, FLOAT32_TOL = 0.999, 0.05, 1e-3     # linear probe: same argmax; largest difference of a logit; of a token beyond one float16 step


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gap(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    same = a.astype(np.float16) == b.astype(np.float16)
    return {"max": float(d.max()), "mean": float(d.mean()), "p99.99": float(np.quantile(d, 0.9999)),
            "same_float16": float(same.mean()), "rms_of_reference": float(np.sqrt((b.astype(np.float64) ** 2).mean()))}


def beyond_step(a: np.ndarray, b: np.ndarray) -> float:
    """The largest |a - b| of two float16 arrays in excess of one float16 step at the value's size."""
    a, b = a.astype(np.float16), b.astype(np.float16)
    step = np.spacing(np.maximum(np.abs(a), np.abs(b))).astype(np.float64)
    return float((np.abs(a.astype(np.float64) - b.astype(np.float64)) - step).max())


def other_class(z: np.ndarray, q: np.ndarray, y: np.ndarray) -> dict:
    """The jets whose largest logit names another class in the new logits z than in the stored ones q: how many are right
    in one alone, whether q (float16) holds its largest value twice there, and z's gap between its two largest."""
    a, b, top = z.argmax(1), q.argmax(1), np.sort(z.astype(np.float64), 1)[:, -2:]
    tied, d = (q == q.max(1, keepdims=True)).sum(1) > 1, a != b
    gap2 = top[:, 1] - top[:, 0]
    return {"jets": int(d.sum()), "right_in_new_only": int((d & (a == y)).sum()), "right_in_stored_only": int((d & (b == y)).sum()),
            "right_new": int((a == y).sum()), "right_stored": int((b == y).sum()), "ties_in_stored": int(tied.sum()),
            "jets_without_a_tie_in_stored": int((d & ~tied).sum()), "largest_gap_in_new": float(gap2[d].max()) if d.any() else 0.0,
            "new_equal_to_stored": bool(np.array_equal(z, q)),
            "rows_label_new_stored_gap": [[int(i), int(y[i]), int(a[i]), int(b[i]), float(gap2[i])] for i in np.flatnonzero(d)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    import torch
    from weaver.utils.data.config import DataConfig
    xv = _load("extract_v2", "experiments/EVAL/extract_v2.py")
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    ap_ = _load("attentive_probe", "experiments/EVAL/attentive_probe.py")
    tf32, device = ex.strict_fp32(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dc = DataConfig.load(CFG, load_observers=True)
    names, label = list(dc.input_names), dc.label_names[0]
    doc, bad = {"gpu": ex.device_name(device), "tf32": tf32, "models": {}}, []

    def check(ok: bool, what: str) -> None:
        print(("ok    " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            bad.append(what)
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 off")

    def network(run: str, tag: str, classes: int):
        (t, path), = xv.resolve_checkpoints(MTX / run, [tag])
        m = ex.build_model(dc, classes or 1)
        prov = ex.load_trunk_or_die(m, path, classes, 0) if classes else xv.load_headless(m, path)
        return ap_.freeze(m.to(device)), path, prov

    stored = np.load(EVAL / "v2_linprobe_bal/mtx-l188-s1/jc2bal/test/best70/label188.npy").astype(np.int64)
    for run, (ref, tag, classes) in CONTROLS.items():
        r = doc["models"][run] = {"stored": ref}
        net, path, prov = network(run, "best70", 0)
        twin, tpath, _p = network("mtx-l188-s1", tag, classes)
        r.update(checkpoint=str(path), sha256=prov["sha256"], format=prov.get("format"), twin=str(tpath))
        check(prov.get("format") == "mpm", f"{run}: read as a self-supervised checkpoint")
        check(prov["sha256"] == json.loads(pathlib.Path("/data/stage_runs.json").read_text())["states"][run]["sha256"],
              f"{run}: the chosen epoch's file")
        check(not any(m.training for m in net.modules()), f"{run}: every module in evaluation mode")
        tap, ttap = ap_.TokenTap(net), ap_.TokenTap(twin)
        probe = ap_.AttentiveProbe().to(device).eval()
        probe.load_state_dict(torch.load(EVAL / "v2_attn" / ref / "probe.pt", map_location=device, weights_only=True))
        zs, ys, means, route, read, fill = [], [], [], 0.0, True, 0.0
        for X, y, _z in ap_.loader([TEST], CFG, 4096):
            x = [X[k].to(device) for k in names]
            if not zs:        # the first calls of both networks, for the comparison left out
                cold = ap_.trunk_tokens(net, tap, x, 512)[0]
                ap_.trunk_tokens(twin, ttap, x, 512)
            tok, pad = ap_.trunk_tokens(net, tap, x, 512)
            if not zs:
                r["first_calls_against_later"] = float((tok - cold).abs().max())
                r["same_call_twice"] = float((ap_.trunk_tokens(net, tap, x, 512)[0] - tok).abs().max())
            other, _pad = ap_.trunk_tokens(twin, ttap, x, 512)
            route = max(route, float((tok - other).abs().max()))
            real = x[names.index("pf_mask")][:, 0].bool()
            read &= bool((real.sum(1) == (~pad).sum(1)).all())
            if not zs:        # the padded positions of every input overwritten: nothing downstream may move
                dirty = [t if k == "pf_mask" else torch.where(real[:, None], t, torch.full_like(t, 7.0)) for k, t in zip(names, x)]
                fill = float((ap_.trunk_tokens(net, tap, dirty, 512)[0] - tok).abs().max())
            with torch.no_grad():
                zs.append(probe(tok, pad).float().cpu().numpy())
            n = (~pad).sum(1, keepdim=True)
            means.append((tok.sum(1) / n).float().cpu().numpy())
            ys.append(y[label].numpy())
        z, y, mean = np.concatenate(zs), np.concatenate(ys).astype(np.int64), np.concatenate(means)
        check(np.array_equal(y, stored), f"{run}: labels of the {y.size} jets in the stored order")
        check(read, f"{run}: every real particle read, no padded one")
        check(fill == 0.0, f"{run}: contents of the padded positions without effect (largest change {fill})")
        check(route == 0.0, f"{run}: tokens of the two routes identical (largest difference {route})")
        q = np.load(EVAL / "v2_attn" / ref / "test_logits.npz")["logits"]
        r["attentive_logits"] = g = gap(z, q)
        agree = float((z.argmax(1) == q.argmax(1)).mean())
        r.update(argmax_agreement=agree, accuracy=float((z.argmax(1) == y).mean()), stored_accuracy=float((q.argmax(1) == y).mean()))
        check(g["max"] < LOGIT_TOL, f"{run}: attentive logits, {g}, argmax agreement {agree}, "
              f"accuracy {r['accuracy']} (stored {r['stored_accuracy']})")
        r["other_class"] = o = other_class(z, q, y)
        print(f"      {run}: jets with another largest class, " + str({k: v for k, v in o.items() if not k.startswith("rows")}), flush=True)
        p = np.load(EVAL / "v2_pooled_bal" / run / "jc2bal/test/best70/pooled.npy")
        r["extract_against_tap"] = g = {**gap(p, mean), "beyond_one_step": beyond_step(p, mean)}
        check(g["beyond_one_step"] < FLOAT32_TOL, f"{run}: extract_v2's mean token against the probe's tokens averaged here, {g}")
        if classes:
            s = np.load(EVAL / "v2_pooled_bal" / ref / "jc2bal/test/best70/pooled.npy")
            r["mean_token"] = g = {**gap(p, s), "beyond_one_step": beyond_step(p, s)}
            check(g["beyond_one_step"] < FLOAT32_TOL, f"{run}: mean token against the stored one, {g}")
            f = np.load(EVAL / "v2_pooled_bal/fits_probs" / ref / "best70/jc2bal_N1000000.npz")
            score = lambda t: ((t.astype(np.float32) - f["scaler_mean"]) / f["scaler_scale"]) @ f["coef"].T + f["intercept"]      # noqa: E731
            u, v = score(p), score(s)
            r["linear_probe_logits"] = g = gap(u, v)
            agree = float((u.argmax(1) == v.argmax(1)).mean())
            r.update(linear_accuracy=float((f["classes"][u.argmax(1)] == y).mean()),
                     linear_stored_accuracy=float((f["classes"][v.argmax(1)] == y).mean()), linear_argmax_agreement=agree)
            check(agree >= AGREE, f"{run}: stored linear probe on the mean token, argmax agreement {agree}, accuracy "
                  f"{r['linear_accuracy']} (stored {r['linear_stored_accuracy']}), {g}")
    doc["failed"], doc["script_sha256"] = bad, hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "control.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("CONTROL " + (f"FAILED: {bad}" if bad else "PASSED"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

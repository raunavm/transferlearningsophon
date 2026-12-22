#!/usr/bin/env python3
"""Assertions the fine-tuning jobs run in-pod, kept in one tested file rather
than as shell heredocs.

    head-width  --checkpoint C --expect W     the fc output layer is W wide
    load-log    --log FILE                    weaver's "Model initialized with
                                              weights" line lists NOTHING but
                                              head keys as missing/unexpected
    features    --dir D --n N --k K           extract_features wrote N rows of
                                              128-d features, N labels, and K
                                              logits
    pred        --file pred.root --k K --n N  weaver's predict wrote N entries
                                              with K score branches
    manifest    --out FILE key=value ...      write a fine-tune's manifest
                                              (git commit, weaver, GPU, args)
    fresh-check --src S --trunk T ...         BEFORE training: mpm_init.py's
                                              converted trunk T loaded into the
                                              fine-tuning network as weaver will;
                                              every tensor equal to S's, only the
                                              fresh prefixes and the head missing

Every check exits non-zero with a sentence on failure; the job scripts run
under `set -e`, so a failed check stops the job at the point the evidence is.

THE load-log CHECK IS THE ONE THAT MATTERS. weaver loads --load-model-weights
with strict=False and only LOGS what did not match. A checkpoint from a
different key layout therefore leaves a randomly initialised trunk, trains it,
and reports a plausible accuracy. The log line is the only evidence, and this
turns it into a hard stop: anything missing or unexpected outside `mod.fc.`
(the head, which --exclude-model-weights drops on purpose) fails.

--fresh-prefix IS FOR THE SELF-SUPERVISED INIT ONLY (experiments/FT/mpm_init.py).
Masked-particle pretraining never runs the class-attention blocks, so that init
offers the particle-attention trunk alone and the prefixes named here are
REQUIRED to be missing -- exactly --expect-fresh of them. Both directions fail:
a trunk tensor that did not load, and a class-attention tensor that did.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HEAD_PREFIX = "mod.fc."


def head_width(ckpt: str) -> int:
    import torch
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
    rows = []
    for k, v in sd.items():
        if k.startswith(HEAD_PREFIX) and k.endswith(".weight") and getattr(v, "ndim", 0) == 2:
            m = re.search(r"\.(\d+)\.weight$", k)
            rows.append((int(m.group(1)) if m else -1, int(v.shape[0])))
    if not rows:
        raise SystemExit(f"FAIL head-width: no {HEAD_PREFIX}*.weight in {ckpt}")
    return max(rows)[1]


def parse_load_log(text: str) -> tuple[list[str], list[str]]:
    """The two key lists from weaver's 'Model initialized with weights' block."""
    m = re.search(r"Model initialized with weights from .*?Missing: (\[.*?\]).*?Unexpected: (\[.*?\])",
                  text, re.S)
    if not m:
        raise SystemExit("FAIL load-log: no 'Model initialized with weights' block in the log "
                         "-- --load-model-weights did not run")
    import ast
    return ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))


def check_load_log(path: str, fresh: tuple = (), expect_fresh: int | None = None) -> None:
    missing, unexpected = parse_load_log(pathlib.Path(path).read_text(errors="replace"))
    n_fresh = sum(1 for k in missing if k.startswith(tuple(fresh))) if fresh else 0
    if fresh and n_fresh != expect_fresh:
        raise SystemExit(f"FAIL load-log: {n_fresh} tensors under {list(fresh)} started fresh, "
                         f"expected {expect_fresh}. Fewer means the init carried tensors it "
                         f"must not (untrained class-attention weights were LOADED); more "
                         f"means the model is not the one this count was measured on.")
    bad_m = [k for k in missing if not k.startswith((HEAD_PREFIX,) + tuple(fresh))]
    bad_u = [k for k in unexpected if not k.startswith(HEAD_PREFIX)]
    if bad_m or bad_u:
        raise SystemExit(f"FAIL load-log: trunk keys did not load -- missing {bad_m[:5]} "
                         f"unexpected {bad_u[:5]} ({len(bad_m)} / {len(bad_u)} outside the head). "
                         f"The trunk would train from random init.")
    if not missing:
        raise SystemExit("FAIL load-log: nothing was excluded -- the head was loaded too, so "
                         "--exclude-model-weights did not match mod.fc.*")
    if fresh:
        print(f"PASS load-log: particle-attention trunk loaded; {n_fresh} tensors under "
              f"{list(fresh)} and the head start fresh, nothing else missing or unexpected")
        return
    print(f"PASS load-log: trunk loaded; head re-initialised "
          f"({len(missing)} head tensors missing, {len(unexpected)} unexpected, all under {HEAD_PREFIX})")


def fresh_check(model, state: dict, src: dict, fresh: tuple, expect_fresh: int,
                exclude: str = r"mod\.fc\..*", src_prefix: str = "trunk.") -> tuple[dict, bool]:
    """The converted self-supervised init `state` (mpm_init.py) loaded into the fine-tuning network `model` as weaver
    0.4.17 loads --load-model-weights (keys re.match-ing a comma-separated --exclude-model-weights pattern dropped, then
    load_state_dict(strict=False); tests/test_ft_init_loading.py _weaver_0417_load), BEFORE any training, so a bad init
    stops the cell before its GPU time and not in load-log after it. (record, ok):
    ok iff exactly `expect_fresh` tensors under `fresh` and the head (HEAD_PREFIX) are missing and nothing else, nothing
    is unexpected, and every loaded tensor equals the model's after the load and the source checkpoint's (`src`, keys
    src_prefix + key). The record's keys are the dress rehearsal's convert/fresh_check.json (20 Dec)."""
    import torch
    state = {k: v for k, v in state.items() if not any(re.match(p, k) for p in exclude.split(","))}
    missing, unexpected = model.load_state_dict(state, strict=False)
    fresh_k = sorted(k for k in missing if k.startswith(fresh))
    head = sorted(k for k in missing if k.startswith(HEAD_PREFIX))
    other = sorted(set(missing) - set(fresh_k) - set(head))
    now = model.state_dict()
    loaded = all(k in now and torch.equal(now[k], v) for k, v in state.items())
    same = all(src_prefix + k in src and torch.equal(src[src_prefix + k], v) for k, v in state.items())
    rec = dict(converted=len(state), fresh=len(fresh_k), head=len(head), other_missing=other,
               unexpected=sorted(unexpected), values_loaded=loaded, values_equal_source=same)
    ok = len(fresh_k) == expect_fresh and bool(head) and not other and not unexpected and loaded and same
    return rec, ok


def build_network(network: str, data_config: str, num_classes: int):
    """The fine-tuning network as weaver builds it: --network-config's get_model(data config, -o num_classes K,
    -o fc_params '[(512,0.1)]'), the cells' options."""
    import importlib.util
    from weaver.utils.data.config import DataConfig
    spec = importlib.util.spec_from_file_location("_fresh_check_net", network)
    net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net)
    model, _ = net.get_model(DataConfig.load(data_config), num_classes=num_classes, fc_params=[(512, 0.1)])
    frozen = sorted(n for n, p in model.named_parameters() if not p.requires_grad)
    if frozen:
        raise SystemExit(f"FAIL fresh-check: {network} freezes {len(frozen)} parameters: {frozen[:5]}")
    return model


def run_fresh_check(a) -> None:
    """fresh-check: fresh_check on build_network's model; the record to --out; non-zero exit on failure."""
    import torch
    rec, ok = fresh_check(build_network(a.network, a.data_config, a.num_classes),
                          torch.load(a.trunk, map_location="cpu", weights_only=True),
                          torch.load(a.src, map_location="cpu", weights_only=True),
                          tuple(a.fresh_prefix), a.expect_fresh, src_prefix=a.src_prefix)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))
    if not ok:
        raise SystemExit("FAIL fresh-check: " + json.dumps(rec))
    print(f"PASS fresh-check: {rec['converted']} trunk tensors loaded and equal to {a.src}; {rec['fresh']} under "
          f"{list(a.fresh_prefix)} and {rec['head']} head tensors start fresh, nothing else missing or unexpected")


def check_features(d: str, n: int, k: int) -> None:
    import numpy as np
    d = pathlib.Path(d)
    F = np.load(d / "features.npy")
    L = np.load(d / "label188.npy")
    G = np.load(d / "logits.npy")
    if F.shape != (n, 128) or L.shape != (n,) or G.shape != (n, k):
        raise SystemExit(f"FAIL features: shapes {F.shape} {L.shape} {G.shape}, want ({n},128) ({n},) ({n},{k})")
    if not np.isfinite(F).all() or not np.isfinite(G).all():
        raise SystemExit("FAIL features: non-finite values")
    print(f"PASS features: {n} jets, 128-d, {k} logits, finite")


def check_pred(path: str, k: int, n: int) -> None:
    import uproot
    with uproot.open(path) as f:
        tree = f[[x for x in f.keys() if not x.startswith("_")][0]]
        scores = [b for b in tree.keys() if b.startswith("score_")]
        if len(scores) != k:
            raise SystemExit(f"FAIL pred: {len(scores)} score_* branches, want {k}: {scores}")
        if tree.num_entries != n:
            raise SystemExit(f"FAIL pred: {tree.num_entries} entries, want {n}")
    print(f"PASS pred: {n} entries, {k} score branches")


TRAINING_CODE = ("experiments/FT/ft_weaver.py", "experiments/E1/seed_weaver.py", "experiments/FT/early_stop.py",
                 "experiments/FT/fill_config.py")


def write_manifest(out: str, kv: list[str]) -> None:
    rec = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for item in kv:
        key, _, val = item.partition("=")
        rec[key] = val
    try:
        rec["repo_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                            text=True, timeout=10).stdout.strip()
    except Exception:
        rec["repo_commit"] = None
    try:        # weaver-core defines no __version__ (every manifest before 2026-11-15 recorded null): the installed package's
        from importlib.metadata import version
        rec["weaver_version"] = version("weaver-core")
    except Exception:
        rec["weaver_version"] = None
    try:
        import torch
        rec["torch_version"] = torch.__version__
        rec["gpu_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        rec["torch_version"] = rec["gpu_device_name"] = None
    rec["node_name"] = os.environ.get("NODE_NAME")
    rec["gpu_product_pin"] = os.environ.get("GPU_PRODUCT")
    ck = rec.get("checkpoint")
    if ck and os.path.exists(ck):
        import hashlib
        rec["checkpoint_sha256"] = hashlib.sha256(pathlib.Path(ck).read_bytes()).hexdigest()
        # A CONVERTED init (experiments/FT/mpm_init.py) lives in the pod, so its
        # path and hash say nothing about which pretraining run it came from.
        side = pathlib.Path(ck + ".json")
        if side.exists():
            rec["checkpoint_provenance"] = json.loads(side.read_text())
    sub = rec.get("subset")
    if sub and os.path.exists(sub):
        rec["subset_bytes"] = os.path.getsize(sub)
        # The bytes this cell trains and validates on, so a later reuse of the cell
        # can be checked exactly (experiments/FT/ft_v2.py ref_cell_problem).
        import hashlib
        val = pathlib.Path(rec.get("val") or pathlib.Path(sub).parent / "val.parquet")   # a cell's own val= wins
        for key, f in (("subset_sha256", pathlib.Path(sub)), ("val_sha256", val)):
            if f.exists():
                h = hashlib.sha256()
                with open(f, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 22), b""):
                        h.update(chunk)
                rec[key] = h.hexdigest()
        if val.exists():
            rec["val"] = str(val)
    # What compared cells must share (PI 2026-11-15): the bytes of the code and configs that train, not the commit id.
    import hashlib
    code = list(TRAINING_CODE) + [rec[k] for k in ("data_config", "network") if rec.get(k)]
    rec["training_code_sha256"] = {f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
                                   for f in code if pathlib.Path(f).is_file()}
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(rec, indent=2))
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("head-width")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--expect", type=int, required=True)
    b = sub.add_parser("load-log")
    b.add_argument("--log", required=True)
    b.add_argument("--fresh-prefix", nargs="+", default=[],
                   help="key prefixes REQUIRED to be missing besides the head "
                        "(the self-supervised init only)")
    b.add_argument("--expect-fresh", type=int, default=None)
    c = sub.add_parser("features")
    c.add_argument("--dir", required=True)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--k", type=int, required=True)
    d = sub.add_parser("pred")
    d.add_argument("--file", required=True)
    d.add_argument("--k", type=int, required=True)
    d.add_argument("--n", type=int, required=True)
    e = sub.add_parser("manifest")
    e.add_argument("--out", required=True)
    e.add_argument("kv", nargs="*")
    f = sub.add_parser("fresh-check")
    f.add_argument("--src", required=True, help="the pretraining checkpoint mpm_init.py converted")
    f.add_argument("--trunk", required=True, help="mpm_init.py's output, the file weaver will load")
    f.add_argument("--network", required=True, help="the cell's --network-config")
    f.add_argument("--data-config", required=True)
    f.add_argument("--num-classes", type=int, required=True)
    f.add_argument("--fresh-prefix", nargs="+", required=True)
    f.add_argument("--expect-fresh", type=int, required=True)
    f.add_argument("--src-prefix", default="trunk.",
                   help="the source checkpoint's prefix before mod.*; '' for mpm_init.py --supervised")
    f.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "head-width":
        w = head_width(args.checkpoint)
        if w != args.expect:
            raise SystemExit(f"FAIL head-width: {w}, want {args.expect} ({args.checkpoint})")
        print(f"PASS head-width: {w}")
    elif args.cmd == "load-log":
        if bool(args.fresh_prefix) != (args.expect_fresh is not None):
            raise SystemExit("FAIL load-log: --fresh-prefix and --expect-fresh go together")
        check_load_log(args.log, tuple(args.fresh_prefix), args.expect_fresh)
    elif args.cmd == "features":
        check_features(args.dir, args.n, args.k)
    elif args.cmd == "pred":
        check_pred(args.file, args.k, args.n)
    elif args.cmd == "manifest":
        write_manifest(args.out, args.kv)
    elif args.cmd == "fresh-check":
        run_fresh_check(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

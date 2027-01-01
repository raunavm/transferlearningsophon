#!/usr/bin/env python3
"""Copy the present resonance study (xbx_data.py) from /data into this checkout's experiments/FIGS/data/v2/xbx_v3 and
update index.json. Reads through the running copy pod; commits nothing.

    python3 scripts/ops/pull_xbx_v3.py --check         # what is finished on the volume, copies nothing
    python3 scripts/ops/pull_xbx_v3.py                 # every file, or none while one is missing
    python3 scripts/ops/pull_xbx_v3.py --ssl           # the same with the self-supervised runs' fits, when the model's
                                                       # other results come in too (ssl_test_numbers.py refuses to run
                                                       # beside a real product of that model)
    python3 scripts/ops/pull_xbx_v3.py --part DIR      # what is finished, into a folder outside the data, for a look

The files switch every resonance number of the paper at once (xbx_data.new)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/FIGS"))
import xbx_data as XD  # noqa: E402

FITS, FITS_INIT, SCRATCH, STAGE = "/data/results/eval/xbx_v3/fits", "/data/results/eval/xbx_v3/initbn/fits", "/data/results/xbx/scratch_v3", "/data/xbx/v3"
MANIFEST = ("batch_size", "ft_seed", "gpu_device_name", "init", "lr", "lr_schedule", "epochs", "weight_decay", "n_train",
            "node_name", "repo_commit")
EPOCHS = 50


def sources() -> dict[str, str]:
    """{path in the paper's data: file on the volume} of every fit, the self-supervised runs' included."""
    out = {}
    for rel in XD.products() + XD.ssl_products():
        _, kind, *rest = rel.split("/")
        if kind in ("class", "pooled", "ssl"):
            out[rel] = "/".join([FITS_INIT if rest[-1].startswith("init") else FITS, "pooled" if kind == "ssl" else kind, *rest])
        elif kind == "scratch":
            out[rel] = f"{SCRATCH}/{rest[0]}/{rest[1].removesuffix('.json')}/endpoints.json"
    return out


def scratch_runs() -> list[str]:
    return [f"{s}/s{k}" for s in XD.SIGNALS for k in XD.SCRATCH_SEEDS]


def needed() -> list[str]:
    """Every file on the volume that must be there before anything is copied."""
    return sorted(sources().values()) + [f"{SCRATCH}/{r}/{f}" for r in scratch_runs() for f in
                                         ("DONE", "best_epoch.json", "ft_manifest.json", "train.log")] + \
        [f"{STAGE}/{p}/manifest.json" for s in XD.SIGNALS for p in (f"pairs/{s}", f"{s}/eval")]


REMOTE = """
import json, pathlib
NEED, KEEP = json.loads('''%s''')
lack = [p for p in NEED if not pathlib.Path(p).is_file()]
have = [p for p in NEED if p not in lack and p.rsplit('/', 1)[1] != 'DONE'] if KEEP == 'part' or KEEP == 'all' and not lack else []
print(json.dumps({'missing': lack, 'files': {p: pathlib.Path(p).read_text(errors='replace') for p in have}}))
"""


def staging(read) -> dict:
    """The counts the text quotes, from the manifests of the training pairs and of the test samples."""
    out = {}
    for s in XD.SIGNALS:
        pair, test = json.loads(read(f"{STAGE}/pairs/{s}/manifest.json")), json.loads(read(f"{STAGE}/{s}/eval/manifest.json"))
        if test["eval_fraction"] != 1.0 or pair["signal"] != s or test["name"] != s:
            raise SystemExit(f"FATAL: {s}: the test sample is not the whole one, or a manifest of another signal")
        out[s] = {"n_train_per_class": pair["train_draw"]["n_per_class"], "n_val_per_class": pair["val_draw"]["n_per_class"],
                  "n_selected": pair["val_draw"]["signal_pool"], "n_qcd_heldout": pair["val_draw"]["qcd_pool"],
                  "signal_files": len(pair["signal_files"]), "head_samples": pair["head_samples"],
                  "n_test": sum(test["outputs"].values()), "test_files": len(test["outputs"]),
                  "written_utc": pair["written_utc"]}
    return out


def gpu_hours(log: str) -> float:
    """The hours of the epochs in the log, each from its first training line to its validation accuracy."""
    at = lambda t: datetime.datetime.strptime(t, "%Y-%m-%d %H:%M:%S")          # noqa: E731
    line = r"(?m)^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] INFO: (?:\x1b\[1m)?Epoch #(\d+)"
    start = {int(e): at(t) for t, e in re.findall(line + r" training", log)}
    end = {int(e): at(t) for t, e in re.findall(line + r": Current validation metric", log)}
    if set(start) != set(end) or len(start) != EPOCHS:
        raise SystemExit(f"FATAL: {len(start)} epochs begun and {len(end)} validated in a training log, not {EPOCHS}")
    return sum((end[e] - start[e]).total_seconds() for e in start) / 3600


def training(read, run: str) -> dict:
    """One from-scratch run's record, in the form of xbx_scratch_training/curves.json."""
    d = f"{SCRATCH}/{run}"
    log, best, man = read(f"{d}/train.log"), json.loads(read(f"{d}/best_epoch.json")), json.loads(read(f"{d}/ft_manifest.json"))
    val = [float(x) for x in re.findall(r"Current validation metric: ([\d.]+|nan)", log)]
    pairs = [(float(a), float(b)) for a, b in re.findall(r"Train AvgLoss: ([\d.]+|nan|inf), AvgAcc: ([\d.]+|nan)", log)]
    if {len(val), len(pairs), best["n_epochs"]} != {EPOCHS}:
        raise SystemExit(f"FATAL: {run}: {len(pairs)} epochs of training, {len(val)} of validation in the log, not {EPOCHS}")
    bad = [i for i, (x, _) in enumerate(pairs) if not x < float("inf")]
    return {"best_epoch": best, "first_nonfinite_epoch": bad[0] if bad else None, "manifest": {k: man.get(k) for k in MANIFEST},
            "train_acc": [b for _, b in pairs], "train_loss": [a for a, _ in pairs],
            "gpu_hours": round(gpu_hours(log), 2), "train_log_sha256": hashlib.sha256(log.encode()).hexdigest(), "val_metric": val}


def files(got: dict, ssl: bool, part: bool = False) -> dict[str, str]:
    """{path in the paper's data: text} of the copied files."""
    read = got.__getitem__
    out = {rel: got[src] for rel, src in sources().items() if src in got and (ssl or part or "/ssl/" not in rel)}
    for t in out.values():
        json.loads(t)
    dump = lambda d: json.dumps(d, indent=1, sort_keys=True) + "\n"        # noqa: E731
    if not part or all(f"{STAGE}/{p}/manifest.json" in got for s in XD.SIGNALS for p in (f"pairs/{s}", f"{s}/eval")):
        out[XD.STAGING] = dump(staging(read))
    if not part:
        out[XD.TRAINING] = dump({"root": SCRATCH, "runs": {r: training(read, r) for r in scratch_runs()}})
    return out


def write(new: dict[str, str], data: pathlib.Path, index: bool = True) -> None:
    for rel, text in new.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode())
    if index:
        f = data / "index.json"
        doc = json.loads(f.read_text()) | {rel: hashlib.sha256(t.encode()).hexdigest() for rel, t in new.items()}
        f.write_text(json.dumps(dict(sorted(doc.items())), indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only say what is finished")
    ap.add_argument("--ssl", action="store_true", help="the self-supervised runs' fits too")
    ap.add_argument("--part", type=pathlib.Path, metavar="DIR", help="copy what is finished into DIR, outside the data")
    a = ap.parse_args()
    data = REPO / "experiments/FIGS/data/v2"
    if a.part and data in (a.part.resolve(), *a.part.resolve().parents):
        raise SystemExit("FATAL: --part writes outside the paper's data")
    names = subprocess.run(["kubectl", "get", "pods", "-n", "cms-ml", "-o", "name", "--field-selector", "status.phase=Running",
                            "--request-timeout=30s"], capture_output=True, text=True, check=True).stdout.split()
    pod = next((p for p in names if p.startswith("pod/pull-host-raunav-")), None)
    if pod is None:
        raise SystemExit("FATAL: no running copy pod (experiments/FIGS/k8s/job-pull-host-raunav.yaml)")
    keep = "none" if a.check else "part" if a.part else "all"
    r = subprocess.run(["kubectl", "exec", "-i", "-n", "cms-ml", pod, "--", "python3", "-"], text=True, capture_output=True,
                       input=REMOTE % json.dumps([needed(), keep]), timeout=900)
    if r.returncode:
        raise SystemExit(f"FATAL: {pod}: {r.stderr[-500:]}")
    got = json.loads(r.stdout)
    n = len(needed())
    print(f"{n - len(got['missing'])} of {n} files on the volume; missing:")
    print("\n".join("  " + p for p in got["missing"]) or "  none")
    if a.check:
        return 0
    if got["missing"] and not a.part:
        return 1
    new = files(got["files"], a.ssl, bool(a.part))
    write(new, a.part or data, index=not a.part)
    if not a.part:
        XD.check(data)
        print(XD.status(data))
    print(f"{len(new)} files written to {a.part or data / XD.ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

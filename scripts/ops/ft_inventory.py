"""Read-only inventory of every fine-tuning cell on /data (user 2026-12-12, item 0): one JSON line per cell with its
path, training size, seed, init, schedule (from ft_manifest.json, else from weaver's argument dump in train.log), and
whether it finished; plus its wall time (first ATTEMPTS stamp to DONE) for cost. A cell is a directory named s<seed>
under one named N<size>, or any directory holding ft_manifest.json or train.log. Writes nothing on /data.

python3 ft_inventory.py /data/results > inventory.jsonl
"""
import datetime
import json
import os
import re
import sys

ARGS = ("num_epochs", "steps_per_epoch", "samples_per_epoch", "steps_per_epoch_val", "samples_per_epoch_val", "start_lr",
        "lr_scheduler", "batch_size", "data_train", "data_val", "load_model_weights", "optimizer_option", "in_memory")
SKIP = {"features", "features_herwig", "net", "preds", "pred", "__pycache__"}


def weaver_args(log: str) -> dict:
    out = {}
    try:
        with open(log, errors="replace") as f:
            head = f.read(200_000)
    except OSError:
        return out
    for a in ARGS:
        m = re.search(rf"\('{a}', ([^)]*\)?)\)", head)
        if m:
            out[a] = m.group(1)[:200]
    out["checks_logged"] = len(re.findall(r"Processed \d+ entries", head))
    return out


def stamp(path: str):
    try:
        with open(path) as f:
            return f.readline().split()[0]
    except (OSError, IndexError):
        return None


def mtime(path: str):
    try:
        return datetime.datetime.utcfromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        return None


def cell(d: str, files: set) -> dict:
    rec = {"path": d, "done": "DONE" in files, "diverged": "DIVERGED" in files,
           "partial": ".partial." in d, "start": stamp(os.path.join(d, "ATTEMPTS")),
           "end": mtime(os.path.join(d, "DONE")) if "DONE" in files else None,
           "files": sorted(files)[:25]}
    m = re.search(r"/N(\d+)/s(\d+)", d)
    if m:
        rec["n"], rec["seed"] = int(m.group(1)), int(m.group(2))
    if "ft_manifest.json" in files:
        try:
            rec["manifest"] = json.load(open(os.path.join(d, "ft_manifest.json")))
        except (OSError, ValueError) as e:
            rec["manifest_error"] = str(e)
    for log in ("train.log", "stdout.log"):
        if log in files:
            rec["weaver"] = weaver_args(os.path.join(d, log))
            break
    if "early_stop.json" in files:
        try:
            es = json.load(open(os.path.join(d, "early_stop.json")))
            rec["early_stop"] = {k: es.get(k) for k in ("best_epoch", "last_epoch", "stopped", "reason")}
        except (OSError, ValueError):
            pass
    return rec


def main(roots):
    for root in roots:
        for d, dirs, files in os.walk(root):
            files = set(files)
            is_cell = bool(re.search(r"/N\d+/s\d+$", d)) or "ft_manifest.json" in files or "train.log" in files
            if is_cell:
                print(json.dumps(cell(d, files)), flush=True)
                dirs[:] = []
                continue
            dirs[:] = [x for x in dirs if x not in SKIP]


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Extract the features of several models in one pod: the pod keeps its GPU and takes the next open model until none is
left, a few models at a time (one extraction leaves most of a GPU idle; its loader is the limit).

Each model runs exactly the commands of its own spec experiments/XBS/k8s/ext/job-xbx-ext-x-<model>-raunav.yaml. A model is
claimed by creating <locks>/<model>; the claim is renewed every minute, and one that was not renewed for 15 minutes (a lost
pod) may be taken over. A split that is complete is skipped by extract_v2.py itself.

    python3 experiments/XBS/extract_pool.py --at-once 2 --models r16q1-s2 r16q1-s3 ...
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = pathlib.Path("/data/results/eval/xbx_v3")
LINE = 0.90      # of /data
SPLITS = ("xbb/train", "xbb/val", "xbb/eval", "xbs/train", "xbs/val", "xbs/eval", "qcd/eval")
STALE = 900


def script(model: str) -> str:
    """The commands of the model's own spec, from its first input check to its last split."""
    text = (REPO / f"experiments/XBS/k8s/ext/job-xbx-ext-x-{model}-raunav.yaml").read_text()
    m = re.search(r"^ +\[ -f /data/xbx/v3/pairs/xbb/DONE \].*?^ +extract qcd/eval [^\n]*\n", text, re.M | re.S)
    if not m or m[0].count("          extract x") != 6:
        raise SystemExit(f"FATAL: {model}: the spec's commands were not found")
    return "set -euo pipefail\nhalt () { exit $?; }\n" + textwrap.dedent(m[0])


def run_name(model: str) -> str:
    """The folder of a model's features, as its spec names it."""
    return re.search(r"OUT=/data/results/eval/xbx_v3/([\w-]+)/\$1", script(model))[1]


def complete(folder: pathlib.Path) -> bool:
    return all((folder / s / "xbx.json").exists() and any((folder / s).glob("*/manifest.json")) for s in SPLITS)


def claim(lock: pathlib.Path) -> bool:
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - lock.stat().st_mtime < STALE:
            return False
        lock.rename(lock.with_name(f"{lock.name}.lost.{os.uname().nodename}.{time.time_ns()}"))   # one pod wins
        lock.mkdir()
        return True
    except OSError:
        return False


def work(models: list, locks: pathlib.Path, failed: list, root: pathlib.Path = ROOT, every: float = 60) -> None:
    for model in models:
        if complete(root / run_name(model)) or not claim(locks / model):
            continue
        disk = shutil.disk_usage(root if root.exists() else "/")
        if (disk.total - disk.free) / disk.total > LINE:
            (locks / model).rmdir()
            raise SystemExit("FATAL: the volume is above its line")
        print(f"[pool] {model} started", flush=True)
        p = subprocess.Popen(["bash", "-c", script(model)], cwd=REPO)
        while p.poll() is None:
            os.utime(locks / model)
            time.sleep(every if p.poll() is None else 0)
        ok = p.returncode == 0 and complete(root / run_name(model))
        print(f"[pool] {model} {'DONE' if ok else f'FAILED, exit {p.returncode}'}", flush=True)
        if not ok:
            failed.append(model)
        (locks / model).rmdir()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--at-once", type=int, default=2)
    ap.add_argument("--locks", type=pathlib.Path, default=ROOT / "locks")
    a = ap.parse_args(argv)
    for m in a.models:
        script(m)
    failed: list = []
    threads = []
    for k in range(a.at_once):
        threads.append(threading.Thread(target=work, args=(a.models, a.locks, failed)))
        threads[-1].start()
        time.sleep(20)
    for t in threads:
        t.join()
    print(f"[pool] finished; failed here: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

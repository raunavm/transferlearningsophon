#!/usr/bin/env python3
"""Start the CPU fit of every model of the extended resonance study once its features are complete (the pool extracts
several models in one job, so job_queue.py cannot wait for them), and keep the copy pod alive. Restart: same command."""
import csv
import datetime
import json
import pathlib
import re
import subprocess
import time

import bounded

HERE = pathlib.Path(__file__).resolve().parents[2]
EXT = HERE / ".claude/worktrees/xbx-extended/experiments/XBS/k8s/ext"
STEMS = sorted(p.name[len("job-xbx-ext-x-"):-len("-raunav.yaml")] for p in EXT.glob("job-xbx-ext-x-*-raunav.yaml"))
LOOK = """
import json, pathlib
R = pathlib.Path("/data/results/eval/xbx_v3")
S = ("xbb/train", "xbb/val", "xbb/eval", "xbs/train", "xbs/val", "xbs/eval", "qcd/eval")
print(json.dumps([d.name.removeprefix("mtx-") for d in R.iterdir() if not any((R / "fits" / t / "xbs" / f"{d.name}.json").exists() for t in ("class", "pooled")) and all((d / s / "xbx.json").exists() and any((d / s).glob("*/manifest.json")) for s in S)]))
"""


def kubectl(*a):
    rc, out, _ = bounded.run(["kubectl", "--request-timeout=40s", *a], cwd=HERE)
    return out if rc == 0 else None


def say(*a):
    print(f"{datetime.datetime.now(datetime.timezone.utc):%d %b %H:%M}", *a, flush=True)


while True:
    pods, jobs = kubectl("get", "pods", "-n", "cms-ml", "--no-headers"), kubectl("get", "jobs", "-n", "cms-ml", "-o", "json")
    if pods is None or jobs is None or "raunav" not in pods:
        time.sleep(60)
        continue
    host = re.search(r"^(pull-host-raunav-\S+)\s+\S+\s+(\S+)", pods, re.M)
    if not re.search(r"^pull-host-raunav-\S+\s+1/1\s+Running", pods, re.M):
        if host is None or host[2] in ("Completed", "Error", "Failed"):
            kubectl("delete", "job", "pull-host-raunav", "-n", "cms-ml")
            say("copy pod renewed", kubectl("apply", "-f", "experiments/FIGS/k8s/job-pull-host-raunav.yaml"))
        time.sleep(90)
        continue
    pod = re.search(r"^(pull-host-raunav-\S+)\s+1/1\s+Running", pods, re.M)[1]
    have = {j["metadata"]["name"] for j in json.loads(jobs)["items"]}
    todo = [s for s in STEMS if f"xbx-ext-fit-{s}-raunav" not in have]
    if not todo:
        break
    out = kubectl("exec", "-n", "cms-ml", pod, "--", "python3", "-c", LOOK)
    ready = [s for s in todo if out and s in json.loads(out)]
    if not ready:
        time.sleep(120)
        continue
    s = ready[0]
    r = kubectl("apply", "-f", str(EXT / f"job-xbx-ext-fit-{s}-raunav.yaml"))
    say(f"fit {s}", "started" if r else "refused, trying again", f"({len(todo)} left)")
    if r:
        with open(HERE / "experiments/RUNS.csv", "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow([f"xbx-ext-fit-{s}-raunav", f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%MZ}",
                "running", f"probes of {s} on the extended samples (CPU; tag mtx-xbx.1)", f"experiments/XBS/k8s/ext/job-xbx-ext-fit-{s}-raunav.yaml"])
    time.sleep(75)
say("every fit started")

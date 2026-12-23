#!/usr/bin/env python3
"""Start jobs in the order of a list, one at a time, only while fewer than 40 pods with raunav in the name exist.

    python3 scripts/ops/job_queue.py LIST

A line of LIST: job name | jobs that must be Complete first (comma, may be empty) | reason for RUNS.csv | spec file, or "run: command"
(a command writes its own row, as run_tests.py does). A job that exists on the cluster is not started again. Restart: same command."""
import csv
import datetime
import json
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parents[2]
CAP, GAP = 40, 75


def kubectl(*a):
    r = subprocess.run(["kubectl", "--request-timeout=40s", *a], capture_output=True, text=True, cwd=HERE)
    return r.stdout if r.returncode == 0 else None


def say(*a):
    print(f"{datetime.datetime.now(datetime.timezone.utc):%d %b %H:%M}", *a, flush=True)


todo = [[x.strip() for x in l.split("|", 3)] for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]
while todo:
    jobs, pods = kubectl("get", "jobs", "-n", "cms-ml", "-o", "json"), kubectl("get", "pods", "-n", "cms-ml", "--no-headers")
    if jobs is None or pods is None or "raunav" not in pods:
        time.sleep(60)
        continue
    state = {}
    for j in json.loads(jobs)["items"]:
        done = [c["type"] for c in j["status"].get("conditions", []) if c["status"] == "True"]
        state[j["metadata"]["name"]] = "Complete" if "Complete" in done else "Failed" if "Failed" in done else "active"
    for t in [t for t in todo if t[0] in state]:
        say(t[0], "exists already,", state[t[0]])
        todo.remove(t)
    for t in [t for t in todo if any(state.get(d) == "Failed" for d in t[1].split(",") if d)]:
        say(t[0], "NOT STARTED, a job it needs failed:", t[1])
        todo.remove(t)
    n = len(re.findall(r"^\S*raunav\S*\s+\S+\s+(?:Running|Pending|Terminating|ContainerCreating|Init\S*)", pods, re.M))
    ready = [t for t in todo if all(state.get(d) == "Complete" for d in t[1].split(",") if d)]
    if ready and n < CAP:
        name, _, why, what = ready[0]
        cmd = what[4:].strip() if what.startswith("run:") else f"kubectl apply -f {what}"
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=HERE)
        if r.returncode:
            say(name, "launch refused, trying again:", (r.stderr or r.stdout).strip()[-200:])
        else:
            if not what.startswith("run:"):
                now = f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%MZ}"
                with open(HERE / "experiments/RUNS.csv", "a", newline="") as f:
                    csv.writer(f, lineterminator="\n").writerow([name, now, "running", why, what.split(".claude/worktrees/")[-1].split("/", 1)[1] if ".claude" in what else what])
            say(name, "started at", n, "pods")
            todo.remove(ready[0])
            time.sleep(GAP)
            continue
    time.sleep(20)
say("queue empty")

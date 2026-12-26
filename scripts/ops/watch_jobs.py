#!/usr/bin/env python3
"""Watches the paper's running jobs (read-only) and exits, printing them, as soon as there are new events:
a pod started, finished or failed (or one replaced after an eviction), a job Complete or Failed, a training pod with an
error or a silent log, an epoch of EPOCHS finished, /data at 88% or more, or kubectl failing for 10 minutes.

    WATCH_STATE=<file> python3 -u scripts/ops/watch_jobs.py [--seed] [more job names]

The training jobs are always watched. Seen events are kept in $WATCH_STATE (default watch_jobs_state.txt, next to this
file, not committed), so a restart repeats nothing; --seed records what is there now without reporting it. Checks every
2 minutes."""
import json
import os
import pathlib
import re
import sys
import time

import bounded

NS = "cms-ml"
SSL = [f"mtx2-mpmcfm-s{k}-raunav" for k in (1, 2, 3)]
SEED = "--seed" in sys.argv
JOBS = SSL + [a for a in sys.argv[1:] if a != "--seed"]
EPOCHS = {(j, e) for j in SSL for e in (56, 78)}           # the learning rate starts to fall; the run is about to end
STATE = pathlib.Path(__file__).with_name(os.environ.get("WATCH_STATE", "watch_jobs_state.txt"))      # one file per watcher


def kubectl(*a):
    rc, out, err = bounded.run(["kubectl", "-n", NS, "--request-timeout=40s", *a])
    if rc:
        raise RuntimeError(err[-200:])
    return out


def events():
    out = []
    jobs = json.loads(kubectl("get", "jobs", *JOBS, "--ignore-not-found", "-o", "json") or "{}")
    jobs = {j["metadata"]["name"]: j for j in (jobs.get("items", [jobs] if "metadata" in jobs else []))}
    pods = json.loads(kubectl("get", "pods", "-l", f"job-name in ({','.join(JOBS)})", "-o", "json"))["items"]
    for n, j in jobs.items():
        for c in j["status"].get("conditions", []):
            if c["type"] in ("Complete", "Failed") and c["status"] == "True":
                out.append(f"{n} {j['metadata']['uid'][:8]} {c['type'].upper()} {c.get('reason', '')}")
    for p in pods:
        n, job, phase = p["metadata"]["name"], p["metadata"]["labels"]["job-name"], p["status"].get("phase")
        run = [s for s in p["status"].get("containerStatuses", []) if "running" in s["state"] or "terminated" in s["state"]]
        if run:
            out.append(f"{n} STARTED on {p['spec'].get('nodeName')}")
        if phase in ("Succeeded", "Failed", "Unknown"):
            code = [s["state"].get("terminated", {}).get("exitCode") for s in run]
            out.append(f"{n} pod {'FINISHED' if phase == 'Succeeded' else phase.upper()} exit {code} {p['status'].get('reason', '')}")
        if job in SSL and phase == "Running":
            log = kubectl("logs", n, "--since=45m")
            started = time.mktime(time.strptime(p["status"]["startTime"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
            if not log.strip() and time.time() - started > 5400:
                out.append(f"{n} log silent for 45 min at {time.strftime('%H:%M')}")
            for e, rest in re.findall(r"epoch (\d+) done:(.*)", log):
                if (job, int(e)) in EPOCHS:
                    out.append(f"{job} epoch {e} done{rest}")
            out += [f"{n} {ln[:200]}" for ln in log.splitlines() if re.search(r"Traceback|FATAL|non-finite", ln)]
    copy = [p["metadata"]["name"] for p in json.loads(kubectl("get", "pods", "-l", "job-name=pull-host-raunav", "-o", "json"))["items"]
            if p["status"].get("phase") == "Running"]
    if copy and (use := int(kubectl("exec", copy[0], "--", "sh", "-c", "df --output=pcent /data | tail -1 | tr -dc 0-9"))) >= 88:
        out.append(f"/data at {use}%")
    return out


fails = 0
while True:
    seen = set(STATE.read_text().splitlines()) if STATE.exists() else set()
    try:
        new = [e for e in dict.fromkeys(events()) if e not in seen]
        fails = 0
    except Exception as e:                      # a failed query is retried; five in a row are an event
        fails += 1
        new = [f"kubectl failing: {e}"] if fails >= 5 else []
    if fails == 0 and SEED:
        STATE.write_text("\n".join([*sorted(seen), *new]) + "\n")
        print(len(new), "events recorded as seen")
        sys.exit(0)
    if new:
        print("\n".join(new), flush=True)
        if fails < 5:
            STATE.write_text("\n".join([*sorted(seen), *new]) + "\n")
        sys.exit(0)
    time.sleep(int(os.environ.get("WATCH_EVERY", "120")))

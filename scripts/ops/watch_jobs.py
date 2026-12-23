#!/usr/bin/env python3
"""Watches the paper's running jobs (read-only) and exits, printing them, as soon as there are new events:
a job of JOBS that finished or failed, a job of WAITING whose pod started, a training pod restarted or with a silent
log, an epoch of EPOCHS finished, /data at 88% or more, or kubectl failing for 10 minutes. Seen events are kept in
watch_jobs_state.txt or $WATCH_STATE (not committed), so a restart repeats nothing. Checks every 2 minutes."""
import json
import os
import pathlib
import re
import sys
import time

import bounded

NS = "cms-ml"
SSL = [f"mtx2-mpmcfm-s{k}-raunav" for k in (1, 2, 3)]
WAITING = [f"mtx2-mpmcfm-s{k}-fast-raunav" for k in (1, 2, 3)]
FLAV = ["mtx2-flavf1r-s3-raunav", "mtx2-flavf1-s3-raunav"]
JOBS = SSL + WAITING + FLAV + ["meantoken-x-rand2p4-s2-rand2p5-s2-raunav", "pull-host-raunav"] + sys.argv[1:]
EPOCHS = {(j, e) for j in (SSL[0], WAITING[0]) for e in (18, 38)}
STATE = pathlib.Path(__file__).with_name(os.environ.get("WATCH_STATE", "watch_jobs_state.txt"))      # one file per watcher


def kubectl(*a):
    rc, out, err = bounded.run(["kubectl", "-n", NS, "--request-timeout=40s", *a])
    if rc:
        raise RuntimeError(err[-200:])
    return out


def events():
    out = []
    jobs = {j["metadata"]["name"]: j for j in json.loads(kubectl("get", "jobs", *JOBS, "--ignore-not-found", "-o", "json") or "{}").get("items", [])}
    pods = json.loads(kubectl("get", "pods", "-l", f"job-name in ({','.join(JOBS)})", "-o", "json"))["items"]
    for n, j in jobs.items():
        for c in j["status"].get("conditions", []):
            if c["type"] in ("Complete", "Failed") and c["status"] == "True":
                out.append(f"{n} {j['metadata']['uid'][:8]} {c['type']} {c.get('reason', '')}")
    for p in pods:
        n, job, phase = p["metadata"]["name"], p["metadata"]["labels"]["job-name"], p["status"].get("phase")
        if job in WAITING and phase != "Pending":
            out.append(f"{n} started: phase {phase} on {p['spec'].get('nodeName')}")
        if job in SSL + FLAV + JOBS[8:9] and phase in ("Failed", "Unknown"):
            out.append(f"{n} pod {phase} {p['status'].get('reason', '')}")
        if job in SSL + WAITING + FLAV and phase == "Running":
            log = kubectl("logs", n, "--since=45m")
            idle = job in WAITING and not re.search(r"epoch \d+ done", kubectl("logs", n, "--tail=2000"))     # still waiting for FAST_GO
            started = time.mktime(time.strptime(p["status"]["startTime"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
            if not idle and not log.strip() and time.time() - started > 5400:
                out.append(f"{n} log silent for 45 min at {time.strftime('%H:%M')}")
            for e, rest in re.findall(r"epoch (\d+) done:(.*)", log):
                if (job, int(e)) in EPOCHS:
                    out.append(f"{job} epoch {e} done{rest}")
            out += [f"{n} {ln[:200]}" for ln in log.splitlines() if re.search(r"Traceback|FATAL|non-finite", ln)]
        if job == "pull-host-raunav" and phase == "Running":
            use = int(kubectl("exec", n, "--", "sh", "-c", "df --output=pcent /data | tail -1 | tr -dc 0-9"))
            if use >= 88:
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
    if new:
        print("\n".join(new), flush=True)
        if fails < 5:
            STATE.write_text("\n".join([*sorted(seen), *new]) + "\n")
        sys.exit(0)
    time.sleep(120)

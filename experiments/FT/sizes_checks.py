#!/usr/bin/env python3
"""The checks before the sizes read-out (user 14 Dec ~18:15, 1), on every cell of sizes_row_cells(with_search=True).
Run in the read-only pull pod by scripts/ops/sizes_checks.sh, which prepends EXPECTED (the builder's cells as JSON).
Per cell, raw facts only (the wrapper applies the rules):
  state     DONE / DIVERGED / running (a folder without DONE) / missing
  manifest  the recorded spec against the builder's (task, init, size, seed, rate, checks, steps per check, head rate)
  log       one weaver run in train.log (one args block, load_epoch None) whose checks are 0..EP-1 in order, once each
  attempts  ATTEMPTS lines and set-aside .partial folders (a retry starts a new folder and a new run from step 0)
  best      best check, its value, and whether it lies in the last 10% of the steps ((k+1) chk > 0.9 S)
  lean      pred_lean.npz: jets, accuracy, sha256 of the labels (the same test set in every cell of a task)
"""
import hashlib
import json
import pathlib
import re
import sys

EXPECTED = globals().get("EXPECTED", [])
CHECK = re.compile(r"Epoch #(\d+): Current validation metric")


def cell_facts(c: dict) -> dict:
    d = pathlib.Path(c["out"])
    r = {"out": c["out"], "task": c["task"], "n": c["n"], "init": c["init"] or "scratch", "s": c["s"], "lr": c["lr"]}
    partials = sorted(d.parent.glob(d.name + ".partial.*"))
    r["partials"] = len(partials)
    if not d.is_dir():
        r["state"] = "missing"
        return r
    r["state"] = "DONE" if (d / "DONE").exists() else "DIVERGED" if (d / "DIVERGED").exists() else "running"
    att = d / "ATTEMPTS"
    r["attempt_lines"] = [ln for ln in att.read_text(errors="replace").splitlines() if ln.strip()] if att.exists() else []
    m = json.loads((d / "ft_manifest.json").read_text()) if (d / "ft_manifest.json").exists() else {}
    want = {"task": c["task"], "init": c["init"] or "scratch", "n_train": str(c["n"]), "ft_seed": str(c["s"]),
            "lr": c["lr"], "max_epochs": str(c["epochs"]), "steps_per_epoch": str(c["spe"] // 512),
            "head_lr_mult": c["mult"] or "1", "val_rule": "fixed-set-in-memory"}
    r["manifest_diff"] = {k: [m.get(k), v] for k, v in want.items() if m.get(k) != v}
    r["data_config"], r["num_classes"] = m.get("data_config"), m.get("num_classes")
    r["subset_sha256"], r["val_sha256"], r["repo_commit"] = m.get("subset_sha256"), m.get("val_sha256"), m.get("repo_commit")
    log = d / "train.log"
    if log.exists():
        t = log.read_text(errors="replace")
        checks = [int(x) for x in CHECK.findall(t)]
        r["args_blocks"] = t.count("INFO: args:")
        r["load_epoch_none"] = "('load_epoch', None)" in t
        r["checks_in_order"] = checks == list(range(c["epochs"]))
        r["n_checks"], r["first_check"] = len(checks), checks[0] if checks else None
    es = d / "early_stop.json"
    if es.exists():
        e = json.loads(es.read_text())
        b, ep = e.get("best_epoch"), c["epochs"]
        r.update({"best_epoch": b, "epochs": ep, "epochs_completed": e.get("epochs_completed"),
                  "best_metric": e.get("best_metric"),
                  "best_is_max": e.get("metrics") and e["best_metric"] == max(e["metrics"].values()),
                  "best_in_last_10pct": b is not None and (b + 1) > 0.9 * ep})
        early = [v for k, v in e.get("metrics", {}).items() if int(k) + 1 <= 0.9 * ep]
        r["best_first_90pct"] = max(early) if early else None
    p = d / "pred_lean.npz"
    if p.exists():
        import numpy as np
        z = np.load(p)
        pred, lab = z["pred"].astype(np.int64), z["label"].astype(np.int64)
        r.update({"lean_jets": int(lab.size), "lean_acc": float((pred == lab).mean()),
                  "label_sha256": hashlib.sha256(z["label"].tobytes()).hexdigest()[:16]})
    return r


def summarize(raw: list, metrics: dict | None = None, k: int = 5) -> str:
    """The four checks as text (run on the laptop on the pulled facts). metrics: sizes_metrics.json, for the lean check
    (accuracy from pred_lean.npz, here recomputed in the pod, against the read-out's value) on k cells per task."""
    import collections
    import random
    out = []
    st = collections.Counter(r["state"] for r in raw)
    out.append(f"1 completeness: {len(raw)} cells expected; " + ", ".join(f"{v} {k_}" for k_, v in sorted(st.items())))
    groups = collections.defaultdict(list)
    for r in raw:
        groups[(r["task"], r["n"], r["init"].rsplit("-s", 1)[0])].append(r)
    for g, rs in sorted(groups.items()):
        bad = [r for r in rs if r["state"] != "DONE"]
        if bad:
            out.append(f"  gap {g}: " + "; ".join(f"{r['init'] if r['init'] != 'scratch' else 'seed ' + str(r['s'])} {r['state']}" for r in bad))
    done = [r for r in raw if r["state"] == "DONE"]
    unclean = [r for r in done if r.get("manifest_diff") or r.get("args_blocks") != 1 or not r.get("load_epoch_none")
               or not r.get("checks_in_order") or r.get("epochs_completed") != r.get("epochs") or not r.get("best_is_max")]
    retried = [r for r in done if r["partials"] or len(r.get("attempt_lines", [])) > 1]
    out.append(f"2 clean runs: {len(done)} DONE cells; {len(unclean)} fail (spec, one run, checks 0..EP-1, best = max); "
               f"{len(retried)} were retried, each final folder one run from check 0")
    for r in unclean:
        out.append(f"  FAIL {r['out']}: manifest {r.get('manifest_diff')}, args {r.get('args_blocks')}, "
                   f"load_epoch None {r.get('load_epoch_none')}, checks {r.get('n_checks')} from {r.get('first_check')}")
    copies = [r for r in done if any("copy" in ln or re.search(r"rows-[a-z0-9]+a100-raunav", ln) for ln in r.get("attempt_lines", [])[-1:])]
    out.append(f"  copies moved into place: {len(copies)}, spec mismatches among them: "
               f"{sum(bool(r.get('manifest_diff')) for r in copies)}: " + "; ".join(f"{r['task']} {r['n']} {r['init']}" for r in copies))
    for key in ("data_config", "num_classes", "val_sha256"):
        for t in sorted({r["task"] for r in done}):
            vals = collections.Counter(str(r.get(key)) for r in done if r["task"] == t)
            out.append(f"  {t} {key}: {dict(vals)}")
    subs = collections.defaultdict(set)
    for r in done:
        subs[(r["task"], r["n"])].add(r.get("subset_sha256"))
    out.append("  one training subset per (task, size): " + str(all(len(v) == 1 for v in subs.values())))
    late = [r for r in done if r.get("best_in_last_10pct")]
    out.append(f"3 training length: {len(late)} of {len(done)} DONE cells have the best check in the last 10% of steps")
    for r in late:
        out.append(f"  LATE {r['out']}: best check {r['best_epoch']} of {r['epochs']}, {r['best_metric']:.5f} vs "
                   f"{r['best_first_90pct']:.5f} best in the first 90% (+{100 * (r['best_metric'] - r['best_first_90pct']):.3f} points)")
    labs = collections.defaultdict(set)
    for r in done:
        if "label_sha256" in r:
            labs[r["task"]].add((r["label_sha256"], r["lean_jets"]))
    out.append("4 lean outputs: test labels per task " + str({t: sorted(v) for t, v in labs.items()}))
    if metrics is not None:
        rng = random.Random(20261214)
        for t in sorted({r["task"] for r in done}):
            lean = sorted((r for r in done if r["task"] == t and "lean_acc" in r), key=lambda r: r["out"])
            for r in rng.sample(lean, min(k, len(lean))):
                key = r["out"].split(metrics["root"].rstrip("/") + "/", 1)[-1]
                m = (metrics["cells"].get(key) or {}).get("accuracy")
                same = "equal" if m is not None and abs(m - r["lean_acc"]) < 5e-7 else "DIFFERENT"
                out.append(f"  {t} {r['out']}: pred_lean {r['lean_acc']:.6f} read-out {m} {same}")
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["summarize"]:
        raw = json.loads(pathlib.Path(sys.argv[2]).read_text())
        met = json.loads(pathlib.Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
        print(summarize(raw, met))
    else:
        json.dump([cell_facts(c) for c in EXPECTED], sys.stdout)

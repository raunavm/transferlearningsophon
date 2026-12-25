#!/usr/bin/env python3
"""CPU jobs of the large pair samples (large_pair_scores.py, large_pair_rejection.py) for networks that finish after
22 Dec 2026: the self-supervised runs and the third runs of two flavor-boundary groupings. The specs are those that ran
on 22 Dec (job-large-pairs-{added,rej2}-raunav.yaml) with other networks; nothing that exists on /data is replaced.

    python3 scripts/build_large_pairs_jobs.py --tag TAG {ssl-smoke | ssl | ssl-rej | flavor3 | flavor3-ft | flavor3-rej}

  ssl-smoke  one self-supervised run, frozen and fine-tuned, 500 jets a side, into large_pairs_smoke_ssl: does its check pass, memory, speed
  ssl        its six networks (the tag needs SSL_ROW_RATE); ssl-rej -> rejection_ssl.json (with the
             label sets, which it needs alone) and jets_ssl.json beside it
  flavor3    mtx-flavf1r-s3 and mtx-flavf1-s3 on frozen features; flavor3-ft the three third runs fine-tuned;
             flavor3-rej -> rejection_flavor3.json (three runs a grouping in every readout) and curves_flavor3/
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ssl_guards  # noqa: E402

RAN = OUT_DIR = ROOT / "experiments/EVAL/k8s/v2"
D = "/data/results/eval/large_pairs"
SCORES = "python3 experiments/EVAL/large_pair_scores.py --out {} --group {} --shard ${{JOB_COMPLETION_INDEX}} {}"
REJ = f"python3 experiments/EVAL/large_pair_rejection.py --scores {D}"
MODES = {     # networks scored (0: a rejection job), its commands, what the spec's comment says
    "ssl-smoke": (1, [SCORES.format(D + "_smoke_ssl", "ssl", 3) + " --limit 500"], "the first self-supervised run, frozen and fine-tuned, 500 jets a side"),
    "ssl": (6, [SCORES.format(D, "ssl", 6)], "the self-supervised runs, frozen and fine-tuned"),
    "flavor3": (2, [SCORES.format(D, "flavor3", 2)], "the third runs of two flavor-boundary groupings"),
    "flavor3-ft": (3, [SCORES.format(D, "flavor3-ft", 3)], "the third runs of the flavor-boundary groupings, fine-tuned"),
    "ssl-rej": (0, [f"{REJ} --ssl --out {D}/rejection_ssl.json",
                    f"python3 experiments/EVAL/large_pair_jets.py --scores {D} --out {D}/jets_ssl.json"], "the self-supervised runs beside the label sets"),
    "flavor3-rej": (0, [f"{REJ} --more --flavor-runs 3 --flavor-ft-runs 3 --out {D}/rejection_flavor3.json",
                        f"python3 experiments/EVAL/large_pair_curves.py --scores {D} --out {D}/curves_flavor3"],
                    "three runs of every flavor-boundary grouping"),
}


def spec(mode: str, tag: str) -> str:
    n, commands, what = MODES[mode]
    base = "added" if n else "rej2"
    text = (RAN / f"job-large-pairs-{base}-raunav.yaml").read_text()
    out, done = [], False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("# "):
            ln = f"  # Large pair samples, {what} (scripts/build_large_pairs_jobs.py). CPU, nothing trained."
        elif s.startswith("wait_for"):
            continue
        elif s.startswith("python3 experiments/EVAL/"):
            if done:
                continue
            ln, done = "\n".join(ln[:len(ln) - len(ln.lstrip())] + c for c in commands), True
        out.append(ln)
    text = "\n".join(out) + "\n"
    for old, new in ((f"large-pairs-{base}-raunav", f"large-pairs-{mode}-raunav"), ("--branch large-pairs.6", f"--branch {tag}"),
                     ("completions: 16", f"completions: {n}"), ("parallelism: 16", f"parallelism: {n}")):
        if text.count(old) != (0 if not n and "16" in old else 1):
            raise SystemExit(f"FATAL: job-large-pairs-{base}-raunav.yaml is not the spec this builder knows ({old})")
        text = text.replace(old, new)
    # the guards look for a run's name, which these commands do not hold
    ssl_guards.check(tag, text + ("\n" + ssl_guards.RUNS[0] if mode.startswith("ssl") else ""))
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("mode", choices=sorted(MODES))
    a = ap.parse_args(argv)
    f = OUT_DIR / f"job-large-pairs-{a.mode}-raunav.yaml"
    text = spec(a.mode, a.tag)
    f.write_text(text)
    print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

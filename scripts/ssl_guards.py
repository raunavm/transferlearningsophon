"""The commit a job of the self-supervised runs clones must hold every check of their evaluation. The builders call
check(tag, spec text): it stops when the text names one of the runs and the tag lacks a check."""
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = tuple(ln.strip().removeprefix("mtx-") for ln in (ROOT / "configs/arms/v2_ssl_runs.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#"))
GUARDS = {      # path: what its copy at the tag must contain
    "experiments/EVAL/extract_v2.py": ("holds an initial trunk, not a trained epoch", "the run never trained them"),
    "experiments/EVAL/pooled_probe.py": ('"checkpoint_sha256"', '"--check-labels"', '"accuracy_stored"'),
    "experiments/EVAL/pooled_jc1.py": ('"--labels-of"', '"checkpoint_sha256": ck.pop()'),
    "experiments/EVAL/attentive_probe.py": ('"--check-labels"', '"test_accuracy_stored"'),
    "experiments/XBS/fit_xbx.py": ("the splits come from {len(ck)} checkpoints",),
    "experiments/FT/smoke_checks.py": ("fresh-check: {network} freezes",),
    "scripts/build_ft_budget_jobs.py": ("weaver raised the rate of ${NMULT} parameters",),
    "tests/test_ssl_guards.py": ("def test_the_probe_trains_on_each_jets_own_inputs_and_label",),
}


def missing(tag: str) -> list:
    """What the tag lacks, as 'path: text'."""
    show = lambda p: subprocess.run(["git", "show", f"{tag}:{p}"], cwd=ROOT, capture_output=True, text=True).stdout      # noqa: E731
    return [f"{p}: {t}" for p, texts in GUARDS.items() for body in (show(p),) for t in texts if t not in body]


def check(tag: str, text: str) -> None:
    """Nothing for a spec that names no self-supervised run. The small rehearsal (TLS_SSL_REHEARSAL) replaces the tag by
    its pushed commit afterwards and checks that one itself."""
    if not any(r in text for r in RUNS) or os.environ.get("TLS_SSL_REHEARSAL"):
        return
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"FATAL: {tag} is not a tag here: a job of the self-supervised runs is written for an existing tag")
    if gone := missing(tag):
        raise SystemExit(f"FATAL: tag {tag} lacks checks of the self-supervised evaluation:\n  " + "\n  ".join(gone))

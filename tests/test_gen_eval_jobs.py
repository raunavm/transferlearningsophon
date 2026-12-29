"""Evaluation jobs of the runs with generator matching (scripts/build_gen_eval_jobs.py) and the scripts they call with
the new names."""
import difflib
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("scripts", "tests", "experiments/EVAL", "experiments/XBS")]
import build_gen_eval_jobs as G  # noqa: E402

TAG = "mtx-gx.1"
ALL = {(r, a): G.specs(r, TAG, a) for r in G.RUNS for a in (False, True)} | {("all", False): G.everything(TAG)}
ROWS = [(run, a100, *row) for (run, a100), rows in ALL.items() for row in rows]
NAMES = [f"{r}{'-a100' if a else ''}-{n}" for r, a, n, *_ in ROWS]


def script(text: str) -> str:
    c = yaml.safe_load(text)["spec"]["template"]["spec"]["containers"][0]
    return c["args"][0]


def changed(old: str, new: str) -> tuple:
    d = [ln for ln in difflib.ndiff(script(old).splitlines(), script(new).splitlines()) if ln[:2] in ("- ", "+ ")]
    return [ln[2:].strip() for ln in d if ln[0] == "-"], [ln[2:].strip() for ln in d if ln[0] == "+"]


@pytest.mark.parametrize("run,a100,name,needs,what,text", ROWS, ids=NAMES)
def test_a_spec_is_well_formed(run, a100, name, needs, what, text):
    y = yaml.safe_load(text)
    s, pod = y["spec"], y["spec"]["template"]["spec"]
    assert y["metadata"]["name"] == name and "raunav" in name and len(name) < 63 and y["metadata"]["namespace"] == "cms-ml"
    r = subprocess.run(["bash", "-n"], input=script(text), text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    retries = {s[k] for k in ("backoffLimit", "backoffLimitPerIndex") if k in s}
    assert retries == ({0} if name.startswith("ft-") else {1})
    assert s.get("completions", 1) == 1 and s.get("parallelism", 1) == 1
    assert len(re.findall(rf"\b{re.escape(TAG)}\b", text)) == 1 and not re.search(r"\bmtx-(s\d|xbx\.)", text)
    assert "@sha256:" in pod["containers"][0]["image"]
    assert not re.search(r"-l[et] (?!90\b)\d+ \]", "\n".join(ln for ln in script(text).splitlines() if "df --output=pcent" in ln or "/data at" in ln))
    if name.startswith(("jc2bal", "refit5", "readout", "ft-", "xbx-")):
        assert re.search(r"-le 90 \]", text)
    assert "ConfigMap" not in text and "secret" not in text.lower()
    terms = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    for t in terms:
        out = [e["values"] for e in t["matchExpressions"] if e["key"] == "kubernetes.io/hostname" and e["operator"] == "NotIn"]
        assert len(out) == 1 and set(G.BAD_NODES) <= set(out[0])
    gpu = {k: v for k, v in pod["containers"][0]["resources"]["requests"].items() if k.startswith("nvidia")}
    assert gpu == ({"nvidia.com/a100": "1"} if a100 and name.startswith("ft-") else {"nvidia.com/gpu": "1"} if "(GPU" in what else {})
    # nothing of the label-only or flavor runs, except where the pattern reads the shared test labels
    left = text.replace("/data/results/eval/v2_linprobe_bal/mtx-l188-s1/jc2bal/test/best70/label188.npy", "")
    assert not re.search(r"flavf|\bmtx-l188-s|\bmtx-r16q1-s|\bl188-s\d|\br16q1-s\d", left)


@pytest.mark.parametrize("run", G.RUNS)
def test_the_queue_waits_only_for_its_own_jobs(run):
    rows = ALL[run, False]
    names = [r[0] for r in rows]
    assert len(set(names)) == len(names) == 23
    for i, (name, needs, _, _) in enumerate(rows):
        assert set(filter(None, needs.split(","))) <= set(names[:i]), name      # listed before, so no circle
    lines = [ln.split("|") for ln in G.queue(rows, run, TAG).splitlines()]
    assert all(len(ln) == 4 and ln[3].strip().endswith(f"/job-{ln[0].strip()}.yaml") for ln in lines)
    assert [r[0] for r in rows if not r[1]] == [f"gen-export-{run}-raunav"]
    # the classification branch has frozen readouts only
    assert not [n for n in names if n.startswith("ft-") and "gcls" in n] and not [n for n in names if "large-pairs-ft" in n and "gcls" in n]
    only = [r[0] for r in G.specs(run, TAG, branches=("gcont",))]
    assert not [n for n in only if "gcls" in n] and "gcls" not in G.specs(run, TAG, branches=("gcont",))[-1][3]


def test_no_two_specs_write_the_same_folder():
    cells = [c for (r, a), rows in ALL.items() if not a for *_, t in rows for c in re.findall(r"CELL=(\S+?);;", t)]
    assert len(cells) == len(set(cells)) == 12 and all("gcont-s" in c for c in cells)
    outs = [o for (r, a), rows in ALL.items() if not a for *_, t in rows for o in re.findall(r"rejection\S*\.json", t)]
    assert len(outs) == len(set(outs)) == 7 and all("rejection_gen" in o for o in outs)
    bench = {o for (r, _), rows in ALL.items() for n, *_, t in rows if "bench" in n for o in re.findall(r"ROOT_OUT=(/\S+)", t)}
    assert bench == {"/data/results/ft_v2/best70_gen"}
    assert "curves_gen" in ALL["all", False][0][3] and "curves_flavor3" not in ALL["all", False][0][3]


@pytest.mark.parametrize("run", ["l188gen-s1", "r16q1gen-s3"])
def test_the_commands_are_the_patterns(run):
    """What differs from the spec that ran: the tag, the cell's line and the lines named here."""
    kind, seed = run.split("gen-s")
    k, m = G.CLASSES[kind], f"{kind}gcont-s{seed}"
    t = {n: x for n, _, _, x in ALL[run, False]}
    old = {key: (ROOT / p).read_text() for key, p in G.PATTERNS.items()}
    clone = re.compile(r"^(clone \(\)|for T in 1 2 3 4 5; do git clone)")

    def same(key, name, old_run, more=()):
        a, b = changed(old[key], t[f"{name}-raunav"])
        a, b = ([ln for ln in s if not clone.search(ln)] for s in (a, b))
        a = [ln.replace(f"mtx-{old_run}", f"mtx-{m}").replace(old_run, m) for ln in a]
        for x, y in more:
            a = [ln.replace(x, y) for ln in a]
        assert a == b, name

    same("x", f"jc2bal-x-{m}", G.OLD, [("K=17;", f"K={k};"), ("-le 85 ]", "-le 90 ]")])
    same("attn", f"jc2bal-attn-{m}", G.OLD, [("K=17;", f"K={k};")])
    same("linear", f"refit5-fit-{m}", G.OLD)
    same("pairs", f"readout-pairs188-{m}", G.OLD)
    same("large", f"large-pairs-{m}", "none", [("--group flavor3", f"--group {m}"), ("INDEX} 2", "INDEX} 1")])
    same("large", f"large-pairs-ft-{m}", "none", [("--group flavor3", f"--group {m}-ft"), ("INDEX} 2", "INDEX} 1")])
    for key, was, name in (("jc2b", "flavf0-s3", f"ft-budget-jc2b-1e6-{m}"), ("jc1", "l188-s1", f"ft-budget-jc1-1e6-{m}")):
        a, b = changed(old[key], t[f"{name}-raunav"])
        assert len(a) == 3 and b == [a[0].replace(was, m)] and "LR=1e-4; MULT=50.0; EP=160;" in b[0] and "N=1000000;" in b[0]
    for d, full in (("top", "1200000"), ("qg", "1600000")):
        a, b = changed(old[d], t[f"ft-v2-bench-best70gen-{m}-{d}-raunav"])
        assert len(a) == len(b) == 7
        want = [ln.replace(f"best70-l188-s1-{d}", f"best70gen-{m}-{d}").replace("mtx-l188-s1", f"mtx-{m}").replace("l188-s1", m)
                .replace("pyarrow ||", "pyarrow==25.0.1 ||").replace("1000 10000 100000 ", "").replace("-lt 85 ]", "-le 90 ]") for ln in a]
        want = [f"{ln}_gen" if ln == "ROOT_OUT=/data/results/ft_v2/best70" else ln.replace(':188:1"', f':{k}:1"') for ln in want]
        assert want == b
    # the resonance jobs: the builder's own for the label-only model, but for the mean token
    row = next(r for r in G.E.models() if r[0] == f"mtx-{kind}-s1")
    for what, theirs in (("x", G.E.finish("x", G.E.x_spec(row, TAG))), ("fit", G.E.finish("fit", G.E.fit_spec(row, TAG)))):
        a = script(theirs).replace(f"mtx-{kind}-s1", f"mtx-{m}").replace(f"{kind}-s1", m)
        b = script(t[f"xbx-ext-{what}-{m}-raunav"])
        if what == "x":
            assert a.count(" --pooled") == 0 and b.count("--no-pooled") == 1
            assert a.replace(f"[ -f {G.E.OLD_EX}/mtx-{m}/qcd/eval/best70/pooled.npy ] && ", "") == b.replace(" --no-pooled", "")
        else:
            keep, skip = [], 0
            for ln in a.splitlines():
                skip = 2 if "/fits/pooled/" in ln else skip
                keep += [] if skip else [ln]
                skip = max(0, skip - 1)
            assert "\n".join(keep).strip() == b.strip()


def test_a_pattern_that_changed_is_refused():
    with pytest.raises(SystemExit, match="not the spec this builder knows"):
        G.replaced("a b b", ("b", "c", 1))


def test_the_large_samples_know_the_new_runs():
    import large_pair_scores as S
    names = [f"{a}{b}-s{k}" for a in ("l188", "r16q1") for b in G.BRANCHES for k in (1, 2, 3)]
    assert all(S.GROUPS[n] == [("frozen", f"mtx-{n}")] for n in names)
    assert {n for n in S.GROUPS if n.endswith("-ft") and "g" in n and "flavor" not in n} == {f"{n}-ft" for n in names if "gcont" in n}
    for r in G.RUNS:
        used = {g for *_, t in ALL[r, False] for g in re.findall(r"--group (\S+)", t)}
        assert len(used) == 3 and used <= set(S.GROUPS)
        cell = next(re.search(r"CELL=(\S+?);;", t)[1] for n, *_, t in ALL[r, False] if n.startswith("ft-budget-jc2b"))
        assert str(S.cell_dir(f"mtx-{r.replace('gen-', 'gcont-')}")) == cell
    assert len(S.GROUPS["flavor3"]) == 2 and len(S.GROUPS["flavor3-ft"]) == 3


@pytest.mark.parametrize("runs", [("l188gcont-s1", "l188gcls-s1"), tuple(f"{a}gcont-s{k}" for a in ("l188", "r16q1") for k in (1, 2, 3))])
def test_the_rejection_takes_them_beside_the_label_sets(tmp_path, monkeypatch, runs):
    import test_large_pair_rejection as T
    R = T.R
    monkeypatch.setattr(R, "REPS", 5)
    T.write(tmp_path)
    args = ["--scores", str(tmp_path), "--pair", "bb_vs_cc"]
    assert R.main([*args, "--out", str(tmp_path / "before.json")]) == 0
    sets = {}
    for r in runs:
        sets.setdefault(r.rsplit("-s", 1)[0], []).append(f"mtx-{r}")
    T.write_more(tmp_path, sets, sep=2.5)
    assert R.main([*args, "--gen", *runs, "--out", str(tmp_path / "o.json")]) == 0
    before, d = (json.loads((tmp_path / f).read_text())["bb_vs_cc"] for f in ("before.json", "o.json"))
    for readout, effs in before.items():
        for e, x in effs.items():
            assert all(d[readout][e]["sets"][s] == v for s, v in x["sets"].items())          # the others are unchanged
            assert all(d[readout][e]["ratios"][s] == v for s, v in x["ratios"].items())
    x = d["attentive"]["0.9"]
    assert "l188gcont/188" in x["ratios"] and x["sets"]["l188gcont"]["runs"] == len(sets["l188gcont"])
    if len(runs) == 2:
        assert np.isnan(x["sets"]["l188gcont"]["sd"]) and "l188gcls" in x["sets"] and "l188gcls" not in d["fine-tuned"]["0.9"]["sets"]
    else:
        assert x["sets"]["l188gcont"]["sd"] > 0 and {"188/r16q1gcont", "r16q1gcont/17", "l188gcont/r16q1gcont"} <= set(x["ratios"])


def test_a_matching_branch_has_no_zero_shot_result(tmp_path, monkeypatch):
    """Its class outputs are the same for every jet: no efficiency may be formed from them; the head still trains."""
    import test_xbx_fit as T
    monkeypatch.setattr(T.F.X, "HEAD_SAMPLES", 102_400)
    for arm, k in (("L188", 188), ("R16_Q1", 17)):
        (tmp_path / arm).mkdir()
        md = T._model(tmp_path / arm, arm=arm)
        for f in md.rglob("head_scores.npz"):
            z = dict(np.load(f))
            n = z["rows"].size
            np.savez_compressed(f, rows=z["rows"], **{c: np.full(n, -np.log(k), np.float32) for c in z if c != "rows"})
        r = T.F.fit_signal(md, "xbb_jc2", "best70", T.W, (1,))
        assert r["zero_shot_xbb"] is None and r["zero_shot_xbq"] is None and "group_node_xbb" not in r
        assert "same for every jet" in r["zero_shot_xbb_reason"] and "same for every jet" in r["zero_shot_xbq_reason"]
        assert r["linear"]["auc"] > 0.9 and r["head"][0]["auc"] > 0.75


def test_the_export_gives_what_the_jobs_read():
    text = (ROOT / "experiments/MTX/export_branch.py").read_text()
    assert all(f'"{b}"' in text for b in G.BRANCHES)
    t = {n: x for n, _, _, x in ALL["l188gen-s1", False]}
    assert "export_branch.py /data/results/mtx_v2/mtx-l188gen-s1\n" in t["gen-export-l188gen-s1-raunav"]


def test_a_tag_without_the_code_is_refused():
    with pytest.raises(SystemExit, match="no tag"):
        G.main(["--tag", "mtx-does-not-exist", "--run", "l188gen-s1"])

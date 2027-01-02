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
    if name.startswith(("jc2bal", "refit5", "readout", "ft-", "xbx-", "mass-", "meantoken-")):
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
    left = left.replace('case " l162-s1b r16q1-s2 " in', "")      # an old list of the pattern: both its answers are empty
    left = left.replace("--labels-of mtx-l188-s1", "")             # the JetClass test labels, equal for every model
    assert not re.search(r"flavf|mpmcfm|\binit-s|\bmtx-l188-s|\bmtx-r16q1-s|\bl188-s\d|\br16q1-s\d", left)


@pytest.mark.parametrize("run", G.RUNS)
def test_the_queue_waits_only_for_its_own_jobs(run):
    rows = ALL[run, False]
    names = [r[0] for r in rows]
    assert len(set(names)) == len(names) == 31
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

    def same(key, name, old_run, more=(), added=()):
        a, b = changed(old[key], t[f"{name}-raunav"])
        a, b = ([ln for ln in s if not clone.search(ln)] for s in (a, b))
        a = [ln.replace(f"mtx-{old_run}", f"mtx-{m}").replace(old_run, m) for ln in a]
        for x, y in more:
            a = [ln.replace(x, y) for ln in a]
        assert set(added) <= set(b) and a == [ln for ln in b if ln not in added], name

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
        assert a == b and "--no-pooled" not in b                            # the mean particle token is kept and fitted
        other = script(t[f"xbx-ext-{what}-{m.replace('gcont', 'gcls')}-raunav"])      # not for the classification branch: the same token
        assert ("--no-pooled" in other) if what == "x" else ("/fits/pooled/" in b and "/fits/pooled/" not in other)
    # the mean particle token, as the self-supervised runs' and the random weights'
    same("mean_x", f"jc2bal-pooled-x-{m}", G.SSL, [("K=0;", f"K={k};")])
    same("mean_fit", f"jc2bal-pooled-fit-{m}", G.SSL, added=[ln.strip() for ln in G.STORAGE.splitlines()])
    same("jc1_x", f"meantoken-x-{m}", G.SSL, [("K=0;", f"K={k};"), ("ARM=L188;", f"ARM={G.ARM[kind]};")])
    same("pairs_ft", f"pairs188-ft-{m}", "none", [("mtx-flavf0-s3 mtx-flavf1r-s3 mtx-flavf1-s3", f"mtx-{m}")])
    same("mass", f"mass-meantoken-{m}", "none", [("init-s1 init-s2 init-s3", f"mtx-{m}"), ("/init_bn;", "/best70;"), ("DONE_init", f"DONE_{m}")])
    a, b = changed(old["jc1_fit"], t[f"meantoken-fit-{m}-raunav"])
    fit = next(ln for ln in script(old["jc1_fit"]).splitlines() if "pooled_jc1.py" in ln)
    more = [ln for ln in b if "--token class" in ln]
    assert len(more) == 1 and more[0] == fit.replace("${CHECK}", "${CHECK} --token class").replace("/fits_jc1", "/fits_jc1_class")
    assert [ln for ln in b if not clone.search(ln) and ln not in more] == [ln.replace(f"mtx-{G.SSL}", f"mtx-{m}") for ln in a if not clone.search(ln)]
    b = [ln for ln in changed(old["mlp"], t[f"refit5-mlp-{m}-raunav"])[1] if not clone.search(ln)]
    assert b == [f'0) MODEL=mtx-{m}; CKPTS="best70"; DS=jc2bal; NEED=/data/results/eval/v2_linprobe_bal/mtx-{m}/DONE;;']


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


def test_every_readout_the_paper_waits_for_has_a_job():
    """gen_third.py of the paper: each place on /data that its files are pulled from is written by a job of every run."""
    for run in G.RUNS:
        m = run.replace("gen-", "gcont-")
        text = "\n".join(t for *_, t in G.specs(run, TAG, branches=("gcont",)))
        for needed in ("/v2_attn", "/v2_linprobe_bal/fits_v5 ", "/v2_linprobe_bal/fits_v5_mlp", "/v2_pooled_bal/fits ", "/v2_meantoken/fits_jc1 ",
                       "/v2_meantoken/fits_jc1_class ", "/atlas_res_meantoken", "/fits/pooled/xbb", "/fits/pooled/xbs", "/fits/class/xbb", "/fits/class/xbs",
                       f"/bb_angle/pooled/mtx-{m}.json", f"/bb_angle/class/mtx-{m}.json", "/pairs188_ft_rwc", f"gen_metrics_{m}.json", "rejection_gen_"):
            assert needed in text, needed
    assert "gen_metrics.json" in dict((n, t) for n, _, _, t in G.everything(TAG))["gen-readout-all-raunav"]
    assert [n for n, *_ in G.everything(TAG, branches=("gcls",))] == ["large-pairs-rej-gen-raunav"]


def test_the_accuracies_are_read_from_the_cells_the_jobs_write():
    sys.path.insert(0, str(ROOT / "experiments/FT"))
    import budget_metrics as BM
    for run in G.RUNS:
        m = run.replace("gen-", "gcont-")
        keys = BM.gen_keys(pathlib.Path(G.FT_ROOT), [m])
        text = {n: t for n, *_, t in G.specs(run, TAG, branches=("gcont",))}
        for leg, task in (("leg_jc2b", "jc2b"), ("leg2", "jc1")):
            cell = re.search(r"CELL=(\S+?);;", text[f"ft-budget-{task}-1e6-{m}-raunav"])[1]
            assert str(keys[f"{leg}/{m}/N1000000/s1"]) == cell
        assert str(keys[f"leg_top/{m}/N1200000/s1"]) == f"{G.BENCH_ROOT}/leg_top/{m}/N1200000/s1"
        assert str(keys[f"leg_qg/{m}/N1600000/s1"]) == f"{G.BENCH_ROOT}/leg_qg/{m}/N1600000/s1" and len(keys) == 4
    with pytest.raises(SystemExit):
        BM.main(["--root", "/x", "--out", "/y", "--expect-ssl", "--expect-gen", "l188gcont-s1"])


def test_the_fine_tuned_pairs_know_the_new_runs():
    text = (ROOT / "experiments/FT/roc_points.py").read_text()
    assert 'GEN_CELL = re.compile(r"mtx-(l188|r16q1)gcont-s\\d"), "/data/results/ft_v2/fixed_rate/leg_jc2b/{}/N1000000/s1"' in text.replace("GEN_RUN, ", "")
    import large_pair_scores as S
    assert str(S.cell_dir("mtx-l188gcont-s2")) == "/data/results/ft_v2/fixed_rate/leg_jc2b/l188gcont-s2/N1000000/s1"


@pytest.mark.parametrize("token", ["pooled", "class"])
def test_the_jetclass_probe_reads_the_token_it_is_given(tmp_path, monkeypatch, token):
    import pooled_jc1 as P
    seen = {}

    class Saver:
        out = None

    class LP:
        load_split = staticmethod(lambda d: (np.zeros((4, 128), np.float32), np.arange(4), {}))
        saver = staticmethod(lambda *a: Saver())

    class PB:
        lp = LP
        set_grid = lp_eval_arm = staticmethod(lambda *a: None)
        grid_record = staticmethod(lambda g: {"grid": g})

        @staticmethod
        def old_cells(model, ckpt, arm, save, which, root):
            seen["x"] = PB.lp.load_split(root / model / "jc1" / "test" / ckpt)[0]
            return {"jc1": {"1000000": {"accuracy": 0.5}}}
    monkeypatch.setattr(P, "_load", lambda *a: PB)
    for model in ("m", "ref"):
        for s in ("train_N1000000", "val", "test"):
            d = tmp_path / model / "jc1" / s / "best70"
            d.mkdir(parents=True)
            np.save(d / "pooled.npy", np.ones((4, 128), np.float16))
            np.save(d / "label188.npy", np.arange(4))
            (d / "manifest.json").write_text(json.dumps({"checkpoint_sha256": "a"}))
    a = ["--model", "m", "--root", str(tmp_path), "--class-root", str(tmp_path), "--no-class-check", "--labels-of", "ref", "--token", token]
    assert P.main([*a, "--out", str(tmp_path / "o"), "--probs-out", str(tmp_path / "p")]) == 0
    assert (seen["x"] == (1 if token == "pooled" else 0)).all()
    assert json.loads((tmp_path / "o/m.json").read_text())["readout"].startswith("pooled" if token == "pooled" else "class token")

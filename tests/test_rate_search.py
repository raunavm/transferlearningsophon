"""The fine-tuning rate search (PI 2026-11-21): one source of each row's rate (build_ft_budget_jobs.FIXED_ROW_RATE and
FIXED_ROW_RATE_SCRATCH) for the builder, the read-out and Table A15; the one divergence rule; the 1e-5 floor; every
cell on its size's schedule."""
import importlib.util
import json
import pathlib
import re
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
RS = _load("rate_search", "experiments/FT/rate_search.py")
ES = _load("early_stop", "experiments/FT/early_stop.py")
SPECS = ROOT / "experiments/FT/k8s/budget"


def _row(c):
    return ("top" if c["task"] == "topkin" else c["task"], c["n"], "pre" if c["init"] else "scratch")


def test_every_row_the_paper_reads_has_one_rate_its_recorded_one():
    rows = {}
    for c in B.paper_fixed_cells():
        rows.setdefault(_row(c), set()).add(c["lr"])
    for (task, n, kind), rates in rows.items():
        want = B.row_rate(task, n, kind) or B.original_rate(task, kind)
        assert rates == {want}, f"{task} {n} {kind}: reads {sorted(rates)}, the recorded rate is {want}"


def test_a_row_at_a_new_rate_is_read_whole_from_the_rerun_tree():
    for c in B.paper_fixed_cells():
        task, n, kind = _row(c)
        moved = c["lr"] != B.original_rate(task, kind)
        # FT-10 (PI 2026-11-21): a row whose chosen rate diverged in its rerun is read from FIXED_RATE2_ROOT (2026-11-23)
        rerun = B.FIXED_RATE2_ROOT if (task, n, kind) in B.FIXED_RERUN_DIVERGED else B.FIXED_RATE_ROOT
        assert c["out"].startswith((rerun if moved else B.FIXED_ROOT) + "/"), c["out"]


def test_every_recorded_rate_is_a_searched_rate_of_its_row():
    plan = B.fixed_search_plan()
    for kind, table in (("pre", B.FIXED_ROW_RATE), ("scratch", B.FIXED_ROW_RATE_SCRATCH)):
        for (task, n), lr in table.items():
            assert lr in plan[(task, n, kind)], f"{task} {n} {kind}: {lr} was never tried"


def _spec_cells(name):
    text = (SPECS / name).read_text()
    return {int(i): cell for i, cell in re.findall(r"^\s*(\d+)\) TASK=.*?CELL=([^;]+);;", text, re.M)}


def test_the_rerun_job_indices_keep_the_launched_order():
    cells = [c["out"] for c in B.fixed_rate_cells()]
    assert _spec_cells("job-ft-budget-fixed-rate-raunav.yaml") == dict(enumerate(cells[:16]))
    launched = _spec_cells("job-ft-budget-fixed-rate-qg1e3-raunav.yaml")
    assert launched == {i: cells[16 + i] for i in range(len(launched))}
    # every part launched since (--indices --part): a contiguous run of the rerun's cells in their order, and the parts
    # together never run a cell twice
    # a job deleted before it ran (its last RUNS.csv row "deleted", e.g. top1e3 when it was split into parts A and B,
    # PI 2026-11-22) runs no cell; its spec stays on disk as the record
    import csv
    last = {}
    for r in csv.reader((ROOT / "experiments/RUNS.csv").open()):
        if len(r) > 2:
            last[r[0]] = r[2]
    # a cell whose index failed in its first job before a later job reran it (the two never held it at once, CL-14):
    # top1e3b index 11, the kinematic network built as top, failed 4 of 4 attempts by 14:33 on 2026-11-23 and was rerun
    # in top1e3kin from 14:35 (RUNS.csv rows of that time)
    rerun_elsewhere = {("job-ft-budget-fixed-rate-top1e3b-raunav.yaml", 11)}
    seen = []
    for f in sorted(SPECS.glob("job-ft-budget-fixed-rate-*-raunav.yaml")):
        if f.name == "job-ft-budget-fixed-rate-qg1e3-raunav.yaml":
            continue
        if last.get(f.name.removeprefix("job-").removesuffix(".yaml")) == "deleted":
            continue
        part = [c for _, c in sorted(_spec_cells(f.name).items())]
        k = cells.index(part[0])
        assert part == cells[k:k + len(part)], f.name
        seen += [c for i, c in sorted(_spec_cells(f.name).items()) if (f.name, i) not in rerun_elsewhere]
    assert len(seen) == len(set(seen))


def test_the_plan_averages_both_pretrained_networks_and_one_from_scratch_run_at_every_rate():
    for (task, n, kind), rates in B.fixed_search_plan().items():
        for lr, dirs in rates.items():
            assert len(dirs) == len(B.FIXED_SEARCH_INITS[kind]), (task, n, kind, lr, dirs)
            assert float(lr) >= float(B.FIXED_SEARCH_FLOOR), (task, n, kind, lr)


def test_no_superseded_cell_is_read():
    """The old 1e4 neighbours (20,000 steps checked every 50) and the 40,000-step top 1e3 smoke cells."""
    dirs = [d for rates in B.fixed_search_plan().values() for ds in rates.values() for d in ds]
    old_1e4 = [d for d in dirs if d.startswith(B.FIXED_SWEEP_ROOT + "/") and "/N10000/" in d
               and ("/leg_top/" in d or "/leg_qg/" in d)]
    smoke = [d for d in dirs if d in {c["out"] for c in B.fixed_smoke_1e3_cells()}]
    assert not old_1e4 and not smoke, old_1e4 + smoke


def test_every_search_cell_follows_its_sizes_schedule():
    cells = (B.fixed_sweep_rows_cells() + B.fixed_sweep_jc2b_cells() + B.fixed_sweep_all_cells()
             + B.fixed_sweep_edge_cells() + B.fixed_sweep_edge2_cells() + B.fixed_sweep_edge3_cells()
             + B.fixed_sweep_edge4_cells() + B.fixed_sweep_edge5_cells() + B.fixed_sweep_edge6_cells()
             + B.fixed_sweep_edge7_cells() + B.fixed_sweep_edge8_cells() + B.fixed_sweep_edge9_cells() + B.fixed_sweep_edge10_cells() + B.fixed_sweep_edge11_cells()
             + B.fixed_sweep_edge12_cells() + B.fixed_sweep_edge13_cells() + B.fixed_sweep_edge14_cells() + B.fixed_sweep_edge15_cells() + B.fixed_sweep_edge16_cells() + B.fixed_sweep_edge17_cells() + B.fixed_sweep_edge18_cells() + B.fixed_sweep_edge19_cells() + B.fixed_sweep_edge20_cells()
             + B.fixed_sweep_1e4_cells()
             + B.fixed_rate_cells())
    for c in cells:
        assert c["spe"] == B.FIXED_CHECK[c["n"]] * B.BATCH and c["epochs"] * B.FIXED_CHECK[c["n"]] == B.FIXED_STEPS[c["n"]], c


# ---------------------------------------------------------------- the rules, on a small made-up search
def _fake(plan, recorded=None, paper=()):
    return types.SimpleNamespace(
        fixed_search_plan=lambda: plan, paper_fixed_cells=lambda: list(paper),
        row_rate=lambda t, n, k: (recorded or {}).get((t, n, k)), original_rate=lambda t, k: "1e-2",
        FIXED_CHECK={1_000: 50}, FIXED_STEPS={1_000: 20_000}, FIXED_SEARCH_FLOOR="1e-5")


def _cell(lr, best=None, done=True, nonfinite=None, check=50, diverged_record=None, partial_nonfinite=False):
    m = {"lr": lr, "steps_per_epoch": str(check), "max_epochs": str(20_000 // check)}
    attempts = [{"dir": "x", "manifest": m, "first_nonfinite_check": nonfinite, "best_metric": best}]
    if partial_nonfinite:
        attempts.insert(0, {"dir": "x.partial.1", "manifest": m, "first_nonfinite_check": 7, "best_metric": 0.99})
    return {"done": done, "superseded": False, "diverged_record": diverged_record, "attempts": attempts}


def _plan(rates):
    return {("top", 1_000, "scratch"): {lr: [f"{RS.FT_ROOT}s/{lr}"] for lr in rates}}


def _scan(cells):
    return {"cells": {f"s/{lr}": c for lr, c in cells.items()}}


def test_an_exact_tie_keeps_the_rate_the_row_was_first_run_at_and_a_near_tie_does_not():
    """PI 2026-11-22: rates compared at full precision; exactly equal at the top, the original rate (here 1e-2) is kept,
    with no rerun, and the row says so (the methods needs a clause); 5 jets apart is no tie."""
    rates = ("3e-3", "1e-2", "3e-2")
    tie = _scan({"3e-3": _cell("3e-3", 0.9174178685897436), "1e-2": _cell("1e-2", 0.9174178685897436),
                 "3e-2": _cell("3e-2", 0.90)})
    row = RS.evaluate(tie, _fake(_plan(rates), {("top", 1_000, "scratch"): "1e-2"}))[0]
    assert row["best"] == "1e-2" and row["status"] == "settled" and row["tied"] == ["3e-3", "1e-2"]
    assert any("exact tie" in i and "methods needs a clause" in i for i in row["issues"]), row["issues"]
    near = _scan({"3e-3": _cell("3e-3", 0.9174429086538461), "1e-2": _cell("1e-2", 0.9174178685897436),
                  "3e-2": _cell("3e-2", 0.90)})
    row = RS.evaluate(near, _fake(_plan(rates)))[0]
    assert row["best"] == "3e-3" and row["status"] == "edge: lowest rate" and row["tied"] == ["3e-3"]


def test_a_divergence_in_any_attempt_scores_below_every_rate_that_trained():
    rates = ("1e-3", "3e-3", "1e-2")
    scan = _scan({"1e-3": _cell("1e-3", 0.80), "3e-3": _cell("3e-3", 0.85),
                  "1e-2": _cell("1e-2", 0.80, partial_nonfinite=True)})    # retried to DONE: still a divergence
    row = RS.evaluate(scan, _fake(_plan(rates), {("top", 1_000, "scratch"): "3e-3"}))[0]
    assert row["values"]["1e-2"] == RS.DIVERGED and row["best"] == "3e-3" and row["status"] == "settled"
    assert not row["issues"]


def test_a_best_check_before_the_blow_up_never_counts():
    rates = ("1e-3", "3e-3", "1e-2")
    scan = _scan({"1e-3": _cell("1e-3", 0.80), "3e-3": _cell("3e-3", 0.85),
                  "1e-2": _cell("1e-2", 0.99, done=False, nonfinite=12)})
    row = RS.evaluate(scan, _fake(_plan(rates)))[0]
    assert row["best"] == "3e-3" and row["status"] == "settled"


def test_a_row_still_best_at_its_lowest_rate_settles_only_at_the_floor():
    scan = _scan({"3e-5": _cell("3e-5", 0.9), "1e-4": _cell("1e-4", 0.8)})
    assert RS.evaluate(scan, _fake(_plan(("3e-5", "1e-4"))))[0]["status"] == "edge: lowest rate"
    scan = _scan({"1e-5": _cell("1e-5", 0.9), "3e-5": _cell("3e-5", 0.8)})
    assert RS.evaluate(scan, _fake(_plan(("1e-5", "3e-5"))))[0]["status"] == "settled at the floor"


def test_a_cell_off_its_sizes_schedule_is_an_issue():
    rates = ("1e-3", "3e-3", "1e-2")
    scan = _scan({"1e-3": _cell("1e-3", 0.80), "3e-3": _cell("3e-3", 0.85, check=100), "1e-2": _cell("1e-2", 0.8)})
    row = RS.evaluate(scan, _fake(_plan(rates), {("top", 1_000, "scratch"): "3e-3"}))[0]
    assert any("checks of 100 steps" in e for e in row["issues"])


def test_a_divergence_at_the_recorded_rate_in_the_rerun_fails_that_rate_for_the_row():
    rates = ("1e-3", "3e-3", "1e-2")
    paper = [{"task": "top", "n": 1_000, "init": "", "out": f"{RS.FT_ROOT}r/s2", "lr": "3e-3"}]
    cells = {f"s/{lr}": _cell(lr, v) for lr, v in (("1e-3", 0.82), ("3e-3", 0.85), ("1e-2", 0.80))}
    cells["r/s2"] = _cell("3e-3", None, done=False, nonfinite=3)
    row = RS.evaluate({"cells": cells}, _fake(_plan(rates), {("top", 1_000, "scratch"): "3e-3"}, paper))[0]
    assert row["rerun_diverged"] == ["r/s2"] and row["best"] == "1e-3"
    assert any("recorded 3e-3" in e for e in row["issues"])


def test_a_recorded_rate_other_than_the_selected_one_is_an_issue():
    rates = ("1e-3", "3e-3", "1e-2")
    scan = _scan({"1e-3": _cell("1e-3", 0.80), "3e-3": _cell("3e-3", 0.85), "1e-2": _cell("1e-2", 0.8)})
    row = RS.evaluate(scan, _fake(_plan(rates), {("top", 1_000, "scratch"): "1e-3"}))[0]
    assert any("selected 3e-3, recorded 1e-3" in e for e in row["issues"])


def test_the_watcher_stops_at_the_first_nonfinite_training_loss():
    lines = ["Train AvgLoss: 0.69, AvgAcc: 0.5\n", "Train AvgLoss: 0.41, AvgAcc: 0.8\n", "Train AvgLoss: nan, AvgAcc: 0.5\n"]
    assert ES.nonfinite_check(lines) == 2
    assert ES.nonfinite_check(lines[:2]) is None
    assert ES.nonfinite_check(["Train AvgLoss: inf, AvgAcc: 0.5\n"]) == 0


def test_the_cell_script_records_a_divergence_and_never_retries_it():
    s = B.SCRIPT if hasattr(B, "SCRIPT") else (ROOT / "scripts/build_ft_budget_jobs.py").read_text()
    assert '[ ! -f ${CELL}/DIVERGED ] || { echo "${CELL} diverged: not retried"; exit ${HALT}; }' in s
    assert 'echo "FATAL: ${CELL} diverged (non-finite training loss)"; exit ${HALT}' in s
    assert 'diverged (NaN training loss)"; exit 1' not in s


def test_the_pulled_read_out_is_at_every_rows_recorded_rate():
    """Binds once the paper's read-out (fixed_metrics.json, complete) is pulled."""
    p = ROOT / "experiments/FIGS/data/v2/budget/fixed_metrics.json"
    if not p.exists():
        pytest.skip("the complete one-rule read-out is not pulled yet")
    import sys
    sys.path.insert(0, str(ROOT / "experiments/FIGS"))
    import mlst_results as M
    assert M.rate_mismatches(M._budget_cells(p)) == []


def test_the_new_output_layer_trains_at_5e_3_at_every_rate():
    """The methods sentence (PI 2026-11-21): the head trains at 5e-3 whatever the backbone rate, the 1e-5 floor included."""
    cells = (B.paper_fixed_cells() + B.fixed_sweep_rows_cells() + B.fixed_sweep_jc2b_cells() + B.fixed_sweep_all_cells()
             + B.fixed_sweep_edge_cells() + B.fixed_sweep_edge2_cells() + B.fixed_sweep_1e4_cells() + B.fixed_rate_cells())
    for c in cells:
        if c["init"]:
            assert abs(float(c["lr"]) * float(c["mult"]) - B.HEAD_CAP) < 1e-12, (c["out"], c["lr"], c["mult"])


def test_table_a15_is_validation_only_and_marks_the_chosen_rate_and_divergences():
    import sys
    sys.path.insert(0, str(ROOT / "experiments/FIGS"))
    import mlst_results as M
    rows = [{"task": "jc2b", "n": 1_000_000, "kind": "pre", "status": "settled at the floor", "best": "1e-5",
             "values": {"1e-5": 0.44, "3e-5": 0.43, "1e-4": 0.42}},
            {"task": "top", "n": 1_000, "kind": "pre", "status": "settled", "best": "1e-2",
             "values": {"3e-3": 0.90, "1e-2": 0.91, "3e-2": "diverged"}},
            {"task": "top", "n": 1_000, "kind": "scratch", "status": "running", "best": "3e-3",
             "values": {"1e-3": None, "3e-3": 0.88, "1e-2": 0.87}}]
    lines = M.table_lrsweep(rows).splitlines()
    assert any(ln.startswith("JetClass-II") and "0.4400$^{\\ast}$" in ln for ln in lines)
    top = [ln for ln in lines if "pretrained" in ln and "0.9100" in ln][0]
    assert "0.9100$^{\\ast}$" in top and "diverged" in top
    assert any("\\pending{run}" in ln for ln in lines)
    assert "frozen" not in "\n".join(lines) and "test" not in M.printed_caption("lrsweep")


def test_table_a15_separates_a_tie_at_four_decimals_and_keeps_a_sizes_rows_together():
    """Review of render dfe5942 (B11; LEDGER FT-7, PI 2026-11-22: ties compared at full precision): quark/gluon 1e4 from
    scratch printed 0.8056 at both 1e-3 and 3e-3 (160,863 and 160,862 of 199,680 jets, 0.805604 and 0.805599); the tied
    cells print the digits that separate them. (C) A size's pretrained row never ends a page apart from its from-scratch row."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments/FIGS"))
    import mlst_results as M
    rows = [{"task": "qg", "n": 10_000, "kind": "pre", "status": "settled", "best": "1e-2",
             "values": {"3e-3": 0.8187, "1e-2": 0.8214}},
            {"task": "qg", "n": 10_000, "kind": "scratch", "status": "settled", "best": "1e-3",
             "values": {"3e-4": 0.8050, "1e-3": 160_863 / 199_680, "3e-3": 160_862 / 199_680}}]
    lines = M.table_lrsweep(rows).splitlines()
    pre = next(ln for ln in lines if "pretrained" in ln)
    scratch = next(ln for ln in lines if M.SCRATCH_LABEL in ln)
    assert pre.endswith(r"\\*") and scratch.endswith(r" \\")
    assert "0.805604$^{\\ast}$" in scratch and "0.805599 &" in scratch and "0.8050 &" in scratch
    assert "0.8214$^{\\ast}$" in pre
    # fourth review (C9): a row still searching separates the leading tie too (top 1e4 from scratch, 0.9174 twice)
    open_row = [{"task": "qg", "n": 10_000, "kind": "scratch", "status": "searching", "best": None,
                 "values": {"3e-4": None, "1e-3": 0.917412, "3e-3": 0.917381}}]
    line = next(ln for ln in M.table_lrsweep(open_row).splitlines() if M.SCRATCH_LABEL in ln)
    assert "0.91741 & 0.91738" in line and "$^{\\ast}$" not in line


def test_rerun_parts_split_the_label_sets_and_scratch_from_the_rest():
    # PI 2026-11-22: A = the label sets and from scratch, B = every other pretrained network
    cells = B.fixed_rate_cells()
    for row in B.FIXED_RATE_ORDER:
        p = B.fixed_rate_parts(*row)
        assert p["a"] and not set(p["a"]) & set(p["b"]), row
        for i in p["a"]:
            assert not cells[i]["init"] or cells[i]["init"].startswith(B.FIXED_RATE_A_INITS), (row, cells[i])
        for i in p["b"]:
            assert cells[i]["init"].startswith(("rand", "flav", "l188kin")), (row, cells[i])
    # the top 1e3 parts as launched (ft-budget-fixed-rate-top1e3a/b-raunav)
    assert B.fixed_rate_parts("top", 1_000, "pre") == {"a": list(range(95, 111)), "b": list(range(111, 123))}


def test_every_rerun_cell_keeps_its_original_cells_task():
    """2026-11-23 (RR-8, RR-9): fixed_rate_cells passed the row's task to every pretrained cell, so the kinematic-only
    network's top 1e3 rerun ran as top (17 inputs) and failed to load its 7-input checkpoint. Each rerun cell must have
    the task of the original cell of the same network and size."""
    def key(c):
        return c["init"], c["n"], c["task"].removesuffix("kin")
    orig = {key(c): c["task"] for c in B.fixed_cells({c["n"] for c in B.fixed_rate_cells()}) if c["init"]}
    bad = [(key(c), c["task"], orig.get(key(c))) for c in B.fixed_rate_cells() if c["init"] and orig.get(key(c)) != c["task"]]
    assert not bad, bad
    assert any(c["task"] == "topkin" for c in B.fixed_rate_cells())


def test_a_rate_that_diverged_in_its_rerun_stays_failed_after_the_row_moves_on():
    """FT-10 (PI 2026-11-21): top 1e3 from scratch chose 3e-2, which diverged in all three rerun seeds (2026-11-23):
    the row moves to the next best rate and must not move back once 3e-2's rerun cells are no longer the recorded ones;
    its rerun goes into its own tree, since the cell script never retries a folder with a DIVERGED record."""
    rates = ("1e-3", "3e-3", "1e-2", "3e-2", "1e-1")
    scan = _scan({"1e-3": _cell("1e-3", 0.8846), "3e-3": _cell("3e-3", 0.8831), "1e-2": _cell("1e-2", 0.8859),
                  "3e-2": _cell("3e-2", 0.8930), "1e-1": _cell("1e-1", None, done=False, nonfinite=4)})
    fake = _fake(_plan(rates), {("top", 1_000, "scratch"): "1e-2"})
    fake.FIXED_RERUN_DIVERGED = {("top", 1_000, "scratch"): ("3e-2",)}
    row = RS.evaluate(scan, fake)[0]
    assert row["values"]["3e-2"] == RS.DIVERGED and row["best"] == "1e-2" and row["status"] == "settled"
    assert not any("recorded" in e for e in row["issues"]), row["issues"]
    assert B.paper_root("top", 1_000, "scratch") == B.FIXED_RATE2_ROOT
    cells = [c for c in B.fixed_rate_cells() if (c["task"], c["n"], c["init"]) == ("top", 1_000, "")]
    assert [c["lr"] for c in cells] == ["1e-2"] * 3 and all(c["out"].startswith(B.FIXED_RATE2_ROOT + "/") for c in cells)
    assert {c["out"] for c in cells} == {c["out"] for c in B.paper_fixed_cells() if (c["task"], c["n"], c["init"]) == ("top", 1_000, "")}


def test_the_cs15_checks_change_one_thing_each_and_touch_no_paper_cell():
    """PI 2026-11-25 (LEDGER §31, amending CS-15 and GO-8): two checks on one 188-class run, each the paper's JetClass-II
    1e6 cell with one change (the pretrained head kept; the new head at the backbone's rate), in their own tree; the
    reweighting and class-balance checks are dropped. A kept head changes the cell script of its own job only."""
    b = B
    ref = next(c for c in b.paper_fixed_cells() if (c["task"], c["n"], c["init"]) == ("jc2b", 1_000_000, "l188-s1"))
    kept, head = b.cs15_cells()
    same = lambda c, skip: {k: v for k, v in c.items() if k not in skip} == {k: v for k, v in ref.items() if k not in skip}  # noqa: E731
    assert same(kept, {"keephead", "out"}) and kept["keephead"] == 1 and kept["mult"] == ref["mult"] == "50.0"
    assert same(head, {"mult", "out"}) and head["mult"] == "1.0" and "keephead" not in head
    outs = [kept["out"], head["out"]]
    assert outs == [f"{b.CS15_ROOT}/leg_jc2b/l188-s1_{k}/N1000000/s1" for k in ("headkept", "head1x")]
    assert not set(outs) & {c["out"] for c in b.paper_fixed_cells()}
    (smoke,) = b.cs15_cells(smoke=True)
    assert smoke["out"].startswith(b.CS15_SMOKE_ROOT) and smoke["epochs"] == b.CS15_SMOKE_CHECKS == 4 and same(smoke, {"keephead", "out", "epochs"})
    text = b.spec("ft-budget-fixed-cs15-raunav", [kept, head], "mtx-s9.99", 2, "48Gi")
    assert text.count("KEEPHEAD=1; CELL=") == 1 and text.count('if [ "${KEEPHEAD:-0}" = 1 ]; then LOAD=(--load-model-weights /workspace/ckpt/${INIT}.pt); else') == 1
    assert text.count("head=pretrained-kept") == 1 and text.count("FATAL: head kept, but missing") == 1
    plain = b.spec("ft-budget-x-raunav", [head], "mtx-s9.99", 1, "48Gi")
    assert "KEEPHEAD" not in plain and "smoke_checks.py load-log --log" in plain
    import yaml
    assert yaml.safe_load(text)["spec"]["completions"] == 2


def test_part_e_is_the_head_rate_cell_on_five_other_runs():
    """PI 2026-11-30 (LEDGER 36, Part E): CS-15's head1x cell with only the pretrained run changed; retries 1."""
    ref = B.cs15_cells()[1]
    cells = B.part_e_cells()
    assert [c["init"] for c in cells] == ["l188-s2", "l188-s3", "r16q1-s1", "r16q1-s2", "r16q1-s3"]
    for c in cells:
        assert {k: v for k, v in c.items() if k not in ("init", "run_dir", "out")} == \
            {k: v for k, v in ref.items() if k not in ("init", "run_dir", "out")}
        assert c["mult"] == "1.0" and c["lr"] == "1e-4" and "keephead" not in c
        assert c["out"] == f"{B.CS15_ROOT}/leg_jc2b/{c['init']}_head1x/N1000000/s1"
    paper = {c["out"] for c in B.paper_fixed_cells()}
    assert not {c["out"] for c in cells} & paper
    text = B.spec("ft-budget-fixed-cs15-e-raunav", cells, "mtx-s9.99", 5, "58Gi", retries=B.PART_E_RETRIES)
    assert "backoffLimitPerIndex: 1\n" in text and "completions: 5\n" in text and "KEEPHEAD" not in text
    assert "backoffLimitPerIndex: 3\n" in B.spec("x-raunav", cells[:1], "mtx-s9.99", 1, "58Gi")


def test_the_sizes_rows_are_read_on_their_own_schedule_and_never_fall_back_to_an_original_rate():
    """User 2026-12-12: a half-decade row (3e4: 3,000 steps in checks of 25 under max(3,000, 0.08 N)) is read with
    --sizes; a one-rule schedule there is an issue, and the record to fill is SIZES_ROW_RATE."""
    n, rates = 30_000, ("1e-4", "3e-4", "1e-3")
    plan = {("jc1", n, "pre"): {lr: [f"{RS.FT_ROOT}s/{lr}"] for lr in rates}}
    fake = types.SimpleNamespace(sizes_search_plan=lambda: plan, sizes_row_cells=lambda: [],
                                 sizes_row_rate=lambda t, n_, k: None, sizes_steps=B.sizes_steps,
                                 sizes_check=B.sizes_check, FIXED_SEARCH_FLOOR="1e-5")
    steps, chk = B.sizes_steps(n), B.sizes_check(n)
    assert (steps, chk) == (3_000, 25)

    def cell(lr, best, check=chk):
        m = {"lr": lr, "steps_per_epoch": str(check), "max_epochs": str(steps // check)}
        return {"done": True, "superseded": False, "diverged_record": None,
                "attempts": [{"dir": "x", "manifest": m, "first_nonfinite_check": None, "best_metric": best}]}
    row = RS.evaluate(_scan({"1e-4": cell("1e-4", 0.80), "3e-4": cell("3e-4", 0.85), "1e-3": cell("1e-3", 0.8)}),
                      fake, sizes=True)[0]
    assert row["status"] == "settled" and row["best"] == "3e-4" and row["original"] is None
    assert any("record the row's rate in SIZES_ROW_RATE" in e for e in row["issues"])
    row = RS.evaluate(_scan({"1e-4": cell("1e-4", 0.80), "3e-4": cell("3e-4", 0.85, check=50), "1e-3": cell("1e-3", 0.8)}),
                      fake, sizes=True)[0]
    assert any("checks of 50 steps" in e for e in row["issues"])

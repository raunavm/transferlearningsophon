"""Fine-tuning the self-supervised model (masked particle modelling, configs/arms/v2_ssl_runs.txt; LEDGER 2026-12-18
~22:0x, 1-2): its own rate search on JetClass-II and JetClass at all seven sizes (scripts/build_ft_budget_jobs.py ssl-*
kinds, kind "ssl" in experiments/FT/rate_search.py, never averaged with the supervised "pre" rows), the supervised
cells' schedule at every size, ParT's fixed recipe on the full top and quark/gluon sets (scripts/build_ft_jobs.py
--ssl-full), every cell converting the init and requiring exactly the 39 fresh tensors, before training
(smoke_checks.py fresh-check) and after, storage line 90, and one read-out (experiments/FT/budget_metrics.py --expect-ssl
-> ssl_metrics.json). The runs are the flow-matching runs mtx-mpmcfm-s<k> (19 Dec)."""
import importlib.util
import json
import pathlib
import re
import subprocess

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("_bfb_ssl", "scripts/build_ft_budget_jobs.py")
RS = _load("_rs_ssl", "experiments/FT/rate_search.py")
FJ = _load("_bfj_ssl", "scripts/build_ft_jobs.py")
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
SETTLED = {(t, n): B.SSL_SEARCH_START[(t, n)][0] for t in B.SSL_TASKS for n in B.SSL_SIZES}
EXT = {("jc2b", 1_000): ("1e-2",), ("jc1", 1_000_000): ("1e-5",)}
CELLS = {"ssl-search": B.ssl_search_cells, "ssl-ext": B.ssl_ext_cells, "ssl-rows": B.ssl_row_cells}


def _settle(monkeypatch):
    monkeypatch.setattr(B, "SSL_ROW_RATE", dict(SETTLED))
    monkeypatch.setattr(B, "SSL_NOT_READ", ())
    monkeypatch.setattr(B, "SSL_METRICS", f"{B.SSL_ROOT}/ssl_metrics.json")
    monkeypatch.setattr(B, "SSL_SEARCH_EXT", dict(EXT))


def _script(text):
    return yaml.safe_load(text)["spec"]["template"]["spec"]["containers"][0]["args"][0]


def test_the_ssl_runs_are_their_own_list():
    assert B.ssl_runs() == ["mpmcfm-s1", "mpmcfm-s2", "mpmcfm-s3"]
    assert not [r for r in B.paper_runs() if r.startswith("mpm")]
    assert FJ.v2_ssl_inits() == [(f"mpmcfm-s{k}", f"{B.MTX_V2}/mtx-mpmcfm-s{k}") for k in (1, 2, 3)]
    # both builders route every run through the self-supervised path
    assert all(r.startswith(B.SSL_INIT_PREFIXES) for r in B.ssl_runs())
    assert all(FJ._is_mpm(n) and FJ._baseline(n) == "mpm" for n, _ in FJ.v2_ssl_inits())
    assert FJ.V2_SSL_FULL_ROOT == B.SSL_FULL_ROOT


def test_the_search_starts_where_the_supervised_pretrained_rows_started():
    assert B.SSL_SIZES == SIZES and set(B.SSL_SEARCH_START) == {(t, n) for t in ("jc2b", "jc1") for n in SIZES}
    for (t, n), rates in B.SSL_SEARCH_START.items():
        assert len(rates) == 2
        if n in B.SIZES_NEW[t]:
            assert rates == B.SIZES_SEARCH_START[("pre", n)]
        else:       # 1e4 and 1e6: the supervised row's settled rate and its runner-up
            assert B.FIXED_ROW_RATE[(t, n)] in rates
    cells = B.ssl_search_cells()
    assert len(cells) == 28 and {c["init"] for c in cells} == {"mpmcfm-s1"} and {c["s"] for c in cells} == {1}
    for c in cells:
        assert c["run_dir"] == f"{B.MTX_V2}/mtx-mpmcfm-s1"
        assert c["out"] == f"{B.SSL_SEARCH_ROOT}/{B.TASKS[c['task']][4]}/mpmcfm-s1_lr{c['lr']}/N{c['n']}/s1"


def test_every_ssl_cell_has_the_schedule_of_the_supervised_cells_of_its_size(monkeypatch):
    _settle(monkeypatch)
    keys = ("task", "epochs", "spe", "patience", "val", "valf", "valmem", "mult")
    sup = {(c["task"], c["n"]): c for c in B.sizes_row_cells(with_search=True) if c["init"]}
    for c in B.ssl_search_cells() + B.ssl_ext_cells() + B.ssl_row_cells(with_search=True):
        # the one rule's 1e4 and 1e6 cells, the sizes rule's elsewhere, each at the same rate for the comparison
        ref = (B.fixed_cell(c["task"], "l188-s1", c["n"], 1, c["lr"]) if c["n"] in B.SIZES_KEPT
               else B.sizes_cell(c["task"], "l188-s1", c["n"], 1, c["lr"]))
        assert {k: c[k] for k in keys} == {k: ref[k] for k in keys}, c
        if c["n"] in B.SIZES_NEW[c["task"]]:
            s = sup[(c["task"], c["n"])]
            assert (c["epochs"], c["spe"], c["val"], c["valmem"]) == (s["epochs"], s["spe"], s["val"], s["valmem"])


def test_outputs_are_lean_except_jetclass2_at_1e6(monkeypatch):
    _settle(monkeypatch)
    for c in B.ssl_search_cells() + B.ssl_ext_cells() + B.ssl_row_cells():
        assert bool(c.get("lean")) == ((c["task"], c["n"]) != ("jc2b", 1_000_000)), c


def test_rows_run_2_and_3_at_the_settled_rate_and_read_run_1_from_its_search_cell(monkeypatch):
    monkeypatch.setattr(B, "SSL_ROW_RATE", {("jc2b", 30_000): "1e-3"})
    new, read = B.ssl_row_cells(), B.ssl_row_cells(with_search=True)
    assert [(c["init"], c["lr"], c["out"]) for c in new] == [
        (f"mpmcfm-s{k}", "1e-3", f"{B.SSL_ROOT}/leg_jc2b/mpmcfm-s{k}/N30000/s1") for k in (2, 3)]
    assert read[0]["out"] == f"{B.SSL_SEARCH_ROOT}/leg_jc2b/mpmcfm-s1_lr1e-3/N30000/s1" and read[1:] == new


def test_an_extension_joins_its_rows_plan_as_kind_ssl(monkeypatch):
    monkeypatch.setattr(B, "SSL_SEARCH_EXT", {("jc1", 1_000): ("1e-2",)})
    plan = B.ssl_search_plan()
    assert {k for *_, k in plan} == {"ssl"} and len(plan) == 14
    assert list(plan[("jc1", 1_000, "ssl")]) == ["1e-3", "3e-3", "1e-2"]
    assert all(len(dirs) == 1 for rates in plan.values() for dirs in rates.values())     # run 1 alone, never averaged


def test_the_supervised_plans_and_cells_hold_no_ssl_cell(monkeypatch):
    _settle(monkeypatch)
    for plan in (B.sizes_search_plan(), B.fixed_search_plan()):
        assert {k for *_, k in plan} <= {"pre", "scratch"}
        dirs = [d for rates in plan.values() for ds in rates.values() for d in ds]
        assert not [d for d in dirs if any("/" + p in d for p in B.SSL_INIT_PREFIXES)
                    or d.startswith((B.SSL_ROOT + "/", B.SSL_SEARCH_ROOT + "/"))]
    assert not [c for c in B.sizes_row_cells(with_search=True) + B.paper_fixed_cells()
                if c["init"].startswith(B.SSL_INIT_PREFIXES)]


def _rec(lr, n, best):
    m = {"lr": lr, "steps_per_epoch": str(B.sizes_check(n)), "max_epochs": str(B.sizes_steps(n) // B.sizes_check(n))}
    return {"done": True, "superseded": False, "diverged_record": None,
            "attempts": [{"dir": "x", "manifest": m, "first_nonfinite_check": None, "best_metric": best}]}


def test_rate_search_reads_the_ssl_rows_alone(monkeypatch):
    t, n = "jc2b", 30_000
    monkeypatch.setattr(B, "SSL_SEARCH_EXT", {(t, n): ("3e-3",)})
    vals = {"1e-4": 0.30, "1e-3": 0.32, "3e-3": 0.31}
    cells = {d[len(RS.FT_ROOT):]: _rec(lr, n, vals[lr])
             for lr, dirs in B.ssl_search_plan()[(t, n, "ssl")].items() for d in dirs}
    rows = RS.evaluate({"cells": cells}, B, ssl=True)
    assert len(rows) == 14 and {r["kind"] for r in rows} == {"ssl"}
    row = next(r for r in rows if (r["task"], r["n"]) == (t, n))
    assert row["status"] == "settled" and row["best"] == "1e-3" and row["original"] is None
    assert any("record the row's rate in SSL_ROW_RATE" in e for e in row["issues"])
    assert {r["status"] for r in rows if r is not row} == {"running"}
    monkeypatch.setattr(B, "SSL_ROW_RATE", {(t, n): "1e-3"})
    row = next(r for r in RS.evaluate({"cells": cells}, B, ssl=True) if (r["task"], r["n"]) == (t, n))
    assert row["recorded"] == "1e-3" and not row["issues"]
    # a run 1 cell off the sizes schedule is an issue, as for the supervised rows
    cells["ssl_search/leg_jc2b/mpmcfm-s1_lr1e-4/N30000/s1"]["attempts"][0]["manifest"]["steps_per_epoch"] = "50"
    row = next(r for r in RS.evaluate({"cells": cells}, B, ssl=True) if (r["task"], r["n"]) == (t, n))
    assert any("checks of 50 steps" in e for e in row["issues"])
    # the supervised read-outs of the same scan see none of it
    assert {r["kind"] for r in RS.evaluate({"cells": cells}, B, sizes=True)} <= {"pre", "scratch"}


@pytest.fixture(autouse=True)
def _any_tag(monkeypatch):
    """These tests build at tags that do not exist (the tag's own check: tests/test_ssl_guards.py)."""
    import ssl_guards
    monkeypatch.setattr(ssl_guards, "check", lambda *a: None)


def _main(tmp_path, monkeypatch, *args):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    B.main(["--tag", "mtx-test", "--storage-line", "90", *args])
    return {p.name: p.read_text() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("kind", sorted(CELLS))
def test_each_ssl_kind_converts_the_init_and_checks_the_39_fresh_tensors(kind, tmp_path, monkeypatch):
    _settle(monkeypatch)
    specs = _main(tmp_path, monkeypatch, kind)
    parts = B.ssl_parts(CELLS[kind]())
    assert set(specs) == {f"job-ft-budget-{kind}-{p}-raunav.yaml" for p in parts}
    root = B.SSL_ROOT if kind == "ssl-rows" else B.SSL_SEARCH_ROOT
    for part, (mem, cells) in parts.items():
        text = specs[f"job-ft-budget-{kind}-{part}-raunav.yaml"]
        script = _script(text)
        assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
        assert "python3 experiments/FT/mpm_init.py --src /workspace/ckpt/${INIT}.pt" in script
        assert "--expect-fresh 39" in script and "FRESHRE='" + B.MPM_FRESH_RE + "'" in script
        assert "lr_mult \"(r'${FRESHRE}', ${MULT})\"" in script
        assert '[ "${USED}" -le 90 ]' in script
        assert yaml.safe_load(text)["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["memory"] == mem
        lines = dict(re.findall(r"^\s*(\d+)\) (TASK=.*);;$", script, re.M))
        assert len(lines) == len(cells)
        for i, c in enumerate(cells):
            ln = lines[str(i)]
            k = c["init"].rsplit("-s", 1)[1]
            assert f"INIT=mpmcfm-s{k}; RUN_DIR={B.MTX_V2}/mtx-mpmcfm-s{k};" in ln and f"LR={c['lr']};" in ln
            assert f"CELL={c['out']}" in ln and c["out"].startswith(root + "/")
            assert ("LEAN=1;" in ln) == ((c["task"], c["n"]) != ("jc2b", 1_000_000))


def _init_lines(script: str) -> str:
    """The cell script's init lines, FRESHRE= through the LOAD that takes INITPT (MPM_INIT_LINES' first pair)."""
    a = script.index("  FRESHRE='mod\\.fc\\..*'")
    return script[a:script.index("\n", script.index("  LOAD=(--load-model-weights ${INITPT}")) + 1]


def _run_init_lines(lines: str, init: str, fail: int, tmp_path) -> tuple:
    """Run the init lines in bash with python3 and cp stubbed: python3 records its arguments and fails the fresh-check
    with `fail`. (exit code, recorded calls, stdout)."""
    calls = tmp_path / f"calls_{init}_{fail}"
    sh = ("set -euo pipefail\nHALT=42; CELL=/c; NET=net.py; CFG=c.yaml; K=188; INIT=" + init + "\n"
          f'python3 () {{ echo "$*" >> {calls}; case "$*" in *fresh-check*) return {fail};; esac; }}\n'
          "cp () { :; }\n" + lines + 'echo "TRAINING ${INITPT}"\n')
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
    return r.returncode, (calls.read_text().splitlines() if calls.exists() else []), r.stdout


def test_a_self_supervised_init_is_converted_and_fresh_checked_before_training(tmp_path):
    script = B.cell_script(B.ssl_search_cells()[:1], 90)
    conv, chk = script.index("python3 experiments/FT/mpm_init.py"), script.index("smoke_checks.py fresh-check")
    assert conv < chk < script.index("python3 experiments/FT/ft_weaver.py")
    assert ("    python3 experiments/FT/smoke_checks.py fresh-check --src /workspace/ckpt/${INIT}.pt --trunk ${INITPT} \\\n"
            '      --network ${NET} --data-config ${CFG} --num-classes ${K} "${FRESHCHK[@]}" --out ${CELL}/fresh_check.json'
            " || exit ${HALT};;\n") in script
    lines = _init_lines(script)
    want = ("experiments/FT/smoke_checks.py fresh-check --src /workspace/ckpt/{i}.pt --trunk /workspace/ckpt/{i}.trunk.pt "
            "--network net.py --data-config c.yaml --num-classes 188 --fresh-prefix mod.cls_token mod.cls_blocks. "
            "mod.norm. --expect-fresh 39 --out /c/fresh_check.json")
    # every run of the list and the rehearsal's mpm- init: conversion, then the check, then training from the trunk
    for init in B.ssl_runs() + ["mpm-cfmsmoke1"]:
        rc, calls, out = _run_init_lines(lines, init, 0, tmp_path)
        assert rc == 0 and len(calls) == 2 and calls[0].startswith(f"experiments/FT/mpm_init.py --src /workspace/ckpt/{init}.pt")
        assert calls[1] == want.format(i=init) and f"TRAINING /workspace/ckpt/{init}.trunk.pt" in out
        # a failed check stops the cell with HALT before anything trains
        rc, calls, out = _run_init_lines(lines, init, 1, tmp_path)
        assert rc == 42 and len(calls) == 2 and "TRAINING" not in out


def test_no_supervised_cell_gets_the_self_supervised_lines(tmp_path, monkeypatch):
    _settle(monkeypatch)
    sup = B.paper_fixed_cells() + B.sizes_row_cells(with_search=True)
    assert sup and not [c for c in sup if c["init"].startswith(B.SSL_INIT_PREFIXES)]
    for cells in (sup[:5], [c for c in sup if not c["init"]][:2]):
        script = B.cell_script(cells, 90)
        assert "fresh-check" not in script and "mpm_init.py" not in script and "FRESHCHK" not in script
    # in a script that holds the lines, a supervised init takes neither the conversion nor the check
    lines = _init_lines(B.cell_script(B.ssl_search_cells()[:1], 90))
    for init in sorted({c["init"] for c in sup if c["init"]}):
        rc, calls, out = _run_init_lines(lines, init, 1, tmp_path)
        assert rc == 0 and calls == [] and f"TRAINING /workspace/ckpt/{init}.pt" in out
    # nor any supervised full-set spec
    assert "fresh-check" not in _script(FJ.kin_full_spec("mtx-test")[1])


def test_ssl_kinds_run_only_at_the_storage_line_90_and_never_launch_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    for line in ([], ["--storage-line", "85"]):
        with pytest.raises(SystemExit):
            B.main(["--tag", "mtx-test", *line, "ssl-search"])
    monkeypatch.setattr(B, "SSL_SEARCH_EXT", {})
    with pytest.raises(SystemExit):           # no extension recorded
        B.main(["--tag", "mtx-test", "--storage-line", "90", "ssl-ext"])
    with pytest.raises(SystemExit):           # indices are within one part
        B.main(["--tag", "mtx-test", "--storage-line", "90", "--indices", "0", "ssl-search"])
    assert not list(tmp_path.iterdir())


def test_the_readout_waits_for_every_cell_and_is_refused_before_every_row_settled(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SSL_NOT_READ", ())
    monkeypatch.setattr(B, "SSL_ROW_RATE", {("jc2b", 1_000_000): "3e-4"})
    with pytest.raises(SystemExit):
        _main(tmp_path, monkeypatch, "readout-ssl")
    # a draft reads the settled rows it is asked for, into a file of its own
    monkeypatch.setattr(B, "SSL_NOT_READ", tuple(r for r in B.SSL_SEARCH_START if r != ("jc2b", 1_000_000)))
    assert len(B.ssl_readout_cells()) == 3 + 2 * 3
    _settle(monkeypatch)
    script = _script(_main(tmp_path, monkeypatch, "readout-ssl")["job-budget-readout-ssl-raunav.yaml"])
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    cells = B.ssl_readout_cells()
    assert len(cells) == 2 * 7 * 3 + 2 * 3
    assert all(d in script for d in cells.values())
    assert (f"budget_metrics.py --root {B.SSL_ROOT} --expect-ssl --out {B.SSL_ROOT}/ssl_metrics.json.new" in script
            and '[ "${USED}" -le 90 ]' in script)


def test_the_readout_keys_each_cell_by_its_run(tmp_path, monkeypatch):
    bm = _load("_bm_ssl", "experiments/FT/budget_metrics.py")
    real = bm._load

    def load(name, rel):
        m = real(name, rel)
        if name == "build_ft_budget_jobs":
            m.SSL_ROW_RATE.update(SETTLED)
            m.SSL_NOT_READ = ()
        return m
    monkeypatch.setattr(bm, "_load", load)
    cell = tmp_path / "ssl_search/leg_jc2b/mpmcfm-s1_lr1e-3/N1000/s1"
    cell.mkdir(parents=True)
    bm.LEAN.write(cell / "pred_lean.npz", np.array([1, 2, 3]), np.array([1, 2, 0]))
    (cell / "early_stop.json").write_text(json.dumps({"best_epoch": 3, "best_metric": 0.2}))
    (cell / "ft_manifest.json").write_text(json.dumps({"lr": "1e-3", "init": "mpmcfm-s1"}))
    (cell / "DONE").touch()
    out = tmp_path / "ssl_metrics.json"
    bm.main(["--root", str(tmp_path / "ssl"), "--expect-ssl", "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["expected"] == 48 and list(d["cells"]) == ["leg_jc2b/mpmcfm-s1/N1000/s1"] and len(d["missing"]) == 47
    assert d["cells"]["leg_jc2b/mpmcfm-s1/N1000/s1"]["dir"] == str(cell)
    assert "leg_top/mpmcfm-s2/N1200000/s1" in d["missing"] and "leg_qg/mpmcfm-s3/N1600000/s1" in d["missing"]


def test_the_full_sets_take_the_supervised_recipe_with_the_self_supervised_init():
    specs = FJ.ssl_full_specs("mtx-test")
    assert len(specs) == 6
    kin = _script(FJ.kin_full_spec("mtx-test")[1])
    train = [ln for ln in kin.splitlines() if "--num-epochs" in ln or "--start-lr" in ln]
    assert train
    for (init, run), d in ((r, d) for r in FJ.v2_ssl_inits() for d in FJ.BENCH_SETS):
        script = _script(specs[f"ft-v2-bench-best70ssl-{init}-{d}-raunav"])
        assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
        n = dict(B.SSL_FULL)[d]
        assert f"resolve --run-dir {run} --rule best70 --link /workspace/ckpt/{init}.src.pt" in script
        assert f"mpm_init.py --src /workspace/ckpt/{init}.src.pt --out /workspace/ckpt/{init}.pt" in script
        assert "--expect-fresh 39" in script and '[ "${NMULT}" -eq 43 ]' in script
        # the cell keeps the resolved start (run, metric, sha256), which v2_ssl.identity reads, not the conversion's record
        assert "cp /workspace/ckpt/${name}.src.pt.json ${OUT}/init_checkpoint.json; cp /workspace/ckpt/${name}.pt.json ${OUT}/mpm_init.json\n" in script
        assert f"ROOT_OUT={B.SSL_FULL_ROOT}\n" in script and B.ssl_full_dir(d, "mpmcfm-s1", n).startswith(B.SSL_FULL_ROOT)
        # the full-set cell's own folder is the read-out's (budget_metrics.py --expect-ssl keys it by the run)
        assert B.ssl_full_dir(d, init, n) == f"{B.SSL_FULL_ROOT}/leg_{d}/{init}/N{n}/s1"
        # the fresh-tensor check runs on the converted init before the training command, and stops the cell
        check = (f"python3 experiments/FT/smoke_checks.py fresh-check --src /workspace/ckpt/${{name}}.src.pt --trunk ${{ckpt}}"
                 " \\\n  --network experiments/MTX/ParT_sophon_arch_mtx.py --data-config ${CFG} --num-classes 2 \\\n"
                 "  --fresh-prefix mod.cls_token mod.cls_blocks. mod.norm. --expect-fresh 39 --out ${OUT}/fresh_check.json"
                 " || exit ${HALT}\n")
        flat = re.sub(r"\n\s+", "\n  ", script)
        # on the network the cell trains (bench_v2ckpt's --network-config and head width)
        assert flat.count(check) == 1 and "--network-config experiments/MTX/ParT_sophon_arch_mtx.py -o num_classes 2 " in script
        assert script.index("smoke_checks.py fresh-check") < script.index("python3 experiments/FT/ft_weaver.py")
        assert '[ "$p" -le 90 ]' in script and '-lt 85 ]' not in script and '-lt 92 ]' not in script
        assert f'{d})'.ljust(5) + f'echo "{n}";;' in script and f"for D in {d}; do" in script
        # the same training command as the supervised full-set cells (bench_v2ckpt; the kinematic-only spec)
        assert all(ln in script for ln in train)

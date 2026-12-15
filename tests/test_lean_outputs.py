"""User 2026-12-13 (17:54 report, 1): a lean row cell's outputs suffice for the read-out (experiments/FT/lean_preds.py,
experiments/FT/budget_metrics.py, experiments/FT/jc1_acc_boot.py, scripts/build_ft_budget_jobs.py LEAN_LINES)."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bm = _load("budget_metrics", "experiments/FT/budget_metrics.py")
lean = _load("lean_preds", "experiments/FT/lean_preds.py")
boot = _load("jc1_acc_boot", "experiments/FT/jc1_acc_boot.py")
b = _load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")


def _cell(root: pathlib.Path, tree: str) -> pathlib.Path:
    """A finished lean cell holding exactly what a lean cell writes besides its test output."""
    cell = root / tree / "l188-s2" / "N1000" / "s1"
    cell.mkdir(parents=True)
    (cell / "DONE").touch()
    (cell / "early_stop.json").write_text(json.dumps({"best_epoch": 6, "best_metric": 0.3, "metrics": {"0": 0.1}}))
    (cell / "ft_manifest.json").write_text(json.dumps({"lr": "1e-3", "init": "l188-s2"}))
    return cell


def test_jetclass_ii_lean_cell_reads_out_the_accuracy_of_its_logits(tmp_path):
    r = np.random.default_rng(1)
    y = np.repeat(np.arange(188), 20)
    z = (r.normal(size=(y.size, 188)) + 2.0 * np.eye(188)[y]).astype(np.float32)
    fd = tmp_path / "run_features"
    fd.mkdir()
    np.save(fd / "logits.npy", z)
    np.save(fd / "label188.npy", y.astype(np.int16))
    cell = _cell(tmp_path / "root", "leg_jc2b")
    assert lean.main(["jc2b", "--src", str(fd), "--out", str(cell / "pred_lean.npz")]) == 0
    out = tmp_path / "m.json"
    assert bm.main(["--root", str(tmp_path / "root"), "--out", str(out), "--trees", "leg_jc2b"]) == 0
    doc = json.loads(out.read_text())
    m = doc["cells"]["leg_jc2b/l188-s2/N1000/s1"]
    assert doc["missing"] == [] and m["outputs"] == "lean" and m["n_jets"] == y.size
    assert m["accuracy"] == pytest.approx(float((z.argmax(1) == y).mean()), abs=0)
    assert m["early_stop"]["best_epoch"] == 6 and m["recipe"]["lr"] == "1e-3"


def test_jetclass_lean_cell_matches_pred_root_for_read_out_and_bootstrap(tmp_path):
    uproot = pytest.importorskip("uproot")
    r = np.random.default_rng(2)
    y = r.integers(0, 10, 500)
    p = r.random((500, 10)) + 1.5 * np.eye(10)[y]
    p /= p.sum(1, keepdims=True)
    branches = {f"score_{c}": p[:, i] for i, c in enumerate(lean.JC1_CLASSES)}
    branches |= {c: (y == i).astype(np.int32) for i, c in enumerate(lean.JC1_CLASSES)}
    src = tmp_path / "pred.root"
    with uproot.recreate(src) as f:
        f["Events"] = branches
    cell = _cell(tmp_path / "root", "leg2")
    assert lean.main(["jc1", "--src", str(src), "--out", str(cell / "pred_lean.npz")]) == 0
    out = tmp_path / "m.json"
    assert bm.main(["--root", str(tmp_path / "root"), "--out", str(out), "--trees", "leg2"]) == 0
    m = json.loads(out.read_text())["cells"]["leg2/l188-s2/N1000/s1"]
    full_c, full_y = boot.correct(src)
    lean_c, lean_y = boot.correct(cell / "pred.root")        # no pred.root in a lean cell: pred_lean.npz beside it
    assert np.array_equal(full_c, lean_c) and np.array_equal(full_y, lean_y)
    assert m["accuracy"] == pytest.approx(float(full_c.mean()), abs=0) and m["n_jets"] == 500


def test_row_and_extension_cells_are_lean_and_their_spec_writes_no_feature_dump(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SIZES_ROW_RATE", {("jc2b", 1_000): "1e-3", ("jc1", 1_000): "1e-3"})
    monkeypatch.setattr(b, "SIZES_ROW_RATE_SCRATCH", {("jc2b", 1_000): "3e-3", ("jc1", 1_000): "1e-2"})
    rows = b.sizes_row_cells()
    assert rows and all(c.get("lean") for c in rows) and all(c.get("lean") for c in b.sizes_ext_cells())
    assert not any(c.get("lean") for c in b.sizes_search_cells())       # the running search keeps its outputs
    text = b.spec("t-raunav", rows, "tag", 4, "24Gi", line=90, line_cap=b.storage_line.ROWS_MAX)
    lean_part = text.split('if [ "${LEAN:-0}" = 1 ]; then\n', 1)[1].split("          else\n")[0]
    assert "--out ${RUN}/features" in lean_part and "--predict-output ${RUN}/pred.root" in lean_part
    assert "${CELL}/features" not in lean_part and "${CELL}/pred.root" not in lean_part
    assert '[ "${LEAN:-0}" = 1 ] || cp ${RUN}/net_epoch-${LAST}_state.pt' in text
    assert '[ "${USED}" -le 90 ]' in text


def test_specs_without_lean_cells_are_unchanged_and_no_line_above_90():
    cells = b.sizes_search_cells()[:2]
    text = b.spec("t-raunav", cells, "tag", 2, "24Gi", line=90)
    assert "LEAN" not in text
    with pytest.raises(SystemExit):
        b.storage_line.check(92)
    with pytest.raises(SystemExit):
        b.storage_line.check(92, b.storage_line.ROWS_MAX)     # rows back to 90% (2026-12-15)
    assert b.storage_line.check(90, b.storage_line.ROWS_MAX) == 90


def test_longest_cells_come_first():
    cells = b.longest_first(b.sizes_search_cells())
    steps = [c["epochs"] * c["spe"] for c in cells]
    assert steps == sorted(steps, reverse=True) and cells[0]["n"] == 300_000

"""experiments/EVAL/probe_scaling.py: the new sizes come from the largest split, the stored sizes pass through, and a
rebuilt stored size whose labels differ from its extraction stops the job."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_scaling", ROOT / "experiments/EVAL/probe_scaling.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def _split(d: pathlib.Path, x: np.ndarray, y: np.ndarray):
    d.mkdir(parents=True)
    np.save(d / "features.npy", x.astype(np.float32))
    np.save(d / "label188.npy", y.astype(np.int16))
    np.save(d / "rows.npy", np.arange(y.size))
    (d / "manifest.json").write_text(json.dumps({"n_feature_rows": int(y.size), "n_stream": int(y.size),
                                                 "checkpoint_sha256": "abc"}))


def _top(tmp_path, monkeypatch, n_big=4_000, flip_small=False):
    r = np.random.default_rng(0)
    y = r.integers(0, 2, n_big)
    x = r.normal(size=(n_big, 128)) + y[:, None] * 0.3
    base = tmp_path / "m" / "top"
    _split(base / f"train_N{n_big}" / "best70.itop4", x, y)
    ys = y[:1_000].copy()
    if flip_small:
        ys[0] = 1 - ys[0]
    _split(base / "train_N1000" / "best70.itop4", x[:1_000], ys)
    yv = r.integers(0, 2, 2_000)
    _split(base / "val" / "best70.itop4", r.normal(size=(2_000, 128)) + yv[:, None] * 0.3, yv)
    _split(base / "test" / "best70.itop4", r.normal(size=(2_000, 128)) + yv[:, None] * 0.3, yv)
    monkeypatch.setattr(ps.pb, "FILL_ROOT", tmp_path)
    monkeypatch.setattr(ps, "SIZES", (100, 300, 1_000, 3_000))
    ps.pb.set_grid("v5")
    stored = {"1000": {"accuracy": 0.5, "C": 1.0, "converged": True}, str(n_big): {"accuracy": 0.6, "C": 1.0,
                                                                                    "converged": True}}
    return stored


def test_new_sizes_are_fitted_and_stored_sizes_pass_through(tmp_path, monkeypatch):
    stored = _top(tmp_path, monkeypatch)
    cells, checks = ps.task_cells("m", "top", "best70", stored)
    assert sorted(map(int, cells)) == [100, 300, 1_000, 3_000, 4_000]
    assert cells["1000"]["from"] == "fits_v5_fill" and cells["1000"]["accuracy"] == 0.5
    assert cells["4000"]["from"] == "fits_v5_fill"
    assert all(cells[n]["from"] == "probe_scaling" and cells[n]["n_train"] == int(n) for n in ("100", "300", "3000"))
    assert 0.5 < cells["3000"]["accuracy"] <= 1.0
    assert checks == {"1000": {"labels_equal": True, "feature_max_abs_diff": 0.0}}


def test_a_stored_size_that_is_not_a_prefix_stops_the_job(tmp_path, monkeypatch):
    stored = _top(tmp_path, monkeypatch, flip_small=True)
    with pytest.raises(SystemExit, match="labels differ"):
        ps.task_cells("m", "top", "best70", stored)


def test_the_sizes_are_half_a_decade_apart_up_to_a_million():
    assert ps.SIZES == (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)


def test_jetclass_ii_takes_the_staged_set_of_each_size_even_when_it_holds_fewer_jets(tmp_path, monkeypatch):
    """The class-balanced JetClass-II set of 3x10^5 holds 293,356 jets (B6); the probe at that size uses the staged set
    as fine-tuning does and records the jets it holds (probe-scaling-raunav stopped on it, 2026-12-13)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    r = np.random.default_rng(1)
    n_big, short = 1_000, 280
    y = r.integers(0, 4, n_big)
    x = r.normal(size=(n_big, 128)) + y[:, None] * 0.3
    base = tmp_path / "m" / "jc2bal"
    _split(base / f"train_N{n_big}" / "best70", x, y)
    yv = r.integers(0, 4, 2_000)
    for s in ("val", "test"):
        _split(base / s / "best70", r.normal(size=(2_000, 128)) + yv[:, None] * 0.3, yv)
    bal = tmp_path / "bal"
    bal.mkdir()
    ids = np.arange(5_000, 5_000 + n_big)
    pq.write_table(pa.table({"jc2bal_src": ids}), bal / f"train_N{n_big}_s1.parquet")
    pq.write_table(pa.table({"jc2bal_src": ids[::-1][:short]}), bal / "train_N300_s1.parquet")
    monkeypatch.setattr(ps.pb, "NEW_ROOT", tmp_path)
    monkeypatch.setattr(ps.pb, "BAL", bal)
    monkeypatch.setattr(ps, "SIZES", (300,))
    ps.pb.set_grid("v5")
    cells, _ = ps.task_cells("m", "jc2bal", "best70", {str(n_big): {"accuracy": 0.6, "C": 1.0, "converged": True}})
    assert cells["300"]["n_train"] == short and cells["300"]["from"] == "probe_scaling"

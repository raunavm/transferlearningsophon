"""Fine-tuned read-outs against the scores they come from, and the refusals of roc_points.run_pairs188 and of the
200k validation set."""
import importlib.util
import json
import pathlib
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


bm = _load("budget_metrics", "experiments/FT/budget_metrics.py")
LP = bm._load("linear_probe_v2", "experiments/EVAL/linear_probe_v2.py")


def test_jetclass_ii_accuracy_is_the_argmax_of_each_jets_own_logits(tmp_path):
    r = np.random.default_rng(0)
    y = np.r_[np.repeat(np.arange(188), 5), np.zeros(400, int)]                 # classes of unequal size
    z = r.normal(size=(y.size, 188)) + 2.5 * np.eye(188)[y]
    (tmp_path / "features").mkdir()
    np.save(tmp_path / "features/logits.npy", z.astype(np.float32))
    np.save(tmp_path / "features/label188.npy", y)
    assert bm.jc2b_metrics(tmp_path, LP)["accuracy"] == pytest.approx((z.argmax(1) == y).mean(), abs=1e-9)


def test_jetclass_scores_are_read_by_class_name(tmp_path):
    uproot = pytest.importorskip("uproot")
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(1)
    y = r.permutation(np.repeat(np.arange(10), 60))
    p = np.exp(r.normal(size=(600, 10)) + 2 * np.eye(10)[y])
    p /= p.sum(1, keepdims=True)
    with uproot.recreate(tmp_path / "pred.root") as f:
        f["Events"] = {**{f"score_{c}": p[:, i] for i, c in enumerate(LP.JC1_CLASSES)}, **{c: (y == i).astype(np.int32) for i, c in enumerate(LP.JC1_CLASSES)}}
    m = bm.jc1_metrics(tmp_path, LP)
    assert m["accuracy"] == pytest.approx((p.argmax(1) == y).mean())
    assert m["macro_auc_ovr"] == pytest.approx(np.mean([roc_auc_score(y == c, p[:, c]) for c in range(10)]))


def test_the_200k_validation_set_takes_no_training_jet():
    sj = _load("stage_jc2_balanced", "experiments/FT/stage_jc2_balanced.py")
    lab = np.repeat(np.arange(188), np.r_[np.full(187, 7_000), 40])
    census = {"ft_heldout": (np.arange(lab.size), lab), "ft_test": (sj.SRC_MULT + np.arange(lab.size), lab)}
    val, p = sj.val_200k_ids(census), sj.plan(census, {"a": ((0,), (1,))})
    assert np.unique(val).size == val.size == 200_000 and not np.intersect1d(val, p["train_N1000000_s1.parquet"]).size
    assert val.max() < sj.SRC_MULT                                    # none from the test files


@pytest.fixture
def rp(tmp_path, monkeypatch):
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    monkeypatch.setattr(rp, "PROBE_BAL", tmp_path / "probe")
    d = tmp_path / "probe/mtx-l188-s1/jc2bal/test/best70"
    d.mkdir(parents=True)
    y = np.repeat(np.arange(188), 4)
    np.save(d / "label188.npy", y)
    z = np.random.default_rng(0).normal(size=(y.size, 188)) + 3 * np.eye(188)[y]
    return rp, y, z, tmp_path


def test_a_probe_on_other_test_jets_is_refused(rp, monkeypatch):
    rp, y, z, d = rp
    monkeypatch.setattr(rp, "probe_logits188", lambda model, ck, pooled=False: (z, np.roll(y, 1), pathlib.Path(__file__)))
    with pytest.raises(SystemExit, match="not the balanced test jets"):
        rp.run_pairs188(types.SimpleNamespace(mode="probe", models=["mtx-r16q1-s1"], family="pairs188_probe"), d)


def test_fine_tuned_logits_must_give_the_printed_accuracy(rp, monkeypatch):
    rp, y, z, d = rp
    cell = d / "leg_jc2b/r16q1-s1/N1000000/s1"
    (cell / "features").mkdir(parents=True)
    (cell / "DONE").touch()
    np.save(cell / "features/logits.npy", z)
    np.save(cell / "features/label188.npy", y)
    fake = types.SimpleNamespace(paper_cells=lambda task, n: {"mtx-r16q1-s1": str(cell)})
    monkeypatch.setattr(rp, "importlib", types.SimpleNamespace(util=types.SimpleNamespace(
        spec_from_file_location=lambda *a: types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda m: None)),
        module_from_spec=lambda s: fake)))
    monkeypatch.setattr(rp, "ft_manifest", lambda c: None)
    acc = float((z.argmax(1) == y).mean())
    a = types.SimpleNamespace(mode="ft", models=["mtx-r16q1-s1"], family="pairs188_ft")
    monkeypatch.setattr(rp, "FT_METRICS", lambda: {"cells": {"leg_jc2b/r16q1-s1/N1000000/s1": {"accuracy": acc + 1 / y.size}}})
    with pytest.raises(SystemExit, match="logits give accuracy"):
        rp.run_pairs188(a, d)

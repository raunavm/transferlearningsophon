"""Ledger 38 E8: the bb/cc staging, the pooled-token jobs and the pooled probe's pair rows."""
import importlib.util
import pathlib
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_staging_keeps_exactly_the_pairs_rows_across_the_test_parts(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    S = _load("stage_bbcc_pairs", "experiments/EVAL/stage_bbcc_pairs.py")
    files = []
    for i, n in enumerate((5, 7, 4)):
        f = tmp_path / f"part{i}.parquet"
        start = sum((5, 7, 4)[:i])
        pq.write_table(pa.table({"jet_label": list(range(start, start + n))}), f)
        files.append(f)
    rows = np.array([1, 4, 5, 11, 15])
    out = tmp_path / "sub.parquet"
    assert S.subset(files, rows, out) == 5
    assert pq.read_table(out).column("jet_label").to_pylist() == [1, 4, 5, 11, 15]
    index = {"test/bb_vs_cc/signal": np.array([4, 1]), "test/bb_vs_cc/background": np.array([11])}
    assert S.wanted(index, "test").tolist() == [1, 4, 11]
    with pytest.raises(SystemExit):
        S.subset(files, np.array([3, 99]), tmp_path / "bad.parquet")


def test_the_pooled_jobs():
    B = _load("build_jc2bal_jobs", "scripts/build_jc2bal_jobs.py")
    name, text = B.pooled_spec("mtx-s9.99", 1, "48Gi")
    assert name == "jc2bal-pooled-x-raunav" and "completions: 17" in text and "parallelism: 1" in text
    assert "backoffLimitPerIndex: 1" in text and "--no-pooled" not in text and 'nvidia.com/gpu: "1"' in text
    assert all(f"MODEL={m};" in text for m in B.POOL_MODELS) and "MODEL=mtx-flavf" not in text
    for s in ("jc2bal train_N1000000", "jc2bal val", "jc2bal test", "jc2bal_bbcc train", "jc2bal_bbcc test"):
        assert f"extract {s} " in text
    name, text = B.pooledfit_spec("mtx-s9.99", 5, "24Gi")
    assert "pooled_probe.py --model ${MODEL}" in text and "nvidia.com/gpu" not in text and "backoffLimitPerIndex: 1" in text
    name, text = B.bbccstage_spec("mtx-s9.99")
    assert "stage_bbcc_pairs.py --bal /data/finetune/jc2_bal" in text and "nvidia.com/gpu" not in text


def test_the_pooled_probe_uses_the_pairs_rows_and_split(monkeypatch, tmp_path):
    P = _load("pooled_probe", "experiments/EVAL/pooled_probe.py")
    pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
    pb.set_grid("v5")
    probe = _load("probe", "experiments/EVAL/probe.py")
    r = np.random.default_rng(3)
    # original pair rows: train 0..799 (bb even, cc odd), test 1000..1599
    tr_sig, tr_bkg = np.arange(0, 800, 2), np.arange(1, 800, 2)
    te_sig, te_bkg = np.arange(1000, 1600, 2), np.arange(1001, 1600, 2)
    staged = {"train_rows": np.arange(0, 800), "test_rows": np.arange(1000, 1600)}
    np.savez(tmp_path / "pairs_bbcc_index.npz", **staged)
    monkeypatch.setattr(pb, "pair_index", lambda: {"train": {"bb_vs_cc": {"signal": tr_sig, "background": tr_bkg}},
                                                   "test": {"bb_vs_cc": {"signal": te_sig, "background": te_bkg}}})

    def split(rows):
        y = np.where(rows % 2 == 0, 0, 1)            # native labels: bb 0, cc 1
        x = r.normal(size=(rows.size, 128)).astype(np.float32)
        x[:, 0] += 8.0 * (y == 0)
        return x, y.astype(np.int64)
    data = {"train": split(staged["train_rows"]), "test": split(staged["test_rows"])}
    monkeypatch.setattr(P, "load_pooled", lambda pb_, d: data[d.parent.name])
    seen = {}
    save = lambda name, sc, clf, rec, rows, y, s=None, p=None: seen.update(rows=rows, y=y)  # noqa: E731
    cell = P.bbcc(pb, tmp_path, tmp_path, "m", probe, save)
    assert cell["auc"] == pytest.approx(1.0) and cell["n_test_signal"] == 300 and cell["n_test_background"] == 300
    assert seen["rows"].tolist() == np.concatenate([te_sig, te_bkg]).tolist() and seen["y"].sum() == 300


def test_the_fit_records_the_one_checkpoint_of_its_tokens(tmp_path):
    P = _load("pooled_probe", "experiments/EVAL/pooled_probe.py")
    with pytest.raises(SystemExit, match="0 checkpoints"):
        P.checkpoint(tmp_path)
    for split, sha in (("test", "a"), ("val", "a")):
        d = tmp_path / "jc2bal" / split / P.CKPT
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(f'{{"checkpoint_sha256": "{sha}"}}')
    assert P.checkpoint(tmp_path) == "a"
    (tmp_path / "jc2bal/val" / P.CKPT / "manifest.json").write_text('{"checkpoint_sha256": "b"}')
    with pytest.raises(SystemExit, match="2 checkpoints"):
        P.checkpoint(tmp_path)


def test_the_fit_records_the_accuracy_of_the_probabilities_it_keeps(tmp_path):
    """Two classes equal in float16 and not in float64: the bootstrap reads the float16 ones."""
    pp = _load("pooled_probe", "experiments/EVAL/pooled_probe.py")
    p = np.full((4, 3), 0.1)
    p[:, 1], p[:, 2] = 0.45, 0.45 + 1e-6                                  # largest: class 2; in float16 classes 1 and 2 tie
    p[3] = 0.1, 0.2, 0.7
    y = np.array([1, 2, 2, 2])
    lp = types.SimpleNamespace(fit=lambda *a: (types.SimpleNamespace(transform=lambda x: x), None, {}), full_proba=lambda *a: p,
                               native_metrics=lambda q, t, c: {"accuracy": float((q.argmax(1) == t).mean())})
    kept = {}
    pp.load_pooled = lambda *a: (np.zeros((4, 2)), y)
    cell = pp.jc2bal(types.SimpleNamespace(lp=lp, N_NATIVE=3), tmp_path, "m", lambda *a, p: kept.update(p=np.asarray(p, dtype=np.float16)))
    assert cell["accuracy"] == 0.75 and cell["accuracy_stored"] == 0.5 == (kept["p"].astype(np.float64).argmax(1) == y).mean()


def test_the_e8_post_job_bootstraps_the_gaps_and_checks_the_rows_against_the_class_token():
    BJ = _load("build_mlp_scores_jobs", "scripts/build_mlp_scores_jobs.py")
    text = BJ.e8post_spec("mtx-s9.99", "8Gi")
    assert "name: bs3-e8post-raunav" in text and "--headline-only" in text and "--diff r16q1-188=" in text
    assert f'-le {BJ.SMALL_LINE} ]' in text and BJ.SMALL_LINE == 90
    assert "--diff rand-188=" in text and "pairs_rej90.py --pair bb_vs_cc" in text
    assert "--model classtoken-mtx-l188-s1=" in text and text.count("fits_probs/mtx-") == 4 * 17


def test_recall_from_kept_scores_matches_the_accuracy():
    R = _load("mlp_recall", "experiments/STATS/mlp_recall.py")
    y = np.array([0, 0, 1, 1, 2] + list(range(3, 188)))
    p = np.zeros((y.size, 188))
    p[np.arange(y.size), y] = 1.0
    p[1] = 0.0
    p[1, 2] = 1.0                       # one class-0 jet called class 2
    rec, acc = R.recall(y, p)
    assert rec[0] == 0.5 and rec[1] == 1.0 and acc == pytest.approx((y.size - 1) / y.size)


def test_the_recall_jobs():
    BJ = _load("build_mlp_scores_jobs", "scripts/build_mlp_scores_jobs.py")
    text = BJ.mlprecall_spec("mtx-s9.99", "6Gi")
    assert "name: bs3-mlprecall-raunav" in text and "mlp_recall.py --out /data/results/eval/perclass_recall/mlp_jc2.json" in text
    assert '-le 90 ]' in text
    text = BJ.mlprecall_spec("mtx-s9.99", "6Gi", pooled=True)
    assert "--fit-key linear" in text and "pooled_jc2.json" in text

"""What every frozen-feature probe is fitted, selected and scored on, from a small extraction written to disk: the jets
given to the fit are the training file's (a pair's: its rows minus the held-out tenth), C is chosen on the validation
jets, the scaler is the training jets' only, and the stored test scores are the stored coefficients on each test jet's
own features."""
import importlib.util
import json
import pathlib
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parents[1]
M, CK = "m", "best70"


def _load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _split(d, y, seed, extra=(), sha="c0"):
    """One extracted split; features depend on the class, are offset and scaled per split, and no two rows are equal."""
    r = np.random.default_rng(seed)
    d.mkdir(parents=True)
    y = np.asarray(y)
    for k, name in enumerate(("features",) + tuple(extra)):
        x = r.normal(size=(y.size, 128)) + .3 * np.random.default_rng(99 + k).normal(size=(200, 128))[y]
        np.save(d / f"{name}.npy", (x * (1 + .1 * seed) + .1 * seed + 2).astype(np.float32))
    np.save(d / "label188.npy", y)
    np.save(d / "rows.npy", np.arange(y.size))
    (d / "manifest.json").write_text(json.dumps({"n_feature_rows": int(y.size), "n_stream": int(y.size), "checkpoint_sha256": sha}))


class Spy:
    """Records the arrays each fit received, then runs it."""
    def __init__(self, f):
        self.f, self.calls = f, []

    def __call__(self, *a, **k):
        self.calls.append([np.array(v) for v in a[:5] if isinstance(v, np.ndarray)])
        return self.f(*a, **k)


@pytest.fixture
def pb(tmp_path, monkeypatch):
    pb = _load("probe_bal", "experiments/EVAL/probe_bal.py")
    monkeypatch.setattr(pb, "NEW_ROOT", tmp_path)
    monkeypatch.setattr(pb, "OLD_ROOT", tmp_path)
    monkeypatch.setattr(pb, "BAL", tmp_path)
    load = pb.load
    monkeypatch.setattr(pb, "load", lambda model, ds, split, ckpt, root=None: load(model, ds, split, ckpt, tmp_path))
    pb.lp.C_GRID, pb.lp.SELECT_TOL = (.01, .1), 1e-6
    pb.lp.fit = Spy(pb.lp.fit)
    return pb


def x_of(root, ds, split, name="features"):
    return np.load(root / M / ds / split / CK / f"{name}.npy").astype(np.float32)


def y_of(root, ds, split):
    return np.load(root / M / ds / split / CK / "label188.npy")


def eq(a, b):
    return a.shape == b.shape and np.allclose(a, b)


def scores(z, x):
    """The stored probe on x: class probabilities, or the probability of the positive class."""
    s = (x.astype(np.float64) - z["scaler_mean"]) / z["scaler_scale"] @ z["coef"].T + z["intercept"]
    if s.shape[1] == 1:
        return 1 / (1 + np.exp(-s[:, 0]))
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def check_multi(z, call, root, ds, n, name="features", stride=1):
    xtr, xte, yte = x_of(root, ds, f"train_N{n}", name), x_of(root, ds, "test", name), y_of(root, ds, "test")
    for got, want in zip(call, (xtr, y_of(root, ds, f"train_N{n}"), x_of(root, ds, "val", name), y_of(root, ds, "val"))):
        assert eq(got, want)
    assert np.allclose(z["scaler_mean"], xtr.mean(0), atol=1e-5) and np.allclose(z["scaler_scale"], xtr.std(0), rtol=1e-4)
    assert np.array_equal(z["y"], yte[z["rows"]]) and np.array_equal(z["rows"], np.arange(0, yte.size, stride))
    want = scores(z, xte[z["rows"]])
    assert .4 < want.max(1).mean() < .97   # apart, not saturated
    assert np.allclose(z["p"][:, z["classes"]] if z["p"].ndim == 2 else z["p"], want, atol=2e-3)


def check_pair(z, call, xtr, tr, xte, te):
    """tr, te: (signal rows, background rows) in xtr, xte."""
    row = {v.tobytes(): i for i, v in enumerate(xtr)}
    fit, val = ([row[v.tobytes()] for v in call[k]] for k in (0, 2))
    assert sorted(fit + val) == sorted([*tr[0], *tr[1]]) and .02 < len(val) / len(fit + val) < .25
    assert np.array_equal(call[1], np.isin(fit, tr[0])) and np.array_equal(call[3], np.isin(val, tr[0]))
    assert np.allclose(z["scaler_mean"], xtr[fit].mean(0), atol=1e-5) and np.allclose(z["scaler_scale"], xtr[fit].std(0), rtol=1e-4)
    assert np.array_equal(z["rows"], np.concatenate(te)) and np.array_equal(z["y"], np.isin(z["rows"], te[0]))
    assert np.allclose(z["s"], scores(z, xte[z["rows"]]), atol=1e-4)
    assert z["s"][z["y"] == 1].mean() > z["s"][z["y"] == 0].mean() + .3


Y = lambda n, seed, classes: np.random.default_rng([7, seed]).choice(classes, n)  # noqa: E731
CL = [0, 1, 3, 9, 170, 187]          # two QCD classes, the background of the per-class rejections


def test_the_fit_standardizes_and_selects_as_stated(pb):
    """scikit-learn's own logistic regression at the chosen C gives the kept coefficients; a flat search takes the smallest C."""
    from sklearn.linear_model import LogisticRegression
    r = np.random.default_rng(0)
    y, yv = r.integers(0, 2, 300), r.integers(0, 2, 100)
    x, xv = r.normal(2, 3, (300, 128)) + .6 * y[:, None], r.normal(2, 3, (100, 128)) + .6 * yv[:, None]
    pb.lp.C_GRID = (.001, .01, 10.0)
    sc, clf, rec = pb.lp.fit(x, y, xv, yv, 2)
    assert np.allclose(sc.mean_, x.mean(0)) and np.allclose(sc.scale_, x.std(0))
    assert set(map(float, rec["search"])) == {.001, .01, 10.0} and pb.lp.SIGNAL_COLUMN == 1 and rec["C"] < 10
    want = LogisticRegression(C=rec["C"], tol=1e-10, max_iter=100_000).fit(sc.transform(x), y)
    assert np.allclose(clf.coef_, want.coef_, atol=1e-4) and np.allclose(clf.intercept_, want.intercept_, atol=1e-4)
    flat = {c: {"val_cross_entropy": v} for c, v in (("0.1", 1.0), ("1.0", .5 + 5e-7), ("10.0", .5), ("100.0", .5 + 1e-7))}
    assert pb.lp.select(flat, pb.lp.PLATEAU_TOL) == 1.0


def test_the_pairs_are_the_stated_classes(pb):
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    names = rp.native_names()
    got = {k: tuple({names[c] for c in side} for side in v) for k, v in rp.LP.native_pair_groups(names).items()}
    qcd = {n: n[len("label_QCD_"):] for n in names.values() if n.startswith("label_QCD_")}
    assert len(qcd) == 27
    light = {"label_QCD_light"}
    assert got == {"bc_vs_bq_cs": ({"label_X_bc"}, {"label_X_bq", "label_X_cs"}), "bb_vs_cc": ({"label_X_bb"}, {"label_X_cc"}),
                   "bbqq_vs_ccqq": ({"label_X_YY_bbqq"}, {"label_X_YY_ccqq"}), "qcd_bb_vs_cc": ({"label_QCD_bb"}, {"label_QCD_cc"}),
                   "qcd_b_vs_light": ({n for n, f in qcd.items() if "b" in f}, light),
                   "qcd_c_vs_light": ({n for n, f in qcd.items() if "c" in f and "b" not in f}, light)}
    assert pb.GLUON_PAIR == {"gg_vs_qq": (("label_X_gg",), ("label_X_qq",))}


def test_the_rejection_is_interpolated_between_roc_vertices():
    """All signal and a tenth of 100 background jets share one score: half the signal goes with a twentieth of the background."""
    y, s = np.r_[np.ones(10, int), np.zeros(100, int)], np.r_[np.ones(20), np.zeros(90)]
    assert _probe().rejection_at(y, s, .5)[:2] == pytest.approx((20.0, .05))


def test_features_out_of_stream_order_are_refused(pb, tmp_path):
    d = tmp_path / M / "top" / "val" / CK
    _split(d, np.arange(50) % 2, 0)
    np.save(d / "rows.npy", np.roll(np.arange(50), 1))
    with pytest.raises(SystemExit, match="in order"):
        pb.lp.load_split(d)


def test_188_classes(pb, tmp_path):
    for split, n, s in (("train_N200", 200, 0), ("train_N400", 400, 1), ("val", 150, 2), ("test", 180, 3)):
        _split(tmp_path / M / "jc2bal" / split / CK, Y(n, s, CL), s)
    save = pb.lp.saver(tmp_path / "p", M, CK)
    cells = pb.jc2bal_cells(M, CK, save, root=tmp_path)
    assert list(cells) == ["200", "400"]
    for n, call in zip((200, 400), pb.lp.fit.calls):
        z = np.load(tmp_path / "p" / M / CK / f"jc2bal_N{n}.npz")
        check_multi(z, call, tmp_path, "jc2bal", n)
        p = scores(z, x_of(tmp_path, "jc2bal", "test"))
        assert cells[str(n)]["accuracy"] == pytest.approx((z["classes"][p.argmax(1)] == y_of(tmp_path, "jc2bal", "test")).mean())


def _pairs(tmp_path, ds="jc2bal_pairs", extra=()):
    idx = {}
    for split, s in (("train", 0), ("test", 1)):
        y = np.random.default_rng(s).permutation(np.repeat([0, 1, 5], 150))
        _split(tmp_path / M / ds / split / CK, y, s, extra)
        idx[f"{split}/bb_vs_cc/signal"], idx[f"{split}/bb_vs_cc/background"] = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    np.savez(tmp_path / "pairs_index.npz", **idx)
    return idx


def _probe():
    return _load("probe", "experiments/EVAL/probe.py")


def _sides(idx):
    return [(idx[f"{s}/bb_vs_cc/signal"], idx[f"{s}/bb_vs_cc/background"]) for s in ("train", "test")]


def test_pairs(pb, tmp_path):
    tr, te = _sides(_pairs(tmp_path))
    pb.pair_cells(M, CK, _probe(), pb.lp.saver(tmp_path / "p", M, CK))
    check_pair(np.load(tmp_path / "p" / M / CK / "jc2bal_pairs_bb_vs_cc.npz"), pb.lp.fit.calls[0],
               x_of(tmp_path, "jc2bal_pairs", "train"), tr, x_of(tmp_path, "jc2bal_pairs", "test"), te)


def test_the_gluon_pair_trains_without_its_validation_jets(pb, tmp_path):
    for split, n, s in (("train_N1000000", 600, 0), ("test", 400, 1)):
        _split(tmp_path / M / "jc2bal" / split / CK, Y(n, s, CL), s)
    pb.sibling_pair_cells(M, CK, _probe(), pb.lp.saver(tmp_path / "p", M, CK), {3: "label_X_qq", 9: "label_X_gg", 0: "label_X_bb"},
                          pairs={"gg_vs_qq": (("label_X_gg",), ("label_X_qq",))})
    side = lambda s: tuple(np.flatnonzero(y_of(tmp_path, "jc2bal", s) == c) for c in (9, 3))  # noqa: E731
    check_pair(np.load(tmp_path / "p" / M / CK / "jc2bal_pairs_gg_vs_qq.npz"), pb.lp.fit.calls[0],
               x_of(tmp_path, "jc2bal", "train_N1000000"), side("train_N1000000"), x_of(tmp_path, "jc2bal", "test"), side("test"))


def test_the_mean_token_probes(pb, tmp_path, monkeypatch):
    """pooled_probe.main: both fits on pooled.npy with the v5 grid; features.npy holds other numbers."""
    pp = _load("pooled_probe", "experiments/EVAL/pooled_probe.py")
    load = pp._load
    monkeypatch.setattr(pp, "_load", lambda name, rel: pb if name == "probe_bal" else load(name, rel))
    for split, n, s in (("train_N1000000", 400, 0), ("val", 150, 1), ("test", 180, 2)):
        _split(tmp_path / M / "jc2bal" / split / CK, Y(n, s, CL), s, ("pooled",))
    # bb/cc: the staged file holds only the pair's rows (1, 3, 5, ...), so its positions differ from the pair file's rows
    idx, staged = {}, {}
    for split, s in (("train", 0), ("test", 1)):
        y = np.random.default_rng(s).permutation(np.repeat([0, 1], 150))
        _split(tmp_path / M / "jc2bal_bbcc" / split / CK, y, s + 3, ("pooled",))
        staged[f"{split}_rows"] = np.arange(300) * 2 + 1
        idx[f"{split}/bb_vs_cc/signal"], idx[f"{split}/bb_vs_cc/background"] = (staged[f"{split}_rows"][y == c] for c in (0, 1))
    np.savez(tmp_path / "pairs_index.npz", **idx)
    np.savez(tmp_path / "pairs_bbcc_index.npz", **staged)
    assert pp.main(["--model", M, "--root", str(tmp_path), "--bal", str(tmp_path), "--out", str(tmp_path / "f"), "--probs-out", str(tmp_path / "p")]) == 0
    assert pb.lp.C_GRID == pb.lp.C_GRID_V5 and pb.lp.SELECT_TOL == pb.lp.PLATEAU_TOL
    check_multi(np.load(tmp_path / "p" / M / CK / "jc2bal_N1000000.npz"), pb.lp.fit.calls[0], tmp_path, "jc2bal", 1000000, "pooled")
    full = {}
    for split in ("train", "test"):
        full[split] = np.random.default_rng(5).normal(size=(601, 128)).astype(np.float32)
        full[split][staged[f"{split}_rows"]] = x_of(tmp_path, "jc2bal_bbcc", split, "pooled")
    tr, te = _sides(idx)
    check_pair(np.load(tmp_path / "p" / M / CK / "jc2bal_pairs_bb_vs_cc.npz"), pb.lp.fit.calls[1], full["train"], tr, full["test"], te)


def test_jetclass(pb, tmp_path):
    for split, n, s in (("train_N100", 100, 0), ("train_N500", 500, 1), ("val", 200, 2), ("test", 240, 3)):
        _split(tmp_path / M / "jc1" / split / CK, np.arange(n) % 10, s)
    helpers = (_load("eval_arm", "experiments/EVAL/eval_arm.py"), _probe(), {}, {})
    pb.lp.probe_cells(tmp_path / M, CK, ["jc1"], helpers, pb.lp.saver(tmp_path / "p", M, CK))
    check_multi(np.load(tmp_path / "p" / M / CK / "jc1_N500.npz"), pb.lp.fit.calls[1], tmp_path, "jc1", 500, stride=pb.lp.AUC_STRIDE)
    (tmp_path / M / "jc1" / "test" / CK / "manifest.json").write_text(json.dumps(
        {"n_feature_rows": 240, "n_stream": 240, "checkpoint_sha256": "another"}))
    with pytest.raises(SystemExit, match="different"):
        pb.lp.probe_cells(tmp_path / M, CK, ["jc1"], helpers, None)


def test_the_size_scan(pb, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ps = _load("probe_scaling", "experiments/EVAL/probe_scaling.py")
    fit = ps.lp.fit = Spy(ps.lp.fit)
    ps.lp.C_GRID = (.1,)
    monkeypatch.setattr(ps, "SIZES", (100, 400))
    monkeypatch.setattr(ps, "split_dir", lambda model, task, split, ckpt: tmp_path / model / task / split / ckpt)
    monkeypatch.setattr(ps.pb, "BAL", tmp_path)
    ids = np.random.default_rng(3).permutation(400) + 1000           # the subset is not the first rows of the largest set
    sub = np.random.default_rng(4).choice(400, 100, replace=False)
    pq.write_table(pa.table({"jc2bal_src": ids}), tmp_path / "train_N400_s1.parquet")
    pq.write_table(pa.table({"jc2bal_src": ids[sub]}), tmp_path / "train_N100_s1.parquet")
    for task, k in (("jc2bal", 5), ("jc1", 10)):
        for split, n, s in (("train_N400", 400, 0), ("val", 150, 1), ("test", 180, 2)):
            _split(tmp_path / M / task / split / CK, np.arange(n) % k, s)
        ps.task_cells(M, task, CK, {"400": {"accuracy": 0, "C": 1, "converged": True}})
        rows, call = sub if task == "jc2bal" else np.arange(100), fit.calls[-1]
        assert eq(call[0], x_of(tmp_path, task, "train_N400")[rows]) and np.array_equal(call[1], y_of(tmp_path, task, "train_N400")[rows])
        assert eq(call[2], x_of(tmp_path, task, "val")) and np.array_equal(call[3], y_of(tmp_path, task, "val"))
    (tmp_path / M / "jc1" / "test" / CK / "manifest.json").write_text(json.dumps(
        {"n_feature_rows": 180, "n_stream": 180, "checkpoint_sha256": "another"}))
    with pytest.raises(SystemExit, match="different checkpoint"):
        ps.task_cells(M, "jc1", CK, {"400": {"accuracy": 0, "C": 1, "converged": True}})


def test_the_mlp_probe_gets_the_same_jets(pb, tmp_path):
    for split, n, s in (("train_N200", 200, 0), ("train_N400", 400, 1), ("val", 150, 2), ("test", 180, 3)):
        _split(tmp_path / M / "jc2bal" / split / CK, Y(n, s, CL), s)
    tr, te = _sides(_pairs(tmp_path))
    real, calls = _probe(), []

    def fit_mlp(xtr, ytr, xva, yva, xte, n_classes=2):
        calls.append((xtr, ytr, xva, yva, xte))
        s = np.random.default_rng(0).normal(size=len(xte)) if n_classes == 2 else np.full((len(xte), n_classes), 1 / n_classes)
        if n_classes == 2:
            s[:] = np.where(np.arange(len(xte)) < te[0].size, .3, -.3)       # signal first: a small positive logit difference
        return s, {"all_converged": True, "seeds": [{"epochs_run": 1}]}
    cells = pb.mlp_cells(M, CK, types.SimpleNamespace(**{**vars(real), "fit_mlp": fit_mlp}), ["jc2bal"])
    for got, (split, y) in zip(calls[0][:4], (("train_N400", 0), ("train_N400", 1), ("val", 0), ("val", 1))):
        assert eq(got, (y_of if y else x_of)(tmp_path, "jc2bal", split))
    assert eq(calls[0][4], x_of(tmp_path, "jc2bal", "test"))
    xtr, row = x_of(tmp_path, "jc2bal_pairs", "train"), {}
    row = {v.tobytes(): i for i, v in enumerate(xtr)}
    fit, val = ([row[v.tobytes()] for v in calls[1][k]] for k in (0, 2))
    assert sorted(fit + val) == sorted([*tr[0], *tr[1]]) and 0 < len(val) < len(fit) / 4
    assert np.array_equal(calls[1][1], np.isin(fit, tr[0])) and np.array_equal(calls[1][3], np.isin(val, tr[0]))
    assert eq(calls[1][4], x_of(tmp_path, "jc2bal_pairs", "test")[np.concatenate(te)])
    assert cells["pair_bb_vs_cc"]["auc"] == 1 and cells["pair_bb_vs_cc"]["accuracy"] == 1


def test_the_mlp_itself(monkeypatch):
    """Scaler on the training jets; the epoch with the best validation AUC restored, dropout off; the mean over the seeds."""
    import sklearn.preprocessing
    from sklearn.metrics import roc_auc_score
    probe, seen, real = _probe(), [], sklearn.preprocessing.StandardScaler

    class Scaler(real):
        def fit(self, x, *a, **k):
            seen.append(np.array(x))
            return super().fit(x, *a, **k)
    monkeypatch.setattr(sklearn.preprocessing, "StandardScaler", Scaler)
    monkeypatch.setitem(probe.MLP_SCHEDULE, "max_epochs", 6)
    r = np.random.default_rng(0)
    y, yv = r.integers(0, 2, 400), r.integers(0, 2, 300)
    x, xv = r.normal(1, 2, (400, 20)) + y[:, None], r.normal(4, 1, (300, 20)) - .3 * yv[:, None]     # validation gets worse with training
    s1, m1 = probe.fit_mlp(x, y, xv, yv, xv, seeds=(1,))
    assert len(seen) == 1 and eq(seen[0], x)
    m = m1["seeds"][0]
    assert m["best_epoch"] < m["epochs_run"] and roc_auc_score(yv, s1) == pytest.approx(m["val_auc"], abs=1e-9)
    s2, m2 = probe.fit_mlp(x, y, xv, yv, xv, seeds=(2,))
    assert m2["seeds"][0]["val_auc_curve"] != m["val_auc_curve"]
    assert np.allclose(probe.fit_mlp(x, y, xv, yv, xv, seeds=(1, 2))[0], (s1 + s2) / 2, atol=1e-5)


@pytest.fixture
def rp(tmp_path, monkeypatch):
    rp = _load("roc_points", "experiments/FT/roc_points.py")
    for k in ("PROBE_BAL", "POOL_BAL", "ATTN_ROOT"):
        monkeypatch.setattr(rp, k, tmp_path)
    return rp


def test_the_efficiency_at_one_percent_background(rp, tmp_path):
    y = np.r_[np.ones(10, int), np.zeros(1000, int)]
    d = np.r_[[3.] * 2, [2.] * 4, [0.] * 4, [2.] * 20, [0.] * 980]            # 20% of the signal at no background, 60% at 2%
    assert rp.curve(y, d, ["a"], ["b"], "d", None, pathlib.Path(__file__))["eps_s_at_eps_b_0.01"] == pytest.approx(.4)
    names = {v: k for k, v in rp.native_names().items()}
    r = np.random.default_rng(0)
    y = np.repeat([names["label_X_bb"], names["label_X_cc"], *range(188)], 20 + 180 * (np.arange(190) < 2))
    z = r.normal(size=(y.size, 188)) + 4 * np.eye(188)[y]
    c = rp.pair188_curves(z, y, None, pathlib.Path(__file__))["bb_vs_cc"]
    assert c["signal"] == ["label_X_bb"] and c["background"] == ["label_X_cc"] and c["auc"] > .99 and c["eps_s_at_eps_b_0.01"] > .8


@pytest.mark.parametrize("pooled", (False, True))
def test_the_recomputed_probe_logits(rp, tmp_path, pooled):
    n, name = 300, "pooled" if pooled else "features"
    y = Y(n, 0, CL)
    _split(tmp_path / M / "jc2bal" / "test" / CK, y, 1, ("pooled",))
    r, x = np.random.default_rng(1), x_of(tmp_path, "jc2bal", "test", name).astype(np.float64)
    z = dict(coef=r.normal(size=(6, 128)), intercept=r.normal(size=6), classes=np.array(CL), scaler_mean=r.normal(3, 1, 128),
             scaler_scale=r.uniform(1, 2, 128), rows=np.arange(n), y=y)
    d = tmp_path / ("fits_probs" if pooled else "fits_v5_probs") / M / CK
    d.mkdir(parents=True)
    np.savez(d / "jc2bal_N1000000.npz", **z)
    want = np.full((n, 188), -np.inf)
    want[:, CL] = (x - z["scaler_mean"]) / z["scaler_scale"] @ z["coef"].T + z["intercept"]
    fit = tmp_path / ("fits" if pooled else "fits_v5")
    fit.mkdir()

    def store(acc):
        (fit / f"{M}.json").write_text(json.dumps({"cells": {CK: {"jc2bal": {"1000000": {"accuracy": acc}}}}}))
    acc = float((want.argmax(1) == y).mean())
    store(acc)
    got, gy, _ = rp.probe_logits188(M, CK, pooled)
    assert np.allclose(got[:, CL], want[:, CL], atol=1e-4) and np.isneginf(np.delete(got, CL, 1)).all() and np.array_equal(gy, y)
    store(acc + 1 / n)
    with pytest.raises(SystemExit, match="accuracy"):
        rp.probe_logits188(M, CK, pooled)


def test_stored_attentive_logits_must_give_the_recorded_accuracy(rp, tmp_path):
    import hashlib
    y = Y(200, 0, CL)
    z = np.random.default_rng(0).normal(size=(200, 188)) + 2 * np.eye(188)[y]
    (tmp_path / M).mkdir()
    np.savez(tmp_path / M / "test_logits.npz", rows=np.arange(200), y=y.astype(np.int16), logits=np.roll(z, 1, 0).astype(np.float16))
    (tmp_path / M / "metrics.json").write_text(json.dumps({"n_test": 200, "test_accuracy": float((z.argmax(1) == y).mean()),
                                                           "test_label188_sha256": hashlib.sha256(y.astype(np.int16).tobytes()).hexdigest()}))
    with pytest.raises(SystemExit, match="accuracy"):
        rp.attn_logits188(M)


def test_rej90_is_read_at_ninety_percent_of_the_signal(tmp_path):
    """All signal tied with a tenth of the background: 90% of the signal goes with 9% of the background."""
    r9 = _load("pairs_rej90", "experiments/EVAL/pairs_rej90.py")
    np.savez(tmp_path / "f.npz", y=np.r_[np.ones(10), np.zeros(100)], s=np.r_[np.ones(20), np.zeros(90)], rows=np.arange(110))
    assert r9.one(r9._pb(), tmp_path / "f.npz")["rej90"] == pytest.approx(1 / .09)

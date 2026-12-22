"""experiments/XBS/fit_xbx.py: the resonance probe is fitted on the training pair, C chosen on its validation jets, and
the efficiency read off the jets whose own soft-drop mass is inside the window, with the training jets' scaler."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parents[1]
W = (150.0, 230.0)


def _split(d, y, seed, offset=0.0):
    """Features whose signal strength depends on the jet's own mass, so that a mass of another jet moves the efficiency."""
    r = np.random.default_rng(seed)
    msd = r.uniform(50, 300, y.size)
    x = r.normal(size=(y.size, 128)) + offset
    x[:, 0] += y * np.where((msd > W[0]) & (msd < W[1]), 3.0, .5) + .8 * (y == 0) * ((msd > W[0]) & (msd < W[1]))
    x[:, 1:9] += .4 * y[:, None]
    d.mkdir(parents=True)
    np.save(d / "features.npy", x.astype(np.float32))
    np.save(d / "pooled.npy", -x.astype(np.float32))
    np.save(d / "label188.npy", y.astype(np.int16))
    np.save(d / "rows.npy", np.arange(y.size))
    np.savez(d / "observers.npz", jet_sdmass=msd, jet_pt=r.uniform(150, 230, y.size))
    (d / "manifest.json").write_text(json.dumps({"n_feature_rows": int(y.size), "n_stream": int(y.size), "checkpoint_sha256": "c"}))


@pytest.fixture
def run(tmp_path):
    s = importlib.util.spec_from_file_location("fit_xbx_p", ROOT / "experiments/XBS/fit_xbx.py")
    F = importlib.util.module_from_spec(s)
    s.loader.exec_module(F)
    F.LP.C_GRID_V5 = (1e-3, 1e-1)
    F.LP.MAX_ITER = 500
    r = np.random.default_rng(1)
    for i, (part, y, off) in enumerate((("xbb_jc2/train", r.permutation(np.repeat([0, 1], 1500)), 0), ("xbb_jc2/val", r.permutation(np.repeat([0, 1], 400)), 0),
                                        ("xbb_jc2/eval", np.ones(4000, int), 0.3), ("qcd/eval", np.zeros(20000, int), 0.3))):
        _split(tmp_path / "m" / part / "best70", y, i, off)
    calls, fit = [], F.LP.fit

    def spy(*a):
        out = fit(*a)
        calls.append((a, out))
        return out
    F.LP.fit = spy
    return F, tmp_path, calls


@pytest.mark.parametrize("readout,name", (("class", "features"), ("pooled", "pooled")))
def test_the_fit_and_the_working_point(run, readout, name):
    F, root, calls = run
    assert F.main(["model", "--root", str(root), "--model", "m", "--signals", "xbb_jc2", "--checkpoint", "best70", "--window", "150", "230",
                   "--mx", "200", "--linear-only", "--grid", "v5", "--readout", readout, "--out", str(root / "out")]) == 0
    get = lambda part, f=name: np.load(root / "m" / part / "best70" / f"{f}.npy")  # noqa: E731
    msd = lambda part: np.load(root / "m" / part / "best70/observers.npz")["jet_sdmass"]  # noqa: E731
    (xtr, ytr, xva, yva, k), (sc, clf, rec) = calls[0]
    assert k == 2 and np.array_equal(xtr, get("xbb_jc2/train")) and np.array_equal(ytr, get("xbb_jc2/train", "label188"))
    assert np.array_equal(xva, get("xbb_jc2/val")) and np.array_equal(yva, get("xbb_jc2/val", "label188"))
    doc = json.loads((root / "out/m.json").read_text())
    assert doc["selection_tol"] == F.LP.PLATEAU_TOL and list(map(float, doc["signals"]["xbb_jc2"]["linear"]["search"])) == [1e-3, 1e-1]
    mu, sd = xtr.astype(float).mean(0), xtr.astype(float).std(0)
    s, b = (((get(p) - mu) / sd @ clf.coef_[0])[(msd(p) > 150) & (msd(p) < 230)] for p in ("xbb_jc2/eval", "qcd/eval"))
    got = doc["signals"]["xbb_jc2"]["linear"]
    assert (got["n_s"], got["n_b"], got["eps_b_star"]) == (s.size, b.size, .01)
    cut = np.sort(b)[::-1][round(.01 * b.size) - 1]
    assert .1 < got["eps_s_at_star"] < .95 and got["eps_s_at_star"] == pytest.approx((s >= cut).mean(), abs=.005)


def test_an_unbalanced_training_pair_is_refused(run):
    F, root, _ = run
    d = root / "m/xbb_jc2/train/best70"
    y = np.load(d / "label188.npy")
    y[np.flatnonzero(y)[0]] = 0
    np.save(d / "label188.npy", y)
    with pytest.raises(SystemExit, match="not balanced"):
        F.fit_signal(root / "m", "xbb_jc2", "best70", W, (), True)


def test_one_percent_of_the_background_is_one_percent():
    """950 distinct background scores, 1% of them 9.5 jets: the cut is the tenth highest, itself included."""
    s = importlib.util.spec_from_file_location("xbx_p", ROOT / "experiments/XBS/xbx.py")
    X = importlib.util.module_from_spec(s)
    s.loader.exec_module(X)
    e = X.endpoints(np.arange(0, 950, 4) + .5, np.random.default_rng(0).permutation(950).astype(float))
    assert (e["eps_b_star"], e["n_b_pass_at_star"], e["eps_b_at_star"]) == (.01, 10, pytest.approx(10 / 950))
    assert e["eps_s_at_star"] == pytest.approx(3 / 238)          # 940.5, 944.5 and 948.5

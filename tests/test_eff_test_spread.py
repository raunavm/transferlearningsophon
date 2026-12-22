"""experiments/EVAL/eff_test_spread.py: the resampled signal efficiency at 1% background efficiency."""
import importlib.util
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eff_test_spread", REPO / "experiments/EVAL/eff_test_spread.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def sample(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    sig = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    d = np.round(np.r_[rng.normal(2, 1, n), rng.normal(0, 1, n)], 2)          # rounded: ties
    return sig, d


def test_the_efficiency_of_a_resample_is_that_of_the_repeated_jets():
    from sklearn.metrics import roc_curve
    sig, d = sample()
    w = np.vstack([np.ones((1, d.size), int), E.draws(sig.astype(int), 5, 3)])
    got = E.eff(sig, d, w)
    for r, g in zip(w, got):
        i = np.repeat(np.arange(d.size), r)
        fpr, tpr, _ = roc_curve(sig[i], d[i], drop_intermediate=False)
        assert abs(g - 100 * np.interp(0.01, fpr, tpr)) < 1e-9


def test_a_resample_keeps_each_class_size():
    y = np.repeat([3, 5, 9], [100, 40, 7])
    w = E.draws(y, 20, 0)
    for c, n in ((3, 100), (5, 40), (9, 7)):
        assert (w[:, y == c].sum(1) == n).all()


def test_the_spread_of_a_difference_uses_the_same_resamples():
    rng = np.random.default_rng(0)
    common = np.r_[0.0, rng.normal(0, 1, 5000)]
    e = {a: 90 + k + common for k, a in enumerate(E.SETS)}
    s = E.summary(e)
    assert abs(s["sets"]["L188"]["sd_test"] - 1) < 0.05
    assert s["differences"]["L188-R16_Q1"]["sd_test"] < 1e-9 and abs(s["differences"]["L188-R16_Q1"]["mean"] + 3) < 1e-9

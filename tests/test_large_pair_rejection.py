"""The rejection of the large pair samples: a hand-countable case, the weighted threshold, and the refusals."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("large_pair_rejection", ROOT / "experiments/EVAL/large_pair_rejection.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_counts_by_hand():
    sig, bkg = np.arange(10.0), np.array([0.5, 1.0, 2.0, 8.0])
    assert R.passing(sig, bkg, 0.9) == 3                      # nine of ten signal jets pass at 1.0, and so do 1, 2 and 8
    assert R.passing(sig, bkg, 0.9, np.ones(10), np.ones(4)) == 3
    assert R.passing(sig, bkg, 0.9, np.ones(10), np.array([1, 0, 2, 1.0])) == 3
    assert R.passing(sig, bkg, 0.5, np.ones(10), np.ones(4)) == R.passing(sig, bkg, 0.5) == 1


def write(tmp, shift=0.0, drop=None):
    rng = np.random.default_rng(0)
    side = np.r_[np.ones(2000), np.zeros(20000)].astype(np.int8)
    for name, runs in R.SETS.items():
        for m in runs:
            for kind, keys in (("frozen", ("linear", "attentive")), ("ft", ("fine-tuned",))):
                sep = 3.0 if name == "188" else 2.0
                s = {k: (rng.normal(size=side.size) + sep * side).astype(np.float32) for k in keys}
                row = np.arange(side.size) + (1 if (kind, m) == drop else 0)
                np.savez(tmp / f"{kind}__{m}__bb_vs_cc.npz", row=row, side=side, **s)


def test_against_the_normal_distribution(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPS", 40)
    write(tmp_path)
    assert R.main(["--scores", str(tmp_path), "--out", str(tmp_path / "o.json"), "--pair", "bb_vs_cc"]) == 0
    d = json.loads((tmp_path / "o.json").read_text())["bb_vs_cc"]
    # one-sided tail beyond 3 - 1.2816 and 2 - 1.2816: 0.04286 and 0.23627
    for r in R.READOUTS:
        x = d[r]["0.9"]
        assert x["sets"]["188"]["mean"] == pytest.approx(1 / 0.04286, rel=0.05)
        assert x["sets"]["17"]["mean"] == pytest.approx(1 / 0.23627, rel=0.05)
        assert x["ratios"]["188/17"]["ratio"] == pytest.approx(0.23627 / 0.04286, rel=0.07)
        assert 0 < x["ratios"]["188/17"]["test"] < 0.6
    assert "scratch" in d["fine-tuned"]["0.9"]["sets"] and "scratch" not in d["linear"]["0.9"]["sets"]


def test_other_jets_stop_it(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPS", 2)
    write(tmp_path, drop=("ft", "mtx-r16q1-s2"))
    with pytest.raises(SystemExit, match="other jets"):
        R.main(["--scores", str(tmp_path), "--out", str(tmp_path / "o.json"), "--pair", "bb_vs_cc"])


def test_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPS", 5)
    rng = np.random.default_rng(1)
    side = np.r_[np.ones(500), np.zeros(5000)].astype(np.int8)
    for n in R.SIZES:
        for k in ("188", "43", "17"):
            for m in R.SETS[k]:
                np.savez(tmp_path / f"ft__{m}_N{n}__bb_vs_cc.npz", row=np.arange(side.size), side=side,
                         **{"fine-tuned": (rng.normal(size=side.size) + (2 if k == "188" else 1) * side).astype(np.float32)})
    assert R.main(["--scores", str(tmp_path), "--out", str(tmp_path / "o.json"), "--pair", "bb_vs_cc", "--sizes"]) == 0
    d = json.loads((tmp_path / "o.json").read_text())["bb_vs_cc"]
    assert list(d) == ["fine-tuned"] and set(d["fine-tuned"]["0.9"]["ratios"]) == {
        f"{p}_N{n}/17_N{n}" for n in R.SIZES for p in ("188", "43")}
    assert d["fine-tuned"]["0.9"]["ratios"]["188_N10000/17_N10000"]["ratio"] > 1.5


def test_the_untrained_and_flavor_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPS", 5)
    write(tmp_path)
    rng, side = np.random.default_rng(2), np.r_[np.ones(2000), np.zeros(20000)].astype(np.int8)
    for name, runs in R.MORE.items():
        for m in runs:
            for kind, keys in (("frozen", ("linear", "attentive")), ("ft", ("fine-tuned",))):
                if R.ONLY.get(name, kind) == kind:
                    np.savez(tmp_path / f"{kind}__{m}__bb_vs_cc.npz", row=np.arange(side.size), side=side,
                             **{k: (rng.normal(size=side.size) + side).astype(np.float32) for k in keys})
    args = ["--scores", str(tmp_path), "--pair", "bb_vs_cc"]
    assert R.main(args + ["--out", str(tmp_path / "a.json")]) == 0
    assert R.main(args + ["--out", str(tmp_path / "b.json"), "--more"]) == 0
    a, b = (json.loads((tmp_path / f).read_text())["bb_vs_cc"] for f in ("a.json", "b.json"))
    for r in R.READOUTS:
        x = b[r]["0.9"]["sets"]
        assert {k: x[k] for k in a[r]["0.9"]["sets"]} == a[r]["0.9"]["sets"]      # the first sets are unchanged
        q = b[r]["0.9"]["ratios"]
        assert ("17/scratch" in q) == (r == "fine-tuned") and ("17/untrained" in q) == (r != "fine-tuned") and "43/random" in q
        assert x["flavf1"]["runs"] == 2 and ("untrained" in x) == (r != "fine-tuned") and ("scratch" in x) == (r == "fine-tuned")


def test_curves_agree_with_the_rejection(tmp_path):
    s = importlib.util.spec_from_file_location("large_pair_curves", ROOT / "experiments/EVAL/large_pair_curves.py")
    C = importlib.util.module_from_spec(s)
    s.loader.exec_module(C)
    rng, side = np.random.default_rng(3), np.r_[np.ones(4000), np.zeros(40000)].astype(np.int8)
    for kind, keys in (("frozen", ("linear", "attentive")), ("ft", ("fine-tuned",))):
        for pair in C.PAIRS:
            np.savez(tmp_path / f"{kind}__mtx-l188-s1__{pair}.npz", row=np.arange(side.size), side=side,
                     **{k: (rng.normal(size=side.size) + 3 * side).astype(np.float32) for k in keys})
        (tmp_path / f"{kind}__mtx-l188-s1.json").write_text(json.dumps({"checkpoint": "x"}))
    assert C.main(["--scores", str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    for r, (fam, kind) in C.FAMILIES.items():
        c = json.loads((tmp_path / "o" / fam / "mtx-l188-s1.json").read_text())
        i = int(np.argmin(np.abs(np.array(c["eps_grid"]) - 0.9)))
        assert c["eps_grid"][i] == pytest.approx(0.9)
        with np.load(tmp_path / f"{kind}__mtx-l188-s1__bb_vs_cc.npz") as z:
            n = R.passing(z[r][side == 1], z[r][side == 0], 0.9)
        assert c["curves"]["bb_vs_cc"]["rejection"][i] == pytest.approx(40000 / n, rel=0.03)
        assert (tmp_path / "o" / fam / "DONE").exists()

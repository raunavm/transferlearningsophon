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


def write_more(tmp, sets, sep=1.0):
    rng, side = np.random.default_rng(2), np.r_[np.ones(2000), np.zeros(20000)].astype(np.int8)
    for name, runs in sets.items():
        for m in runs:
            for kind, keys in (("frozen", ("linear", "attentive")), ("ft", ("fine-tuned",))):
                keys = [k for k in keys if k in R.ONLY.get(name, R.READOUTS)]
                if keys:
                    np.savez(tmp / f"{kind}__{m}__bb_vs_cc.npz", row=np.arange(side.size), side=side,
                             **{k: (rng.normal(size=side.size) + sep * side).astype(np.float32) for k in keys})


def test_the_untrained_and_flavor_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPS", 5)
    write(tmp_path)
    write_more(tmp_path, R.MORE)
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


def test_the_self_supervised_runs(tmp_path, monkeypatch):
    """--ssl adds the set in the two readouts it has, between the 17- and the 188-class sets here, and leaves the other sets
    as they were; a difference has the test term of the shared replicas; a missing run or one on other jets stops it."""
    monkeypatch.setattr(R, "REPS", 60)
    write(tmp_path)
    write_more(tmp_path, R.SSL, sep=2.5)
    args = ["--scores", str(tmp_path), "--pair", "bb_vs_cc"]
    assert R.main(args + ["--out", str(tmp_path / "a.json")]) == 0
    assert R.main(args + ["--out", str(tmp_path / "b.json"), "--ssl"]) == 0
    a, b = (json.loads((tmp_path / f).read_text())["bb_vs_cc"] for f in ("a.json", "b.json"))
    assert "ssl" not in b["linear"]["0.9"]["sets"] and not [q for q in b["linear"]["0.9"]["ratios"] if "ssl" in q]
    for r in ("attentive", "fine-tuned"):
        x, q = b[r]["0.9"]["sets"], b[r]["0.9"]["ratios"]
        assert {k: x[k] for k in a[r]["0.9"]["sets"]} == a[r]["0.9"]["sets"] and x["ssl"]["runs"] == 3
        assert q["ssl/17"]["ratio"] > 1.5 and q["188/ssl"]["ratio"] > 1.5
        assert q["ssl/17"]["difference"] == pytest.approx(x["ssl"]["mean"] - x["17"]["mean"])
        assert q["188/ssl"]["difference"] == pytest.approx(x["188"]["mean"] - x["ssl"]["mean"])
        assert 0 < q["188/ssl"]["test_difference"] < 2 * np.hypot(x["188"]["test"], x["ssl"]["test"])
    same = {"mean": 10.0, "sd": 1.0, "runs": 3, "_rep": np.array([9.0, 10.0, 11.5])}
    assert R.ratio(same, same)["test_difference"] == 0      # a set against itself: the jets in common cancel
    f = tmp_path / "ft__mtx-mpmcfm-s2__bb_vs_cc.npz"
    with np.load(f) as z:
        doc = dict(z)
    np.savez(f, **{**doc, "row": doc["row"] + 1})
    with pytest.raises(SystemExit, match="other jets"):
        R.main(args + ["--out", str(tmp_path / "c.json"), "--ssl"])
    f.unlink()
    with pytest.raises(FileNotFoundError):
        R.main(args + ["--out", str(tmp_path / "c.json"), "--ssl"])
    assert not (tmp_path / "c.json").exists()


def test_the_scores_of_the_self_supervised_runs(tmp_path, monkeypatch):
    """--group ssl: the attentive probe alone on the frozen network, of the checkpoint it was trained on; the fine-tuned
    networks of the paper's table, refused until the rate is settled."""
    torch = pytest.importorskip("torch")
    s = importlib.util.spec_from_file_location("large_pair_scores", ROOT / "experiments/EVAL/large_pair_scores.py")
    S = importlib.util.module_from_spec(s)
    s.loader.exec_module(S)
    runs = [ln.strip() for ln in (ROOT / "configs/arms/v2_ssl_runs.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]
    assert S.SSL == R.SSL["ssl"] == runs and S.GROUPS["ssl"] == [(f, m) for f in ("frozen", "ft") for m in runs]
    b = S._load("build_ft_budget_jobs", "scripts/build_ft_budget_jobs.py")
    monkeypatch.setattr(S, "_load", lambda name, rel: b)
    monkeypatch.setattr(b, "SSL_ROW_RATE", {})
    with pytest.raises(SystemExit, match="not settled"):
        S.cell_dir(runs[0])
    monkeypatch.setattr(b, "SSL_ROW_RATE", {k: v[0] for k, v in b.SSL_SEARCH_START.items()})
    cells = [str(S.cell_dir(m)) for m in runs]
    assert cells == [b.ssl_readout_cells()[f"leg_jc2b/{m.removeprefix('mtx-')}/N1000000/s1"] for m in runs]
    assert cells[0].startswith(b.SSL_SEARCH_ROOT + "/") and all(c.startswith(b.SSL_ROOT + "/") for c in cells[1:])
    assert str(S.cell_dir("mtx-l188-s2_N10000")) == "/data/results/ft_v2/fixed_rate/leg_jc2b/l188-s2/N10000/s1"
    assert str(S.cell_dir("scratch-s3")) == "/data/results/ft_v2/fixed_rate/leg_jc2b/scratch/N1000000/s3"
    # the frozen network
    ck, d = tmp_path / "net.pt", tmp_path / runs[0]
    d.mkdir()
    ck.write_bytes(b"trunk")
    torch.save(S.AP.AttentiveProbe().state_dict(), d / "probe.pt")
    meta = {"checkpoint": str(ck), "checkpoint_sha256": S.sha256(ck), "num_classes": 0, "num_reg": 0}
    (d / "metrics.json").write_text(json.dumps(meta))
    loaded = []
    monkeypatch.setattr(S, "ATTN", tmp_path)
    monkeypatch.setattr(S.EX, "build_model", lambda dc, k: torch.nn.Identity())
    monkeypatch.setattr(S.XV, "load_headless", lambda net, path: loaded.append(path))
    for mod, name in ((S.AP, "freeze"), (S.AP, "TokenTap"), (S.EX, "ClsTap")):
        monkeypatch.setattr(mod, name, lambda net: None)
    monkeypatch.setattr(S.AP, "trunk_tokens", lambda net, tok, inputs, n: (torch.randn(n, 8, 128), torch.zeros(n, 8, dtype=torch.bool)))
    net = S.Frozen(runs[0], None)
    out = net([torch.zeros(5, 1)])
    assert loaded == [ck] and set(out) == set(net.stored) == {"attentive"} and out["attentive"].shape == (5, S.AP.N_CLASSES)
    ck.write_bytes(b"another epoch")
    with pytest.raises(SystemExit, match="is not the checkpoint"):
        S.Frozen(runs[0], None)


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
    for pair in C.PAIRS:                                     # a self-supervised run: no linear probe
        np.savez(tmp_path / f"frozen__mtx-mpmcfm-s1__{pair}.npz", row=np.arange(side.size), side=side,
                 attentive=(rng.normal(size=side.size) + 3 * side).astype(np.float32))
    (tmp_path / "frozen__mtx-mpmcfm-s1.json").write_text(json.dumps({"checkpoint": "x"}))
    assert C.main(["--scores", str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    for r, (fam, kind) in C.FAMILIES.items():
        c = json.loads((tmp_path / "o" / fam / "mtx-l188-s1.json").read_text())
        i = int(np.argmin(np.abs(np.array(c["eps_grid"]) - 0.9)))
        assert c["eps_grid"][i] == pytest.approx(0.9)
        with np.load(tmp_path / f"{kind}__mtx-l188-s1__bb_vs_cc.npz") as z:
            n = R.passing(z[r][side == 1], z[r][side == 0], 0.9)
        assert c["curves"]["bb_vs_cc"]["rejection"][i] == pytest.approx(40000 / n, rel=0.03)
        assert (tmp_path / "o" / fam / "DONE").exists()
        assert (tmp_path / "o" / fam / "mtx-mpmcfm-s1.json").exists() == (r == "attentive")


@pytest.mark.parametrize("mode", ("ssl-rej", "flavor3-rej"))
def test_the_commands_of_the_later_jobs_read_only_networks_that_are_scored(mode, tmp_path, monkeypatch):
    """The third flavor runs have no fine-tuned network, and ssl-rej needs neither them nor the untrained networks."""
    spec = importlib.util.spec_from_file_location("build_large_pairs_jobs", ROOT / "scripts/build_large_pairs_jobs.py")
    J = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(J)
    monkeypatch.setattr(R, "REPS", 3)
    write(tmp_path)
    rng, side = np.random.default_rng(2), np.r_[np.ones(2000), np.zeros(20000)].astype(np.int8)
    flavor = [(k, m) for g in ("flavf0", "flavf1r", "flavf1") for n in (1, 2, 3) for k in ("frozen", "ft")
              if (k, n) != ("ft", 3) for m in [f"mtx-{g}-s{n}"]] + [("frozen", m) for m in R.MORE["untrained"]]
    ssl = [(k, m) for m in R.SSL["ssl"] for k in ("frozen", "ft")]
    for kind, m in ssl if mode == "ssl-rej" else flavor:
        keys = ("fine-tuned",) if kind == "ft" else ("attentive",) if "mpmcfm" in m else ("linear", "attentive")
        np.savez(tmp_path / f"{kind}__{m}__bb_vs_cc.npz", row=np.arange(side.size), side=side,
                 **{k: (rng.normal(size=side.size) + 2 * side).astype(np.float32) for k in keys})
    argv = J.MODES[mode][1][0].replace(J.D, str(tmp_path)).split()[2:]
    assert R.main([*argv, "--pair", "bb_vs_cc"]) == 0
    sets = {r: json.loads((tmp_path / argv[-1]).read_text())["bb_vs_cc"][r]["0.9"]["sets"] for r in R.READOUTS}
    if mode == "ssl-rej":
        assert [("ssl" in sets[r], sets[r]["17"]["runs"], "flavf0" in sets[r]) for r in R.READOUTS] == [
            (False, 3, False), (True, 3, False), (True, 3, False)]
    else:
        assert [sets[r]["flavf1"]["runs"] for r in R.READOUTS] == [3, 3, 2]

"""experiments/EVAL/extract_v2.py main() on a small file and the real network: every stored feature row is the class
token (features.npy) or the mean over real particles (pooled.npy) of its own jet, recomputed here with a second
preprocessing, by the network of the recorded checkpoint, in evaluation mode."""
import hashlib
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
N, P = 70, 128      # two batches of 32 and one of 6: a lost last batch shows


def _load(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _jets(seed=3):
    r = np.random.default_rng(seed)
    n = r.integers(3, 60, N)
    c = {k: [] for k in ("part_px", "part_py", "part_pz", "part_energy", "part_deta", "part_dphi", "part_d0val",
                         "part_d0err", "part_dzval", "part_dzerr", "part_charge", "part_isElectron", "part_isMuon",
                         "part_isPhoton", "part_isChargedHadron", "part_isNeutralHadron")}
    jet = {k: [] for k in ("jet_pt", "jet_eta", "jet_phi", "jet_energy")}
    for k in n:
        pt = np.sort(r.exponential(20, k) + 1)[::-1]
        eta, phi = r.normal(0, .2, k), r.normal(0, .2, k)
        px, py, pz, e = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), pt * np.cosh(eta)
        kind = r.integers(0, 5, k)
        ch = np.where(np.isin(kind, (0, 1, 3)), r.choice([-1, 1], k), 0)
        for name, v in zip(c, (px, py, pz, e, eta, phi, r.normal(0, .3, k) * (ch != 0), r.uniform(0, .5, k),
                               r.normal(0, .3, k) * (ch != 0), r.uniform(0, .5, k), ch, *[kind == j for j in range(5)])):
            c[name].append(np.asarray(v, np.float32))
        jet["jet_pt"].append(max(np.hypot(px.sum(), py.sum()), 201)), jet["jet_energy"].append(e.sum())
        jet["jet_eta"].append(0.1), jet["jet_phi"].append(0.1)
    jet.update({k: np.full(N, v, np.float32) for k, v in dict(jet_sdmass=100, genjet_sdmass=95, jet_tau1=.3, jet_tau2=.2,
                                                              jet_tau3=.1, jet_tau4=.05).items()}, jet_nparticles=n)
    return c, {k: np.asarray(v, np.float32) for k, v in jet.items()}, r.integers(0, 188, N)


def _inputs(c, jet):
    """The 17 particle features, four-vectors and mask, written out from the paper's table of inputs."""
    pad = lambda k: np.stack([np.pad(v, (0, P - v.size)) for v in c[k]]).astype(np.float64)
    a = {k: pad(k) for k in c}
    m = np.stack([np.arange(P) < v.size for v in c["part_px"]])
    pt, e, jpt, je = np.hypot(a["part_px"], a["part_py"]), a["part_energy"], jet["jet_pt"][:, None], jet["jet_energy"][:, None]
    clip = lambda x, lo=-5, hi=5: np.clip(x, lo, hi)
    with np.errstate(all="ignore"):
        f = [clip((np.log(pt / jpt * 500) - 1.7) * .7), clip((np.log(e / jpt * 500) - 2) * .7), clip((np.log(pt / jpt) + 4.7) * .7),
             clip((np.log(e / je) + 4.7) * .7), clip((np.hypot(a["part_deta"], a["part_dphi"]) - .2) * 4)]
    f += [a[k] for k in ("part_charge", "part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton", "part_isElectron", "part_isMuon")]
    f += [np.tanh(a["part_d0val"]), clip(a["part_d0err"], 0, 1), np.tanh(a["part_dzval"]), clip(a["part_dzerr"], 0, 1),
          a["part_deta"], a["part_dphi"]]
    v = [a[k] / jpt * 500 for k in ("part_px", "part_py", "part_pz", "part_energy")]
    z = lambda xs: np.where(m[:, None], np.nan_to_num(np.stack(xs, 1)), 0).astype(np.float32)
    return z(f), z(v), m


def test_the_stored_features_are_each_jets_own_from_the_recorded_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("weaver")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from weaver.utils.data.config import DataConfig
    xv, ex = _load("extract_v2", "experiments/EVAL/extract_v2.py"), _load("extract_features", "experiments/EVAL/extract_features.py")
    pv = _load("pretrain_v2_e2e", "experiments/MTX/pretrain_v2.py")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    c, jet, lab = _jets()
    pq.write_table(pa.table({**{k: pa.array(v) for k, v in c.items()}, **jet, "jet_label": lab.astype(np.int32)}), tmp_path / "t.parquet")
    dc = DataConfig.load(str(ROOT / "configs/data/JetClassII_massreg.yaml"), load_observers=True)
    run, nets = tmp_path / "run", {}
    (run / "metrics").mkdir(parents=True)
    val = {40: .9, 73: .8}                     # the global best is outside the window
    for e in range(80):
        (run / "metrics" / f"epoch-{e:03d}.json").write_text(json.dumps({"epoch": e, "selection": {"metric": "val.acc", "value": val.get(e, .1)}}))
        if e in (40, 73, 74):
            torch.manual_seed(e)
            nets[e] = ex.build_model(dc, 188)
            with torch.no_grad():              # statistics and a class token that a train-mode or swapped pass would move
                nets[e].mod.embed.input_bn.running_mean.normal_(0, .3)
            torch.save(nets[e].state_dict(), run / f"net_epoch-{e}_state.pt")
    (run / "best_epoch.json").write_text(json.dumps({"epoch": 40, "metric": "val.acc"}))
    pv.write_window_best(run, 80, {"driver": "test"})
    assert xv.main(["--run-dir", str(run), "--rung", "L188", "--num-classes", "188", "--checkpoints", "best70", "bestval",
                    "--data-test", str(tmp_path / "t.parquet"), "--feature-classes", "--prefix-features", "1000000",
                    "--head-prefix", "0", "--batch-size", "32", "--out", str(tmp_path / "out")]) == 0
    f, v, m = _inputs(c, jet)
    for tag, e in (("best70", 73), ("bestval", 40)):
        d, got = tmp_path / "out" / tag, {}
        man = json.loads((d / "manifest.json").read_text())
        assert man["checkpoint_sha256"] == hashlib.sha256((run / f"net_epoch-{e}_state.pt").read_bytes()).hexdigest()
        assert np.array_equal(np.load(d / "rows.npy"), np.arange(N)) and np.array_equal(np.load(d / "label188.npy"), lab)
        net = nets[e].eval()
        h = [net.mod.fc.register_forward_pre_hook(lambda _m, i: got.__setitem__("cls", i[0].numpy().copy())),
             net.mod.blocks[-1].register_forward_hook(lambda _m, _i, o: got.__setitem__("tok", o.numpy().copy()))]
        with torch.no_grad():
            net(torch.zeros(N, 2, P), torch.from_numpy(f), torch.from_numpy(v), torch.from_numpy(m[:, None].astype(np.float32)))
        [x.remove() for x in h]
        tok = got["tok"].transpose(1, 0, 2)
        w = m[:, :tok.shape[1], None]
        for name, want in (("features", got["cls"]), ("pooled", (tok * w).sum(1) / w.sum(1))):
            have = np.load(d / f"{name}.npy").astype(np.float64)
            assert have.shape == (N, 128)
            err = np.abs(have - want).max(1) / want.std(0).mean()      # per jet, in units of the spread between jets
            assert np.median(err) < .05 and (err < 1).all(), (tag, name, np.sort(err)[-5:])

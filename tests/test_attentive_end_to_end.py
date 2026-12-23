"""experiments/EVAL/attentive_probe.py main() on two small files and the real network from init_trunk.pt: the stored
logits are, jet by jet, the kept probe on the tokens of the checkpoint's own network (needs test_extract_v2_end_to_end.py)."""
import hashlib
import json

import numpy as np
import pytest

from test_extract_v2_end_to_end import N, P, ROOT, _inputs, _jets, _load


@pytest.fixture
def setup(tmp_path, monkeypatch):
    pytest.importorskip("weaver")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from weaver.utils.data.config import DataConfig
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    AP, ex = _load("attentive_e2e", "experiments/EVAL/attentive_probe.py"), _load("extract_features", "experiments/EVAL/extract_features.py")
    data = {}
    for name, seed in (("train", 3), ("test", 4)):
        c, jet, lab = _jets(seed)
        pq.write_table(pa.table({**{k: pa.array(v) for k, v in c.items()}, **jet, "jet_label": lab.astype(np.int32)}), tmp_path / f"{name}.parquet")
        data[name] = c, jet, lab
    torch.manual_seed(7)
    net = ex.build_model(DataConfig.load(str(ROOT / "configs/data/JetClassII_massreg.yaml"), load_observers=True), 1).eval()
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"trunk": {k: v for k, v in net.mod.state_dict().items() if not k.startswith("fc.")}}, run / "init_trunk.pt")
    np.save(tmp_path / "labels.npy", data["test"][2].astype(np.int16))
    argv = ["--model", "init-s1", "--run-dir", str(run), "--num-classes", "0", "--checkpoint", "init", "--train", str(tmp_path / "train.parquet"),
            "--test", str(tmp_path / "test.parquet"), "--epochs", "2", "--batch-size", "32", "--check-labels", str(tmp_path / "labels.npy")]
    return AP, net, data, run, argv, tmp_path


def test_the_stored_logits_are_each_jets_own(setup):
    import torch
    AP, net, data, run, argv, tmp = setup
    assert AP.main([*argv, "--out", str(tmp / "out")]) == 0
    doc, z = json.loads((tmp / "out" / "metrics.json").read_text()), np.load(tmp / "out" / "test_logits.npz")
    assert doc["checkpoint_sha256"] == hashlib.sha256((run / "init_trunk.pt").read_bytes()).hexdigest()
    assert doc["n_read"] == N == doc["n_train"] + doc["n_val"] and doc["n_val"] > 0      # held out, not also trained on
    c, jet, lab = data["test"]
    assert np.array_equal(z["y"], lab) and np.array_equal(z["rows"], np.arange(N))
    f, v, m = _inputs(c, jet)
    got = {}
    h = net.mod.blocks[-1].register_forward_hook(lambda _m, _i, o: got.__setitem__("tok", o.clone()))
    probe = AP.AttentiveProbe()
    probe.load_state_dict(torch.load(tmp / "out" / "probe.pt"))
    with torch.no_grad():
        net(torch.zeros(N, 2, P), torch.from_numpy(f), torch.from_numpy(v), torch.from_numpy(m[:, None].astype(np.float32)))
        tok = got["tok"].transpose(0, 1)
        want = probe.eval()(tok, torch.from_numpy(~m[:, :tok.shape[1]])).numpy()
    h.remove()
    err = np.abs(z["logits"] - want).max(1) / want.std(0).mean()
    assert np.median(err) < .1 and (err < 1).all(), np.sort(err)[-5:]
    assert doc["test_accuracy_stored"] == (z["logits"].argmax(1) == lab).mean()
    assert doc["test_accuracy"] == pytest.approx((want.argmax(1) == lab).mean(), abs=2.1 / N)


def test_other_test_jets_are_refused(setup):
    AP, _net, data, _run, argv, tmp = setup
    np.save(tmp / "labels.npy", np.roll(data["test"][2], 1).astype(np.int16))
    with pytest.raises(SystemExit, match="not the same jets"):
        AP.main([*argv, "--out", str(tmp / "out")])


def test_a_network_that_moves_during_the_fit_is_refused(setup, monkeypatch):
    AP, _net, _data, _run, argv, tmp = setup
    fit = AP.fit

    def moving(model, *a, **k):
        r = fit(model, *a, **k)
        model.mod.embed.input_bn.running_mean.add_(1e-3)
        return r
    monkeypatch.setattr(AP, "fit", moving)
    with pytest.raises(SystemExit, match="state changed"):
        AP.main([*argv, "--out", str(tmp / "out")])
    assert not (tmp / "out" / "metrics.json").exists()

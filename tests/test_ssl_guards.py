"""Faults planted on the self-supervised evaluation path that no test caught (22 Dec 2026, docs/ops/ssl_faults_1222.txt):
each test here fails on one of them. The reader's tests need experiments/FIGS/v2_ssl.py identity() (branch framing) and
are skipped without it."""
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SSL = ("mtx-mpmcfm-s1", "mtx-mpmcfm-s2", "mtx-mpmcfm-s3")
T = "mtx-s9.99"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ the attentive probe's training jets
LABELS = np.array([90, 1, 187, 0, 17, 50, 16, 2, 150, 100])


def _stream(torch, names, label, n=10, batch=4):
    """Batches (inputs, labels, observers) of n jets whose every input value is the jet's number."""
    y = LABELS
    for i in range(0, n, batch):
        j = torch.arange(i, min(i + batch, n))
        yield {k: j[:, None, None].expand(-1, 2, 3).double() for k in names}, {label: torch.from_numpy(y[i:i + batch])}, {}


def test_the_probe_trains_on_each_jets_own_inputs_and_label(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    AP = _load("attentive_guard", "experiments/EVAL/attentive_probe.py")
    names, y = ["pf_points", "pf_features", "pf_vectors", "pf_mask"], LABELS
    monkeypatch.setattr(AP, "loader", lambda *a: _stream(torch, names, "jet_label"))
    cache, got = AP.read_all(["f"], "c", names, "jet_label")
    assert np.array_equal(got, y) and list(cache) == names
    for k in names:
        assert cache[k].shape == (10, 2, 3) and torch.equal(cache[k], torch.arange(10.)[:, None, None].expand(-1, 2, 3)), k

    # main hands fit those labels and inputs unchanged
    pytest.importorskip("weaver")
    from weaver.utils.data.config import DataConfig
    dc = types.SimpleNamespace(input_names=names, label_names=["jet_label"])
    monkeypatch.setattr(DataConfig, "load", classmethod(lambda cls, *a, **k: dc))
    net = torch.nn.Module()
    net.mod = torch.nn.Module()
    net.mod.cls_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    xv = types.SimpleNamespace(HEADLESS_TAGS=(), resolve_checkpoints=lambda d, c: [("best70", d)], load_headless=lambda m, p: {"sha256": "0"})
    ex = types.SimpleNamespace(strict_fp32=dict, build_model=lambda *a: net, device_name=str)
    monkeypatch.setattr(AP, "_load", lambda name, rel: {"extract_v2": xv, "extract_features": ex}[name])

    class Seen(Exception):
        pass

    def fit(model, tap, probe, cache_, names_, y_all, tr, va, a, device):
        assert np.array_equal(y_all, y) and all(torch.equal(cache_[k], cache[k]) for k in names)
        assert sorted([*tr, *va]) == list(range(10)) and not model.training
        raise Seen
    monkeypatch.setattr(AP, "fit", fit)
    with pytest.raises(Seen):
        AP.main(["--model", "m", "--run-dir", str(tmp_path), "--num-classes", "0", "--checkpoint", "best70", "--train", "a",
                 "--test", "b", "--out", str(tmp_path / "out")])


def test_the_probe_has_no_layer_that_training_mode_changes_and_is_scored_in_evaluation_mode():
    torch = pytest.importorskip("torch")
    AP = _load("attentive_guard2", "experiments/EVAL/attentive_probe.py")
    probe, tok, pad = AP.AttentiveProbe(), torch.randn(6, 9, 128), torch.zeros(6, 9, dtype=torch.bool)
    assert probe.attn.dropout == 0 and torch.equal(probe.train()(tok, pad), probe(tok, pad))
    AP.trunk_tokens = lambda *a: (tok, pad)
    AP.evaluate(None, None, probe.train(), [([None], torch.zeros(6, dtype=torch.long))], 6)
    assert not probe.training


def test_both_taps_read_the_last_particle_attention_blocks_output():
    """The class-attention blocks do not change the particle tokens, so a tap at either reads the same numbers; the
    final norm, applied later to the class token, is not in them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver")
    from weaver.utils.data.config import DataConfig
    AP, xv, ex = (_load(n + "_tap", f"experiments/EVAL/{n}.py") for n in ("attentive_probe", "extract_v2", "extract_features"))
    torch.manual_seed(2)
    net = ex.build_model(DataConfig.load(str(ROOT / "configs/data/JetClassII_massreg.yaml"), load_observers=True), 1).eval()
    n, p, seen = 5, 12, {}
    mask = (torch.arange(p)[None] < torch.tensor([12, 3, 7, 9, 5])[:, None])[:, None].float()
    hooks = [net.mod.blocks[-1].register_forward_hook(lambda _m, _i, o: seen.__setitem__("last", o.detach().transpose(0, 1)))]
    hooks += [b.register_forward_pre_hook(lambda _m, a, i=i: seen.__setitem__(i, a[0].detach().transpose(0, 1)))
              for i, b in enumerate(net.mod.cls_blocks)]
    pooled, tokens = xv.PooledTap(net), AP.TokenTap(net)
    with torch.no_grad():
        net(torch.randn(n, 2, p) * mask, torch.randn(n, 17, p) * mask, torch.randn(n, 4, p).abs() * mask, mask)
    [h.remove() for h in hooks]
    assert torch.equal(seen[0], seen["last"]) and torch.equal(seen[1], seen["last"]) and torch.equal(tokens.buf[0], seen["last"])
    m = mask[:, 0, :, None]
    assert torch.allclose(pooled.buf.float(), (seen["last"] * m).sum(1) / m.sum(1), rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------ which file is loaded
def _mpm(torch, blocks):
    return {"trunk.mod.blocks.0.w": blocks, "trunk.mod.embed.w": torch.ones(2), "decoder.w": torch.ones(1)}


def test_an_epochs_file_that_holds_the_initial_trunk_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    xv = _load("extract_v2_guard", "experiments/EVAL/extract_v2.py")

    def net():
        m = torch.nn.Module()
        m.mod = torch.nn.Module()
        m.mod.blocks, m.mod.embed = torch.nn.ModuleList([torch.nn.Module()]), torch.nn.Module()
        m.mod.blocks[0].w, m.mod.embed.w = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(2))
        return m
    start = {"trunk": {"blocks.0.w": torch.arange(3.), "embed.w": torch.zeros(2)}}
    torch.save(start, tmp_path / "init_trunk.pt")
    assert xv.load_headless(net(), tmp_path / "init_trunk.pt")["format"] == "init_trunk"
    f = tmp_path / "net_epoch-73_state.pt"
    torch.save(start, f)
    with pytest.raises(SystemExit, match="not a trained epoch"):
        xv.load_headless(net(), f)
    torch.save(_mpm(torch, torch.arange(3.)), f)            # the attention blocks never moved
    with pytest.raises(SystemExit, match="never trained"):
        xv.load_headless(net(), f)
    torch.save(_mpm(torch, torch.arange(3.) + 1e-6), f)
    m = net()
    assert xv.load_headless(m, f)["format"] == "mpm" and torch.equal(m.mod.blocks[0].w, torch.arange(3.) + 1e-6)


def test_an_unfinished_run_is_not_resolved(tmp_path):
    ft = _load("ft_v2_guard", "experiments/FT/ft_v2.py")
    (tmp_path / "metrics").mkdir()
    for e in range(80):
        (tmp_path / "metrics" / f"epoch-{e:03d}.json").write_text(json.dumps({"epoch": e, "selection": {"value": -1. - (e != 74)}}))
    (tmp_path / "best_window_epoch.json").write_text(json.dumps({"epoch": 74, "window": [70, 79], "metric": "-val.loss"}))
    (tmp_path / "net_epoch-74_state.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="no DONE"):
        ft.resolve(tmp_path, "best70")
    (tmp_path / "DONE").touch()
    assert ft.resolve(tmp_path, "best70")["epoch"] == 74


# ------------------------------------------------------------------ the test jets and their labels
def test_the_frozen_jobs_read_the_supervised_files_with_the_188_class_labels():
    J = _load("jb_guard", "scripts/build_jc2bal_jobs.py")
    assert J.CFG == "configs/data/JetClassII_massreg.yaml"
    x, a = J.pooled_ssl_spec(T, 3, "48Gi")[1], J.attn_spec(T, 3, "48Gi", SSL)[1]
    got = re.findall(r"^\s*extract (jc2bal\S*) (\S+) (\S+)$", x, re.M)
    bal = "/data/finetune/jc2_bal"
    assert got == [("jc2bal", "train_N1000000", f"{bal}/train_N1000000_s1.parquet"), ("jc2bal", "val", f"{bal}/val.parquet"),
                   ("jc2bal", "test", f"{bal}/test.parquet"), ("jc2bal_bbcc", "train", f"{bal}/pairs_bbcc_train.parquet"),
                   ("jc2bal_bbcc", "test", f"{bal}/pairs_bbcc_test.parquet")]
    for s in (x, a):
        assert re.findall(r"--data-config (\S+)", s) == [J.CFG]
    fit, sup = J.pooledfit_ssl_spec(T, 3, "24Gi")[1], J.pooledfit_spec(T, 3, "24Gi")[1]
    assert f"--check-labels {J.ATTN_LABELS}\n" in fit and "--check-labels" not in sup


def _labels(d, y):
    d.mkdir(parents=True)
    np.save(d / "label188.npy", np.asarray(y, np.int16))


def test_a_mean_token_probe_on_other_test_jets_is_refused(tmp_path):
    P = _load("pooled_guard", "experiments/EVAL/pooled_probe.py")
    y = np.arange(20) % 7
    _labels(tmp_path / "ref", y)
    for name, bad in (("same", None), ("rolled", np.roll(y, 1)), ("fewer", y[:-1]), ("coarse", y % 3)):
        _labels(tmp_path / name, y if bad is None else bad)
        if bad is None:
            assert P.same_test_jets(tmp_path / name, tmp_path / "ref" / "label188.npy").endswith("label188.npy")
        else:
            with pytest.raises(SystemExit, match="not the same jets"):
                P.same_test_jets(tmp_path / name, tmp_path / "ref" / "label188.npy")
    # main stops before any fit
    _labels(tmp_path / "root" / "m" / "jc2bal" / "test" / "best70", np.roll(y, 1))
    (tmp_path / "root" / "m" / "jc2bal" / "test" / "best70" / "manifest.json").write_text('{"checkpoint_sha256": "a"}')
    pytest.importorskip("sklearn")
    with pytest.raises(SystemExit, match="not the same jets"):
        P.main(["--model", "m", "--root", str(tmp_path / "root"), "--out", str(tmp_path / "o"), "--probs-out", str(tmp_path / "p"),
                "--check-labels", str(tmp_path / "ref" / "label188.npy")])


def test_a_self_supervised_jetclass_probe_on_other_jets_is_refused(tmp_path):
    pytest.importorskip("sklearn")
    P, B = _load("pooled_jc1_guard", "experiments/EVAL/pooled_jc1.py"), _load("bmt_guard", "scripts/build_meantoken_jobs.py")
    for s in ("val", "test"):
        _labels(tmp_path / "ref" / "mtx-l188-s1" / "jc1" / s / "best70", np.arange(9))
        _labels(tmp_path / "new" / "m" / "jc1" / s / "best70", np.arange(9) if s == "val" else np.arange(9)[::-1])
    with pytest.raises(SystemExit, match="jc1/test: the labels differ"):
        P.main(["--model", "m", "--root", str(tmp_path / "new"), "--class-root", str(tmp_path / "ref"), "--no-class-check",
                "--labels-of", "mtx-l188-s1", "--out", str(tmp_path / "f"), "--probs-out", str(tmp_path / "p")])
    # the same jets, one split from another epoch: --no-class-check compares it with nothing else
    np.save(tmp_path / "new" / "m" / "jc1" / "test" / "best70" / "label188.npy", np.arange(9))
    for s, sha in (("val", "b"), ("test", "a")):
        (tmp_path / "new" / "m" / "jc1" / s / "best70" / "manifest.json").write_text(f'{{"checkpoint_sha256": "{sha}"}}')
    with pytest.raises(SystemExit, match="2 checkpoints"):
        P.main(["--model", "m", "--root", str(tmp_path / "new"), "--class-root", str(tmp_path / "ref"), "--no-class-check",
                "--labels-of", "mtx-l188-s1", "--out", str(tmp_path / "f"), "--probs-out", str(tmp_path / "p")])
    f = B.fit_spec(T, 1, "48Gi", SSL, ("jc1",))[1]
    assert f.count("--no-class-check --labels-of mtx-l188-s1") == 3 and "--labels-of" not in B.fit_spec(T, 1, "48Gi")[1]


def test_the_pair_curves_refuse_other_test_jets_and_another_models_cell(tmp_path, monkeypatch):
    R = _load("roc_guard", "experiments/FT/roc_points.py")
    y = np.arange(40) % 4
    _labels(tmp_path / "mtx-l188-s1" / "jc2bal" / "test" / "best70", y)
    monkeypatch.setattr(R, "PROBE_BAL", tmp_path)
    monkeypatch.setattr(R, "pair188_curves", lambda *a: {})
    monkeypatch.setattr(R, "curve_doc", lambda *a: {})
    monkeypatch.setattr(R.FC, "write_json", lambda p, d: p.write_text("{}"))
    a = types.SimpleNamespace(mode="attn", models=[SSL[0]], family="pairs188_attn")
    for i, (lab, ok) in enumerate(((y, True), (y[::-1], False))):
        monkeypatch.setattr(R, "attn_logits188", lambda m, lab=lab: (None, lab, tmp_path / "x"))
        out = tmp_path / f"o{i}"
        out.mkdir()
        if ok:
            R.run_pairs188(a, out)
            assert (out / f"{SSL[0]}.json").exists()
        else:
            with pytest.raises(SystemExit, match="not the balanced test jets"):
                R.run_pairs188(a, out)
    # fine-tuned: the read-out scored the run's own cell, the curves another one
    ft = _load("bfb_guard", "scripts/build_ft_budget_jobs.py")
    own = {k: str(tmp_path / "cells" / k.split("/")[1]) for k in (f"leg_jc2b/{m[4:]}/N1000000/s1" for m in SSL)}
    for c in own.values():
        (pathlib.Path(c) / "features").mkdir(parents=True)
        np.save(pathlib.Path(c) / "features" / "logits.npy", np.eye(4)[y])
        np.save(pathlib.Path(c) / "features" / "label188.npy", y)
        (pathlib.Path(c) / "DONE").touch()
    monkeypatch.setattr(R, "ft_manifest", lambda c: {})
    rec = {k: {"dir": c, "accuracy": 1.0} for k, c in own.items()}
    monkeypatch.setattr(R, "SSL_FT_METRICS", lambda: {"cells": rec})
    monkeypatch.setattr(R.importlib.util, "module_from_spec", lambda s: types.SimpleNamespace(
        paper_cells=lambda *a: {"mtx-l188-s1": own[f"leg_jc2b/{SSL[1][4:]}/N1000000/s1"]}, ssl_readout_cells=lambda: own,
        flav_third_cells=dict))
    monkeypatch.setattr(R.importlib.util, "spec_from_file_location",
                        lambda *a: types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda m: None)))
    a = types.SimpleNamespace(mode="ft", models=list(SSL), family="pairs188_ft")
    (tmp_path / "ft").mkdir()
    R.run_pairs188(a, tmp_path / "ft")
    assert (tmp_path / "ft" / f"{SSL[2]}.json").exists()
    rec[f"leg_jc2b/{SSL[0][4:]}/N1000000/s1"]["dir"] = "/elsewhere"
    (tmp_path / "ft2").mkdir()
    with pytest.raises(SystemExit, match="the read-out scored"):
        R.run_pairs188(a, tmp_path / "ft2")
    assert ft.ssl_runs() == [m[4:] for m in SSL]


# ------------------------------------------------------------------ each row reads its own run
def test_every_self_supervised_cell_and_bootstrap_input_is_the_runs_own(monkeypatch):
    B = _load("bfb_guard2", "scripts/build_ft_budget_jobs.py")
    monkeypatch.setattr(B, "SSL_ROW_RATE", {k: v[0] for k, v in B.SSL_SEARCH_START.items()})
    monkeypatch.setattr(B, "SSL_NOT_READ", ())
    cells = B.ssl_readout_cells()
    assert len(cells) == len(set(cells.values())) == 48
    for k, c in cells.items():
        run = k.split("/")[1]
        assert re.search(rf"/{run}(_lr[^/]+)?/N\d+/s1$", c) and run in [m[4:] for m in SSL], (k, c)
    BT = _load("bbt_guard", "scripts/build_boot_tests_jobs.py")
    for kind in ("pooled", "attn"):
        for out, (_t, d, _f) in BT.ssl_inputs(kind).items():
            assert len(set(d.values())) == len(d) and all(f"/{m}/" in p for m, p in d.items()), out


# ------------------------------------------------------------------ the class-attention layers' rate
def _network_names():
    pytest.importorskip("weaver")
    pytest.importorskip("torch")
    sc = _load("sc_guard", "experiments/FT/smoke_checks.py")
    return [n for n, _ in sc.build_network(str(ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"),
                                           str(ROOT / "configs/finetune/JetClassII_L188_noweight.yaml"), 188).named_parameters()]


def test_the_rate_patterns_raise_the_39_fresh_tensors_and_the_head_only():
    B, FJ, names = _load("bfb_guard3", "scripts/build_ft_budget_jobs.py"), _load("bfj_guard", "scripts/build_ft_jobs.py"), _network_names()
    want = {n for n in names if n.startswith(("mod.fc.", "mod.cls_token", "mod.cls_blocks.", "mod.norm."))}
    assert len(want) == 43
    script = B.cell_script(B.ssl_search_cells()[:1], 90)
    cell = re.findall(r"FRESHRE='([^']+)'", script)
    full = re.search(r"lr_mult \"\(r'([^']+)', ", next(iter(FJ.ssl_full_specs("mtx-test").values())))[1]
    assert len(cell) == 2 and {n for n in names if re.match(cell[1], n)} == want
    assert {n for n in names if re.match(full, n)} == want


def _log(n):
    return "\n".join(["x", "[t] INFO: Parameters with lr multiplied by 50.0:", *(f" - mod.p{i}" for i in range(n)), "[t] INFO: ---", " - y"])


@pytest.mark.parametrize("fresh,n,rc", [(1, 43, 0), (1, 4, 42), (1, 42, 42), (0, 4, 0), (0, 43, 42)])
def test_a_budget_cell_counts_the_parameters_weaver_raised(fresh, n, rc, tmp_path):
    B = _load("bfb_guard4", "scripts/build_ft_budget_jobs.py")
    script = B.cell_script(B.ssl_search_cells()[:1], 90)
    a = script.index("  NMULT=$(awk")
    lines = script[a:script.index("\n", script.index('[ "${NMULT}" -eq', a)) + 1]
    (tmp_path / "stdout.log").write_text(_log(n))
    sh = f"set -euo pipefail\nHALT=42; RUN={tmp_path}; FRESHCHK=({'--expect-fresh 39' if fresh else ''})\n{lines}"
    assert subprocess.run(["bash", "-c", sh], capture_output=True).returncode == rc
    # a job without a self-supervised cell keeps the line it had
    sup = B.cell_script(B.paper_fixed_cells()[:1])
    assert "NMULT" not in sup and 'grep -q "Parameters with lr multiplied by"' in sup


def test_a_network_that_freezes_a_layer_is_refused(tmp_path):
    pytest.importorskip("weaver")
    sc = _load("sc_guard2", "experiments/FT/smoke_checks.py")
    src = (ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py").read_text()
    f = ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"
    net = tmp_path / "net.py"
    net.write_text(f"import importlib.util as u\ns = u.spec_from_file_location('n', {str(f)!r})\nm = u.module_from_spec(s)\n"
                   "s.loader.exec_module(m)\ndef get_model(*a, **k):\n    net, i = m.get_model(*a, **k)\n"
                   "    [p.requires_grad_(False) for p in net.mod.cls_blocks.parameters()]\n    return net, i\n")
    assert "get_model" in src
    with pytest.raises(SystemExit, match="freezes"):
        sc.build_network(str(net), str(ROOT / "configs/finetune/JetClassII_L188_noweight.yaml"), 188)


# ------------------------------------------------------------------ the reader: each number from its own read-out
sys.path.insert(0, str(ROOT / "experiments" / "FIGS"))


@pytest.fixture
def SS():
    ss = pytest.importorskip("v2_ssl")
    if not hasattr(ss, "identity"):
        pytest.skip("v2_ssl.py without identity(): the reader of branch framing")
    return ss


def test_each_readout_is_read_from_its_own_files(SS, tmp_path):
    def put(rel, doc):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(doc))
    models = (*SSL, "mtx-l188-s1", "mtx-r16q1-s1")
    for i, m in enumerate(models):
        put(f"{SS.ATTN}/{m}.json", {"test_accuracy": .4 + i / 100, "test_label188_sha256": "a", "labels_checked_against": "x"})
        put(f"{SS.SSL_POOLED}/{m}.json", {"cells": {"best70": {"jc2bal": {"1000000": {"accuracy": .2 + i / 100}}}}})
        for s in SS.SIGNALS:
            put(f"{SS.XBX}/{s}/{m}.json", {"signals": {s: {"linear": {"eps_s_at_star": .5 + i / 100},
                                                          "head": [{"eps_s_at_star": .9}]}}})
    assert SS.attn_accuracy(tmp_path) == {m: .4 + i / 100 for i, m in enumerate(models)}
    assert SS.pooled_accuracy(tmp_path) == {m: .2 + i / 100 for i, m in enumerate(models)}
    for s in SS.SIGNALS:
        assert SS.resonance(tmp_path, list(SSL), s) == pytest.approx([50, 51, 52])
    VR = pytest.importorskip("v2_readouts")
    R = types.SimpleNamespace(_ft=lambda ft, task, m, n, key: .3)
    got = VR.ssl_values(R, tmp_path, list(SSL)) if not (tmp_path / SS.SSL_FT).exists() else {}
    # the class token of the self-supervised model is untrained: never a value in its columns
    assert set(got) == {"Pool", "Attn", "Ft"}
    assert got["Pool"] == pytest.approx([20, 21, 22]) and got["Attn"] == pytest.approx([40, 41, 42])


# ------------------------------------------------------------------ the tag a job clones holds every check
def _guards():
    sys.path.insert(0, str(ROOT / "scripts"))
    import ssl_guards
    return ssl_guards


def test_every_text_the_tag_is_searched_for_is_in_this_code():
    G = _guards()
    assert G.RUNS == ("mpmcfm-s1", "mpmcfm-s2", "mpmcfm-s3")
    for p, texts in G.GUARDS.items():
        assert all(t in (ROOT / p).read_text() for t in texts), p


def test_a_tag_without_the_checks_is_refused(monkeypatch):
    G = _guards()
    monkeypatch.delenv("TLS_SSL_REHEARSAL", raising=False)
    G.check("no-such-tag", "MODEL=mtx-l188-s1")                      # not a job of these runs
    with pytest.raises(SystemExit, match="is not a tag here"):
        G.check("no-such-tag", "MODEL=mtx-mpmcfm-s1")
    here = {p: (ROOT / p).read_text() for p in G.GUARDS}
    git = lambda cmd, **k: types.SimpleNamespace(returncode=0, stdout=here.get(cmd[-1].partition(":")[2], ""))     # noqa: E731
    monkeypatch.setattr(G.subprocess, "run", git)
    G.check("t", "MODEL=mtx-mpmcfm-s1")
    for p, texts in G.GUARDS.items():
        for t in texts:
            with pytest.MonkeyPatch.context() as mp:
                mp.setitem(here, p, here[p].replace(t, ""))
                with pytest.raises(SystemExit, match=re.escape(p)):
                    G.check("t", "MODEL=mtx-mpmcfm-s1")


@pytest.mark.parametrize("path, argv", [
    ("scripts/build_jc2bal_jobs.py", ["--tag", T, "pooled-ssl"]), ("scripts/build_jc2bal_jobs.py", ["--tag", T, "pooledfit-ssl"]),
    ("scripts/build_jc2bal_jobs.py", ["--tag", T, "attn", "--models", "mtx-mpmcfm-s1"]),
    ("scripts/build_meantoken_jobs.py", ["--tag", T, "--models", "mtx-mpmcfm-s1", "--parts", "jc1", "--", "fit"]),
    ("scripts/build_gallery_data_job.py", ["--tag", T, "--mode", "pairs188-ssl", "--storage-line", "90"]),
    ("scripts/build_gallery_data_job.py", ["--tag", T, "--mode", "pairs188-ssl-ft", "--storage-line", "90"]),
    ("scripts/build_boot_tests_jobs.py", ["--tag", T, "--ssl", "pooled"]),
    ("scripts/build_large_pairs_jobs.py", ["--tag", T, "ssl"]), ("scripts/build_large_pairs_jobs.py", ["--tag", T, "ssl-rej"]),
    ("scripts/build_ft_budget_jobs.py", ["--tag", T, "--storage-line", "90", "ssl-search"])])
def test_every_builder_refuses_a_tag_that_does_not_exist(path, argv, monkeypatch, tmp_path):
    monkeypatch.delenv("TLS_SSL_REHEARSAL", raising=False)
    _guards()
    B = _load("b_" + pathlib.Path(path).stem + argv[-1].strip("-"), path)
    monkeypatch.setattr(B, "OUT_DIR" if hasattr(B, "OUT_DIR") else "OUT", tmp_path if hasattr(B, "OUT_DIR") else tmp_path / "x.yaml")
    with pytest.raises(SystemExit, match="is not a tag here"):
        B.main(argv)
    assert not list(tmp_path.iterdir())


def test_the_two_builders_with_a_tag_option_of_their_own_ask_too():
    assert "ssl_guards.check(a.ssl_tag" in (ROOT / "scripts/build_xbx_jobs.py").read_text()
    assert "ssl_guards.check(args.ssl_full, text)" in (ROOT / "scripts/build_ft_jobs.py").read_text()

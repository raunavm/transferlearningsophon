"""Runs with generator matching: the loss, the network, the data configs, the stream and the job specs."""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests", ROOT / "experiments" / "MTX", ROOT / "scripts"):
    sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
ak = pytest.importorskip("awkward")
yaml = pytest.importorskip("yaml")
pytest.importorskip("weaver")

import build_gen_configs as bg  # noqa: E402
import build_mtx_launch as bl  # noqa: E402
import gen_match as gm  # noqa: E402
import pretrain_v2 as pv  # noqa: E402
import stream_v2 as sv  # noqa: E402
import test_pretrain_v2 as tp  # noqa: E402

FLAGS = bg.FLAGS


# ------------------------------------------------------------------ loss
def authors_clip_loss(x_mod, x_gen):
    """CLIPLoss.forward of colizz/weaver-core-dev, the contrastive part (MIT license)."""
    x_mod = x_mod / x_mod.norm(dim=-1, keepdim=True)
    x_gen = x_gen / x_gen.norm(dim=-1, keepdim=True)
    logits = np.exp(np.log(1 / 0.07)) * x_mod @ x_gen.t()
    idx = torch.arange(x_mod.size(0))
    return torch.nn.functional.cross_entropy(logits, idx) + torch.nn.functional.cross_entropy(logits.t(), idx)


def _batch(n=64, k=5):
    g = torch.Generator().manual_seed(3)
    return torch.randn(n, 16, generator=g), torch.randn(n, 16, generator=g), torch.randint(0, k, (n,), generator=g)


def test_the_pair_loss_is_the_authors():
    a, b, y = _batch()
    assert gm.match_loss(a, b, y, 0.0)[0].item() == pytest.approx(authors_clip_loss(a, b).item(), rel=1e-5)


@pytest.mark.parametrize("s", [0.0, 0.4, 1.0])
def test_targets_follow_the_papers_definition(s):
    _, _, y = _batch()
    t = gm.match_targets(y, s).double().numpy()
    want = np.array([[(1.0 if i == j else s if y[i] == y[j] else 0.0) / (1 + s * (int((y == y[i]).sum()) - 1))
                      for j in range(len(y))] for i in range(len(y))])
    np.testing.assert_allclose(t, want, atol=1e-6)
    np.testing.assert_allclose(t.sum(0), 1, atol=1e-6)
    np.testing.assert_allclose(t.sum(1), 1, atol=1e-6)


def test_the_loss_is_the_double_sum_and_counts_the_right_partner():
    a, b, y = _batch(12, 3)
    s_ = 1 / 0.07 * torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(b, dim=1).t()
    t, tot = gm.match_targets(y, 0.4), 0.0
    for i in range(12):
        for j in range(12):
            tot -= t[i, j] * (s_[i, j] - torch.logsumexp(s_[i], 0) + s_[j, i] - torch.logsumexp(s_[:, i], 0)) / 12
    assert gm.match_loss(a, b, y, 0.4)[0].item() == pytest.approx(tot.item(), rel=1e-5)
    assert int(gm.match_loss(a, a, y, 0.4)[1]) == 12


# ------------------------------------------------------------------ data configs
@pytest.mark.parametrize("arm", bg.ARMS)
def test_only_the_generator_inputs_are_added(arm):
    old_text = (ROOT / "configs/arms" / f"{arm}.yaml").read_text()
    new_text = (ROOT / "configs/arms/gen" / f"{arm}_GEN.yaml").read_text()
    assert new_text == bg.gen_config(arm)
    old, new = yaml.safe_load(old_text), yaml.safe_load(new_text)
    for k in old:
        if k not in ("new_variables", "inputs"):
            assert new[k] == old[k], k
    assert new_text[new_text.index("\nlabels:"):] == old_text[old_text.index("\nlabels:"):]
    for k in ("new_variables", "inputs"):
        assert {n: v for n, v in new[k].items() if n in old[k]} == old[k]
        assert all(n.startswith("gen_") for n in set(new[k]) - set(old[k]))
    jet = {n: v for n, v in new["inputs"].items() if n.startswith("pf_")}
    assert "gen" not in str(jet) and list(new["inputs"])[:4] == list(jet)
    assert "genpart" not in str(new["labels"]) + str(new["weights"]) + str(new["selection"])
    assert len(new["inputs"]["gen_features"]["vars"]) == 24


# ------------------------------------------------------------------ stream, network, training
def _add_gen(path, rng):
    a = ak.from_parquet(path)
    n = rng.integers(0, 26, len(a))                     # none for some jets, more than 20 for others
    tot = int(n.sum())

    def jag(x):
        return ak.unflatten(np.asarray(x), n)
    a["jet_phi"] = rng.uniform(-np.pi, np.pi, len(a)).astype("float32")
    for k, v in {"pt": rng.uniform(1, 900, tot).astype("float32"), "eta": rng.normal(0, 1, tot).astype("float32"),
                 "phi": rng.uniform(-np.pi, np.pi, tot).astype("float32"),
                 "mass": rng.uniform(0, 100, tot).astype("float32"),
                 "pid": rng.choice([1, -2, 3, -4, 5, -5, 21, 11, -13, 15, 16, 211, 25], tot).astype("int32"),
                 **{f: rng.uniform(size=tot) < 0.3 for f in FLAGS}}.items():
        a[f"aux_genpart_{k}"] = jag(v)
    ak.to_parquet(a, path)


@pytest.fixture(scope="module")
def gen_data(tmp_path_factory):
    from weaver.utils.data.config import _md5
    d = tp.data.__wrapped__(tmp_path_factory) if hasattr(tp.data, "__wrapped__") else None
    if d is None:
        pytest.skip("this pytest hides the fixture's function")
    rng = np.random.default_rng(11)
    for f in [p for v in d["train"].values() for p in v] + d["val"]:
        _add_gen(f, rng)
    for arm in bg.ARMS:
        cfg = d["root"] / f"{arm}_GEN.yaml"
        cfg.write_text((ROOT / "configs/arms/gen" / f"{arm}_GEN.yaml").read_text())
        opts = yaml.safe_load(cfg.read_text())
        side = yaml.safe_load(pathlib.Path(sv.sidecar_path(d["cfg"][arm])).read_text())
        opts["weights"]["reweight_hists"] = side["weights"]["reweight_hists"]
        (d["root"] / f"{arm}_GEN.{_md5(str(cfg))}.auto.yaml").write_text(yaml.safe_dump(opts, sort_keys=False))
        d["cfg"][f"{arm}_GEN"] = str(cfg)
    return d


GEN = ["--gen-match", "0.5", "--gen-match-s", "0.4"]


def _gen_args(d, out, epochs=2):
    args = tp._args(d, out, arm="R16_Q1_GEN", k=17, epochs=epochs, extra=GEN)
    return [a.replace("ParT_sophon_arch_mtx.py", "ParT_sophon_arch_gen.py") for a in args]


def _one_batch(d, arm):
    dc = sv.load_config(pv.sidecar(d["cfg"][arm]))
    ds = sv.StreamDataset({"_": d["val"]}, pv.sidecar(d["cfg"][arm]), mode="val", batch_size=128)
    X, y, Z = next(iter(torch.utils.data.DataLoader(ds, batch_size=None)))
    return dc, [X[k] for k in dc.input_names], X, y, Z


@pytest.mark.parametrize("arm", bg.ARMS)
def test_the_same_jets_reach_the_network(gen_data, arm):
    _, _, a, _, za = _one_batch(gen_data, arm)
    _, _, b, _, zb = _one_batch(gen_data, f"{arm}_GEN")
    assert torch.equal(za["_rowid"], zb["_rowid"])
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = [tp._rows(sv.StreamDataset(gen_data["train"], pv.sidecar(gen_data["cfg"][n]), mode="train", batch_size=32,
                                      seed=5, split_num=2), 1) for n in (arm, f"{arm}_GEN")]
    np.testing.assert_array_equal(*rows)


def test_the_generator_inputs_hold_the_particles(gen_data):
    _, _, X, _, Z = _one_batch(gen_data, "L188_GEN")
    names = [v if isinstance(v, str) else v[0] for v in bg.FEATURES]
    f = gen_data["val"][0]
    raw = ak.from_parquet(f)
    row = int(Z["_rowid"][0]) % 2 ** sv.ROW_BITS
    base = {pathlib.Path(p).name: p for p in gen_data["val"]}
    ds = sv.StreamDataset({"_": gen_data["val"]}, pv.sidecar(gen_data["cfg"]["L188_GEN"]), mode="val", batch_size=8)
    byidx = {i: base[n] for n, i in ds.file_index.items()}
    checked = 0
    for j in range(len(Z["_rowid"])):
        rid = int(Z["_rowid"][j])
        raw = ak.from_parquet(byidx[rid >> sv.ROW_BITS]) if j == 0 else raw
        r = raw[rid % 2 ** sv.ROW_BITS]
        n = min(len(r["aux_genpart_pt"]), 19)
        assert int(X["gen_mask"][j].sum()) == n + 1       # and the empty first entry
        if n:
            np.testing.assert_allclose(X["gen_vectors"][j][3, 1:n + 1], np.sqrt(
                (r["aux_genpart_pt"].to_numpy()[:n] * np.cosh(r["aux_genpart_eta"].to_numpy()[:n])) ** 2
                + r["aux_genpart_mass"].to_numpy()[:n] ** 2), rtol=1e-4)
            np.testing.assert_array_equal(X["gen_features"][j][names.index("gen_isB"), 1:n + 1],
                                          np.abs(r["aux_genpart_pid"].to_numpy()[:n]) == 5)
            checked += 1
    assert checked > 20 and torch.isfinite(X["gen_features"]).all() and row >= 0


@tp.needs_0417
def test_the_jet_network_is_the_label_only_runs(gen_data):
    opts = {"num_classes": 17, "fc_params": [(512, 0.1)]}
    seeds = {"trunk_init": 11, "head_init": 22}
    dc0, _, X0, _, _ = _one_batch(gen_data, "R16_Q1")
    dc, inputs, _, _, _ = _one_batch(gen_data, "R16_Q1_GEN")
    a, _ = pv.build_model(str(ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"), dc0, opts, seeds)
    b, _ = pv.build_model(str(ROOT / "experiments/MTX/ParT_sophon_arch_gen.py"), dc, opts, seeds)
    tp._eq(pv.trunk_state(a), pv.trunk_state(b))
    b.mod.load_state_dict(a.mod.state_dict())
    a.eval(), b.eval()
    out, z_jet, z_gen = b(*inputs)
    assert z_jet.shape == z_gen.shape == (len(out), 512)
    torch.testing.assert_close(out, a(*[X0[k] for k in dc0.input_names]), rtol=0, atol=0)
    torch.testing.assert_close(out, b(*inputs[:4]), rtol=0, atol=0)
    assert not torch.equal(b.cont.cls_token, b.mod.cls_token)
    assert {"cls_token", "cls_blocks", "norm"} == {n.split(".")[0] for n, _ in b.cont.named_parameters()}
    assert [m.out_features for m in b.cont_proj if hasattr(m, "out_features")] == [512] * 4
    assert [m.out_features for m in b.gen_proj if hasattr(m, "out_features")] == [256, 512]
    assert len(b.gen.blocks) == 4 and len(b.gen.cls_blocks) == 2 and len(b.cont.cls_blocks) == 2


@tp.needs_0417
def test_a_run_trains_and_resumes_exactly(gen_data, tmp_path, monkeypatch):
    assert pv.main(_gen_args(gen_data, tmp_path / "a")) == 0
    m = tp._epochs(tmp_path / "a", "metrics")[1]
    assert m["objective"] == "genmatch"
    assert m["train"]["loss"] == pytest.approx(m["train"]["loss_cls"] + 0.5 * m["train"]["loss_match"], rel=1e-5)
    assert set(m["grad_diag"]["value"]) == {"loss", "loss_cls", "beta_loss_match"}
    assert 0 <= m["val"]["match_top1"] <= 1 and np.isfinite(m["val"]["loss_match"])
    real = pv.write_json

    def dies(path, obj):
        if path.name == "epoch-001.json" and path.parent.name == "metrics":
            raise KeyboardInterrupt
        real(path, obj)
    monkeypatch.setattr(pv, "write_json", dies)
    with pytest.raises(KeyboardInterrupt):
        pv.main(_gen_args(gen_data, tmp_path / "b"))
    monkeypatch.setattr(pv, "write_json", real)
    assert pv.main(_gen_args(gen_data, tmp_path / "b")) == 0
    a, b = (torch.load(tmp_path / x / "net_epoch-1_state.pt", weights_only=False) for x in "ab")
    tp._eq(a, b)


@tp.needs_0417
@torch.no_grad()
def test_the_exported_branches_are_the_runs_own(gen_data, tmp_path):
    import json

    import export_branch as eb
    opts = {"num_classes": 17, "fc_params": [(512, 0.1)]}
    dc0, _, X0, _, _ = _one_batch(gen_data, "R16_Q1")
    dc, inputs, _, _, _ = _one_batch(gen_data, "R16_Q1_GEN")
    net, _ = pv.build_model(str(ROOT / "experiments/MTX/ParT_sophon_arch_gen.py"), dc, opts, {"trunk_init": 11, "head_init": 22})
    net.eval()
    run = tmp_path / "mtx-r16q1gen-s2"
    (run / "metrics").mkdir(parents=True)
    for e in range(70, 80):
        (run / f"metrics/epoch-{e:03d}.json").write_text(json.dumps({"epoch": e, "selection": {"value": 1.0 if e == 76 else 0.5}}))
    (run / "best_window_epoch.json").write_text(json.dumps({"epoch": 76, "window": [70, 79], "metric": "m"}))
    for f in ("best_epoch.json", "recipe.json"):
        (run / f).write_text("{}")
    torch.save(net.state_dict(), run / "net_epoch-76_state.pt")
    with pytest.raises(SystemExit, match="not a finished run"):
        eb.export(run)
    (run / "DONE").write_text("{}")
    cont, cls = eb.export(run)
    assert (cont.name, cls.name) == ("mtx-r16q1gcont-s2", "mtx-r16q1gcls-s2")
    got = {}
    for d in (cont, cls):
        plain, _ = pv.build_model(str(ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"), dc0, opts, {"trunk_init": 1, "head_init": 2})
        plain.load_state_dict(torch.load(d / "net_epoch-76_state.pt", weights_only=True), strict=True)
        plain.eval()
        seen = []
        plain.mod.fc.register_forward_pre_hook(lambda _m, a: seen.append(a[0]))
        got[d] = plain(*[X0[k] for k in dc0.input_names]).detach(), seen[0]
        assert (d / "DONE").exists() and eb.ft_v2.window_best(d)["epoch"] == 76
    z_cls, z_cont = net.branches(*inputs[1:4])
    torch.testing.assert_close(got[cont][1], z_cont, rtol=0, atol=0)
    torch.testing.assert_close(got[cls][1], z_cls, rtol=0, atol=0)
    torch.testing.assert_close(got[cls][0], net(*inputs[:4]), rtol=0, atol=0)
    assert not got[cont][0].any() and not torch.equal(z_cls, z_cont)
    before = (cont / "net_epoch-76_state.pt").stat().st_mtime_ns
    eb.export(run)
    assert (cont / "net_epoch-76_state.pt").stat().st_mtime_ns == before


def test_the_diagnostic_batch_is_only_cut_in_half():
    X, y = {"a": torch.arange(12.).view(6, 2)}, {"l": torch.arange(6)}
    d = pv.halved({"pieces": [(X, y), ({"a": X["a"][:5]}, {"l": y["l"][:5]})], "definition": {"pieces": 2, "piece_jets": 6}})
    assert [len(p[1]["l"]) for p in d["pieces"]] == [3, 3, 3, 2] and d["definition"] == {"pieces": 4, "piece_jets": 3}
    assert torch.equal(torch.cat([p[0]["a"] for p in d["pieces"][:2]]), X["a"])


def test_the_options_belong_together(tmp_path):
    ns = pv.build_parser().parse_args(["--seed", "1", "--out", "x", "--data-train", "a", "--data-val", "b",
                                       "--data-config", "c", "--network-config", "n", "--samples-per-epoch", "1",
                                       "--gen-match", "0.5"])
    with pytest.raises(SystemExit):
        pv.objective_kind(ns)


# ------------------------------------------------------------------ job specs
def test_specs_differ_from_the_label_only_runs_in_the_objective_alone():
    specs = bl.gen_specs("t", queues=("a100", "a100opp", "h100opp", "h200opp", "gpu"))
    assert len(specs) == 2 * 3 * 5
    for name, text in specs.items():
        d = yaml.safe_load(text)
        pod = d["spec"]["template"]["spec"]
        assert pod.get("priorityClassName") == ("opportunistic" if "opp-" in name else None)
        assert "raunav" in d["metadata"]["name"] and len(d["metadata"]["name"]) < 63
        script = pod["containers"][0]["args"][0]
        assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
        assert " --gen-match 0.5 --gen-match-s 0.4" in script and "LOCK" in script
    arm = next(a for a in bl.v2_arms() if a["name"] == "L188")
    old = re.search(r"python3 experiments/MTX/pretrain_v2.py .*", bl.v2_script(arm, 1, run_id="r"))[0]
    new = re.search(r"python3 experiments/MTX/pretrain_v2.py .*", bl.v2_script(bl.GEN_ARMS[0], 1, run_id="r"))[0]
    assert new.replace("_arch_gen.py", "_arch_mtx.py").replace(" --gen-match 0.5 --gen-match-s 0.4", "") == old


def _lock_shell(tmp_path, pod, body, wait="0.6", settle="0.2"):
    text = bl.RUN_LOCK.replace("sleep 100", f"sleep {wait}").replace("sleep 20", f"sleep {settle}").replace("sleep 30", "sleep 0.1")
    return subprocess.Popen(["bash", "-c", f"set -euo pipefail\nHALT=42\nPOD_NAME={pod}\nRUN_ID=r\nOUT={tmp_path}/r\n{text}{body}"],
                            stdout=subprocess.PIPE, text=True)


def test_the_lock_admits_one_pod_and_outlives_a_dead_one(tmp_path):
    a = _lock_shell(tmp_path, "a", "sleep 3\n")
    while not (tmp_path / "r" / "LOCK").exists():
        pass
    b = _lock_shell(tmp_path, "b", "echo trained\n")
    assert b.wait() == 42 and "another pod" in b.stdout.read()
    assert a.wait() == 0 and not (tmp_path / "r" / "LOCK").exists()
    (tmp_path / "r" / "LOCK").write_text("dead 1\n")
    c = _lock_shell(tmp_path, "c", "echo trained\n")
    assert c.wait() == 0 and "trained" in c.stdout.read()


def test_a_failed_attempt_is_still_recorded_with_the_lock():
    s = bl.v2_script(bl.GEN_ARMS[0], 1, run_id="r", lock=True)
    trap = re.search(r"trap '(.*)' EXIT", s)[1]
    r = subprocess.run(["bash", "-c", "set -euo pipefail\nlock_release () { echo released; }\n"
                        "on_exit () { local rc=$?; echo rc=${rc}; }\n" f"trap '{trap}' EXIT\nfalse\n"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout.split() == ["released", "rc=1"]


def _momenta(eta, pt=0.02, mass=0.0):
    eta = np.asarray(eta, dtype=np.float64)
    px, pz = np.full_like(eta, pt), pt * np.sinh(eta)
    return torch.tensor(np.stack([px, 0 * px, pz, np.sqrt(px**2 + pz**2 + mass**2)]), dtype=torch.float32)[None]


@tp.needs_0417
def test_a_particle_along_the_beam_does_not_spoil_the_batch(gen_data, monkeypatch):
    """The failure of both runs 2 in epoch 14 (31 Dec): the rapidity of a particle with eta below about -8.6."""
    from weaver.nn.model.ParticleTransformer import pairwise_lv_fts, to_ptrapphim
    dc, inputs, _, _, _ = _one_batch(gen_data, "R16_Q1_GEN")
    opts = {"num_classes": 17, "fc_params": [(512, 0.1)]}
    net, _ = pv.build_model(str(ROOT / "experiments/MTX/ParT_sophon_arch_gen.py"), dc, opts, {"trunk_init": 11, "head_init": 22})
    fix = type(net).forward.__globals__["finite_rapidity"]
    v = _momenta([-9.7, -8.92, -8.0, -2.0, 0.0, 2.0, 8.92, 9.7])
    w = fix(v)
    assert not torch.isfinite(to_ptrapphim(v, False)[0, 1, :2]).any()
    rap = to_ptrapphim(w, False)[0, 1]
    assert torch.isfinite(rap).all() and (rap[:2] < -6.5).all()
    assert torch.isfinite(pairwise_lv_fts(w[..., None], w[..., None, :])).all()
    assert torch.equal(v[..., 2:], w[..., 2:]) and torch.equal(v[:, :3], w[:, :3])
    # on ordinary jets, bit for bit the network without it; with one such particle, finite only with it
    k = dc.input_names.index("gen_vectors")
    ordinary, spoiled = list(inputs), list(inputs)
    spoiled[k] = inputs[k].clone()
    spoiled[k][0, :, 0] = v[0, :, 1]
    assert torch.equal(fix(inputs[k]), inputs[k])

    def run(x, f):
        monkeypatch.setitem(type(net).forward.__globals__, "finite_rapidity", f)
        n = __import__("copy").deepcopy(net).train()
        torch.manual_seed(5)
        out = n(*x)
        return [o.detach() for o in out], {a: b for a, b in n.state_dict().items() if "running" in a}
    (new, bn_new), (old, bn_old) = run(ordinary, fix), run(ordinary, lambda x: x)
    assert all(torch.equal(a, b) for a, b in zip(new, old)) and all(torch.equal(bn_new[a], bn_old[a]) for a in bn_new)
    (new, bn_new), (old, bn_old) = run(spoiled, fix), run(spoiled, lambda x: x)
    assert all(torch.isfinite(x).all() for x in new) and all(torch.isfinite(x).all() for x in bn_new.values())
    assert torch.isfinite(old[0]).all() and torch.isnan(old[2]).all() and any(torch.isnan(x).any() for x in bn_old.values())


def test_only_the_generator_runs_may_go_on_with_the_repaired_network():
    first = next(iter(pv.GEN_RESUMES))
    a, b = {"seed": 2, "code": {"commit": first}}, {"seed": 2, "code": {"commit": "new"}}
    assert pv.recipe_change(a, b) == ["code"] and pv.recipe_change(a, b, pv.GEN_RESUMES) == []
    assert 'GEN_RESUMES if kind == "genmatch"' in pathlib.Path(pv.__file__).read_text()
    changed = subprocess.run(["git", "-C", str(ROOT), "diff", "--name-only", first, "--", "experiments/MTX/*.py", "configs", "src"],
                             capture_output=True, text=True)
    if changed.returncode:
        pytest.skip("the first commit is not in this clone")
    assert set(changed.stdout.split()) <= {f"experiments/MTX/{f}.py" for f in (
        "ParT_sophon_arch_gen", "pretrain_v2", "find_bad_gen", "catch_bad_gen")}


@pytest.mark.parametrize("log, marks, halts", [
    ("1 ref=old", ["failed-1-e13", "failed-2-e13"], False),                                 # the earlier code's failures
    ("1 ref=old\n3 ref=t", ["failed-1-e13", "failed-2-e13", "failed-3-e13"], False),        # one with this code
    ("1 ref=old\n3 ref=t\n4 ref=t", ["failed-1-e13", "failed-3-e13", "failed-4-e13"], True),
    ("3 ref=t\n4 ref=t", ["failed-3-e12", "failed-4-e13"], False)])
def test_failures_of_the_earlier_code_do_not_stop_the_repaired_run(tmp_path, log, marks, halts):
    s = bl.v2_script(bl.GEN_ARMS[0], 2, run_id="r", lock=True)
    body = s[s.index("SINCE="):s.index("# A NODE FAULT")]
    (tmp_path / "attempts").mkdir()
    (tmp_path / "attempts.log").write_text(log + "\n")
    for m in marks:
        (tmp_path / "attempts" / m).write_text("")
    r = subprocess.run(["bash", "-c", f"set -euo pipefail\nHALT=42\nLAST=13\nREPO_REF=t\nOUT={tmp_path}\n{body}echo goes on\n"],
                       capture_output=True, text=True)
    assert r.returncode == (42 if halts else 0), r.stdout + r.stderr

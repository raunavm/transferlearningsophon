"""The attentive probe at 1e3-1e5 labeled jets (experiments/EVAL/attentive_small.py), its job kinds and its read-out
(gpu_check_points.py): the fit on stored tokens equals attentive_probe.fit's on the same batches, the schedule is the
ledger's (2026-12-22 ~08:44 UTC, A), and a whole run writes files roc_points.attn_logits188 accepts."""
import importlib.util
import json
import pathlib
import types

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _load("attentive_small", "experiments/EVAL/attentive_small.py")
T = _load("_attn_probe_tests", "tests/test_attentive_probe.py")          # its trunk stand-in and batches
B = _load("_jc2bal_small", "scripts/build_jc2bal_jobs.py")
CPU = torch.device("cpu")
QUIET = lambda *s, **k: None        # noqa: E731


def _data(n, seed=4):
    x, mask = T._batch(n=n, seed=seed)
    y = (x[:, 0, 0] > 0).long().numpy() + 2 * (x[:, 1, 0] > 0).long().numpy()
    return {"x": x, "mask": mask}, y.astype(np.int64)


def _args(**kw):
    return types.SimpleNamespace(**{**dict(batch_size=32, seed=1, lr=3e-3, weight_decay=1e-4, trunk_chunk=16), **kw})


def test_the_schedule_is_the_ledgers():
    assert S.UPDATES == 2110 == 10 * -(-862_981 // 4096)
    assert S.CHECKS == (10, 20, 50, 100, 211, 422, 633, 844, 1055, 1266, 1477, 1688, 1899, 2110)
    assert S.SIZES == (1_000, 10_000, 100_000)


def _both_fits():
    """{parameter: largest difference} between attentive_probe.fit and fit_cached after 20 updates on 150 training jets in
    batches of 32 (five a pass, the last of 22), the largest move of a parameter in training, and the two records."""
    cache, y = _data(200)
    cache = {k: v.to(torch.get_default_dtype()) for k, v in cache.items()}
    tr, va, a = np.arange(150), np.arange(150, 200), _args(epochs=4)
    t = T._trunk()
    tap = S.AP.TokenTap(t)
    before = S.AP.state_hash(t)
    out = []
    for cached in (False, True):
        torch.manual_seed(1)
        probe = S.AP.AttentiveProbe(dim=T.C, heads=4, n_classes=T.K)
        start = {k: v.clone() for k, v in probe.state_dict().items()}
        if cached:
            tok, pad = S.cache_tokens(t, tap, cache, ["x", "mask"], 64, 16, CPU)
            rec = S.fit_cached(probe, tok, pad, y, tr, va, a, CPU, updates=20, checks=(5, 10, 15, 20), log=QUIET)
        else:
            rec = S.AP.fit(t, tap, probe, cache, ["x", "mask"], y, tr, va, a, CPU, log=QUIET)
        state = {k: v.clone() for k, v in probe.state_dict().items()}
        bias = state.pop("attn.in_proj_bias")                         # query, key, value
        state.update({f"bias_{n}": v for n, v in zip("qkv", bias.chunk(3))})
        out.append((state, rec))
    assert S.AP.state_hash(t) == before
    (p0, r0), (p1, r1) = out
    diff = {k: float((p0[k] - p1[k]).abs().max()) for k in p0}
    moved = max(float((p0[k] - start[k]).abs().max()) for k in p0 if k in start)
    assert [c["epoch"] for c in r1["val_curve"]] == [1, 2, 3, 4] and r1["chosen_epoch"] == r0["chosen_epoch"]
    assert (r1["batches_per_pass"], r1["batch_size_used"], r1["last_batch_of_a_pass"]) == (5, 32, 22)
    assert [c["val_accuracy"] for c in r1["val_curve"]] == [c["val_accuracy"] for c in r0["val_curve"]]
    ce = max(abs(x["val_ce"] - z["val_ce"]) for x, z in zip(r0["val_curve"], r1["val_curve"]))
    return diff, moved, ce


def test_the_fit_on_stored_tokens_is_attentive_probes_fit_on_the_same_batches(monkeypatch):
    """In float64, 1e-9 on every parameter (they move by more than 1e-2) and every validation cross-entropy: the same
    batches, order and steps, nothing but rounding between the two."""
    monkeypatch.setattr(S.AP.TokenTap, "_hook", lambda self, _m, args, kw: setattr(
        self, "buf", S.AP.batch_first(args[0], kw["padding_mask"], kw["x_cls"])))        # as it is, without .float()
    torch.set_default_dtype(torch.float64)
    try:
        diff, moved, ce = _both_fits()
    finally:
        torch.set_default_dtype(torch.float32)
    assert moved > 1e-2 and max(diff.values()) < 1e-9 and ce < 1e-9, (diff, moved, ce)


def test_the_fit_on_stored_tokens_in_the_jobs_float32():
    """In float32, 1e-5 but for the attention's key bias: it shifts all scores of a query alike, the softmax ignores it, so
    its gradient is rounding noise, which Adam scales up; it changes no output."""
    diff, _moved, ce = _both_fits()
    key = diff.pop("bias_k")
    assert max(diff.values()) < 1e-5 and ce < 1e-5 and key < 1e-3, (diff, key, ce)


def test_fewer_jets_than_a_batch_train_on_all_of_them_and_the_best_check_is_kept():
    cache, y = _data(60)
    t = T._trunk()
    tok, pad = S.cache_tokens(t, S.AP.TokenTap(t), cache, ["x", "mask"], 64, 16, CPU)
    sizes, step = [], S.AP.train_step
    torch.manual_seed(1)
    probe = S.AP.AttentiveProbe(dim=T.C, heads=4, n_classes=T.K)
    S.AP.train_step = lambda p, o, tk, pd, yy: sizes.append(len(yy)) or step(p, o, tk, pd, yy)
    try:
        rec = S.fit_cached(probe, tok, pad, y, np.arange(40), np.arange(40, 60), _args(batch_size=4096, lr=3e-2), CPU,
                           updates=60, checks=(3, 7, 60), log=QUIET)
    finally:
        S.AP.train_step = step
    assert sizes == [40] * 60 and [c["update"] for c in rec["val_curve"]] == [3, 7, 60]
    ces = [c["val_ce"] for c in rec["val_curve"]]
    assert rec["chosen_update"] == rec["val_curve"][int(np.argmin(ces))]["update"]
    ce, _ = S.validate(probe, tok, pad, torch.from_numpy(y), np.arange(40, 60), 7, CPU)
    assert ce == pytest.approx(min(ces), rel=1e-5)                    # the probe left at the kept check
    with pytest.raises(SystemExit):
        S.fit_cached(probe, tok, pad, y, np.arange(40), np.arange(0), _args(), CPU, updates=60, checks=(60,), log=QUIET)


def test_the_real_trunks_stored_tokens_are_the_ones_a_shuffled_batch_reads():
    pytest.importorskip("weaver")
    from weaver.utils.data.config import DataConfig
    ex = _load("extract_features", "experiments/EVAL/extract_features.py")
    dc = DataConfig.load(str(ROOT / "configs/data/JetClassII_massreg.yaml"), load_observers=True)
    torch.manual_seed(0)
    model = S.AP.freeze(ex.build_model(dc, 1))
    args = ex.synthetic_batch(dc, 6, CPU)
    keep = (torch.arange(args[0].shape[-1])[None, :] < torch.tensor([3, 40, 7, 100, 20, 9])[:, None]).float()
    args = [a * keep.unsqueeze(1) for a in args[:-1]] + [keep.unsqueeze(1)]
    names = list(dc.input_names)
    tap = S.AP.TokenTap(model)
    for _ in range(6):                                                # past the trimmer's five warm-up calls
        S.AP.trunk_tokens(model, tap, args, 6)
    tok, pad = S.cache_tokens(model, tap, dict(zip(names, args)), names, 4, 2, CPU)
    order = np.array([4, 0, 5, 1])
    (got, gpad, _), = S.batches(tok, pad, torch.arange(6), order, 4, CPU)
    want, wpad = S.AP.trunk_tokens(model, tap, [a[torch.from_numpy(order)] for a in args], 3)
    assert got.shape == want.shape == (4, 40, 128) and torch.equal(gpad, wpad)
    assert torch.allclose(got, want, atol=1e-5)


def test_a_whole_run_writes_what_the_stored_read_out_reads_and_skips_finished_sizes(tmp_path, monkeypatch):
    cfg = pytest.importorskip("weaver.utils.data.config")
    wide = _load("_attn_probe_tests_wide", "tests/test_attentive_probe.py")
    wide.C = S.AP.WIDTH
    trunk = wide._trunk()
    monkeypatch.setattr(cfg.DataConfig, "load", lambda *a, **k: types.SimpleNamespace(input_names=["x", "mask"], label_names=["y"]))
    fake_ex = types.SimpleNamespace(strict_fp32=lambda: {}, build_model=lambda dc, k: trunk, device_name=str,
                                    load_trunk_or_die=lambda *a: {"sha256": "0"})
    fake_xv = types.SimpleNamespace(HEADLESS_TAGS=(), resolve_checkpoints=lambda d, c: [("best70", d / "c.pt")])
    monkeypatch.setattr(S.AP, "_load", lambda name, rel: {"extract_v2": fake_xv, "extract_features": fake_ex}[name])
    reads = []

    def read_all(files, data_config, names, label_name):
        n = int(str(files[0]).split("_N")[1].split("_")[0])
        reads.append(n)
        x, mask = wide._batch(n=n, seed=n)
        return {"x": x, "mask": mask}, np.random.default_rng(n).integers(0, 188, n)

    y = np.tile(np.arange(188), 3)
    x, mask = wide._batch(n=y.size, seed=9)
    monkeypatch.setattr(S.AP, "read_all", read_all)
    monkeypatch.setattr(S.AP, "loader", lambda files, dc, b: [({"x": x[i:i + 200], "mask": mask[i:i + 200]},
                                                               {"y": torch.from_numpy(y[i:i + 200])}, {}) for i in (0, 200, 400)])
    np.save(tmp_path / "labels.npy", y.astype(np.int16))
    argv = ["--model", "mtx-r16q1-s1", "--run-dir", str(tmp_path), "--num-classes", "17", "--checkpoint", "best70",
            "--train", "train_N{n}_s1.parquet", "--test", "test.parquet", "--check-labels", str(tmp_path / "labels.npy"),
            "--out-root", str(tmp_path / "out")]
    assert S.main([*argv, "--sizes", "100"]) == 0
    assert S.main([*argv, "--sizes", "100", "150"]) == 0 and reads == [100, 150]
    assert S.main([*argv, "--sizes", "100", "150"]) == 0 and reads == [100, 150]
    m = json.loads((tmp_path / "out/N150/mtx-r16q1-s1/metrics.json").read_text())
    n_val = int((np.random.default_rng([1, 1]).random(150) < 0.1).sum())
    assert (m["n_train"], m["n_val"], m["n_nominal"]) == (150 - n_val, n_val, 150)      # attentive_probe.py's hold-out
    assert [c["update"] for c in m["val_curve"]] == list(S.CHECKS) and m["recipe"]["epochs"] == 2110
    # every key of attentive_probe.py's metrics.json is here
    src = (ROOT / "experiments/EVAL/attentive_probe.py").read_text().split("doc = {")[1].split("tmp = a.out")[0]
    keys = {k for k in ("model", "readout", "run_dir", "checkpoint_tag", "checkpoint", "checkpoint_sha256", "checkpoint_format",
                        "num_classes", "num_reg", "data_config", "train_file", "test_file", "recipe", "probe_parameters",
                        "trunk_state_sha256", "trunk_unchanged", "n_read", "n_train", "n_val", "n_test", "test_accuracy",
                        "test_label188_sha256", "labels_checked_against", "timing", "device", "gpu", "tf32", "torch",
                        "script_sha256") if f'"{k}"' in src}
    assert len(keys) == 29 and keys | {"val_curve", "chosen_epoch", "val_ce_chosen", "val_accuracy_chosen"} <= set(m)
    pytest.importorskip("sklearn")
    P = _load("gpu_check_points", "experiments/EVAL/gpu_check_points.py")
    p = P.small_point(tmp_path / "out", 150, "mtx-r16q1-s1")
    assert p["accuracy"] == m["test_accuracy"] and p["n_cc"] == 3 and 0 <= p["bb_eff_at_1pct_cc"] <= 1
    # a wrong test order is refused
    np.save(tmp_path / "labels.npy", y[::-1].astype(np.int16))
    with pytest.raises(SystemExit, match="not the same jets"):
        S.main([*argv, "--sizes", "120"])


def test_the_read_out_takes_the_stored_curves_numbers():
    pytest.importorskip("sklearn")
    P = _load("gpu_check_points", "experiments/EVAL/gpu_check_points.py")
    grid = [0.5, 0.9]
    c = {"eps_s_at_eps_b_0.01": 0.97, "rejection": [None, 250.0], "n_bkg_pass": [0, 20], "n_background": 5000}
    p = P.point(c, grid, 0.4)
    assert p == {"accuracy": 0.4, "bb_eff_at_1pct_cc": 0.97, "cc_rejection_at_90pct_bb": 250.0,
                 "cc_passing_at_90pct_bb": 20, "n_cc": 5000}
    s = P.summary({"a": p, "b": {**p, "accuracy": 0.5}})
    assert s["accuracy"] == pytest.approx([0.45, 0.5**0.5 / 10]) and s["cc_passing_at_90pct_bb_summed"] == 40
    assert "cc_rejection_at_90pct_bb" not in P.summary({"a": {**p, "cc_rejection_at_90pct_bb": None}})
    P.same(p, {**p, "accuracy": 0.4 + 1e-12}, "x")
    for bad in ({**p, "accuracy": 0.401}, {**p, "cc_rejection_at_90pct_bb": None}):
        with pytest.raises(SystemExit):
            P.same(p, bad, "x")


def test_the_job_specs(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    B.main(["--tag", "mtx-s9.99", "--parallelism", "3", "attn-small-first", "attn-small", "attn-small-43",
            "points-attn-small", "points-fresh-cls"])
    want = {"jc2bal-attnsmall-first-raunav": ["mtx-r16q1-s1"],
            "jc2bal-attnsmall-raunav": ["mtx-l188-s1", "mtx-l188-s2", "mtx-l188-s3", "mtx-r16q1-s2", "mtx-r16q1-s3",
                                        "initbn-s1", "initbn-s2", "initbn-s3"],
            "jc2bal-attnsmall-43-raunav": ["mtx-r42q1-s1", "mtx-r42q1-s2", "mtx-r42q1-s3"]}
    launch = B._launch()
    full = B.attn_spec("mtx-s9.99", 1, "48Gi")[1]
    for name, models in want.items():
        d = yaml.safe_load((tmp_path / f"job-{name}.yaml").read_text())
        s = d["spec"]
        assert d["metadata"]["name"] == name and s["completions"] == len(models) and s["backoffLimitPerIndex"] == 1
        pod = s["template"]["spec"]
        sh = pod["containers"][0]["args"][0]
        assert pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == "1"
        for m in models:                                            # the full-size job's checkpoint and output layer
            line = next(x for x in full.splitlines() if f"MODEL={m};" in x).split(") ", 1)[1]
            assert line in sh
        assert sh.count("MODEL=mtx-") + sh.count("MODEL=initbn-") == len(models)
        ex = {e["key"]: e for e in pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
              ["nodeSelectorTerms"][0]["matchExpressions"]}
        assert ex["nvidia.com/gpu.product"]["values"] == list(launch.V2_FT_GPU)
        assert ex["kubernetes.io/hostname"]["values"] == list(launch.V2_BAD_NODES + launch.V2_LATER_BAD_NODES)
        assert "--train /data/finetune/jc2_bal/train_N{n}_s1.parquet" in sh and "-le 90 ]" in sh
        assert "--out-root /data/results/eval/v2_attn_small ||" in sh and "v2_attn/" not in sh
    for what in ("attn-small", "fresh-cls"):
        d = yaml.safe_load((tmp_path / f"job-gpu-check-points-{what}-raunav.yaml").read_text())
        assert "nvidia.com/gpu" not in d["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
    assert "gpu.product" not in full                                # the launched kinds' text does not move

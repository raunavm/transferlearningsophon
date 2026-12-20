"""The self-supervised smoke (user 18 Dec): its gate script, the label-free validation baselines and the job specs."""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


gate = _load("_mpm_smoke_gate", ROOT / "experiments" / "MTX" / "mpm_smoke_gate.py")


def test_rejection_at_ninety_percent_signal_efficiency():
    sig = np.arange(100, dtype=float)             # threshold keeps the top 90 signal scores: >= 9.9
    bkg = np.concatenate([np.full(95, -1.0), np.full(5, 50.0)])
    assert gate.rej_at(sig, bkg) == pytest.approx(20.0)
    assert gate.rej_at(sig, np.full(10, -5.0)) == float("inf")


def _run(tmp, name, shas, val):
    d = tmp / name
    (d / "metrics").mkdir(parents=True)
    for e, sha in enumerate(shas):
        (d / "metrics" / f"epoch-{e:03d}.json").write_text(json.dumps({"stream_sha256": sha, "val": val}))
    (d / "metrics" / "grad_diag-000.json").write_text("{}")      # not an epoch record
    return d


def _feats(tmp, informative):
    rng = np.random.default_rng(0)
    for split, n in (("train", 3000), ("test", 2000)):
        y = rng.integers(0, 4, n)
        x0 = rng.normal(size=(n, 8))
        for tag, good in (("bestval", informative), ("init", False)):
            d = tmp / "f" / split / tag
            d.mkdir(parents=True)
            x = x0.copy()                       # an uninformative model scores exactly as the untrained one
            if good:
                x[np.arange(n), y] += 3.0
            np.save(d / "pooled.npy", x.astype(np.float16))
            np.save(d / "label188.npy", y)
    return tmp / "f"


VAL = {"gate_l1_model": 0.4, "gate_l1_mean_predictor": 0.7, "gate_l1_median_predictor": 0.6, "id_acc": 0.8,
       "id_majority_share": 0.5, "loss": 1.0, "gate_l1_model_per_feature": [0.4] * 11,
       "gate_l1_median_per_feature": [0.6] * 11}


def test_the_gates_pass_on_a_model_that_learned_and_a_matching_stream(tmp_path):
    pytest.importorskip("sklearn")
    run = _run(tmp_path, "run", ["a", "b"], VAL)
    ref = _run(tmp_path, "ref", ["a", "b", "c"], VAL)
    res = gate.gates(run, _feats(tmp_path, True), ref)
    assert res["all_pass"], res


@pytest.mark.parametrize("what", ["l1", "d0", "dz", "id", "stream", "probe"])
def test_each_gate_fails_on_its_own(tmp_path, what):
    pytest.importorskip("sklearn")
    val = dict(VAL)
    if what == "l1":
        val["gate_l1_model"] = 0.65                     # above the median predictor, below the mean predictor
    if what in ("d0", "dz"):                            # kinematics learned, one impact parameter at the median
        per = [0.4] * 11
        per[gate.CONT_NAMES.index("part_" + what)] = 0.6
        val["gate_l1_model_per_feature"] = per
    if what == "id":
        val["id_acc"] = 0.4
    run = _run(tmp_path, "run", ["a", "x" if what == "stream" else "b"], val)
    ref = _run(tmp_path, "ref", ["a", "b"], VAL)
    res = gate.gates(run, _feats(tmp_path, what != "probe"), ref)
    key = {"l1": "reconstruction", "d0": "reconstruction", "dz": "reconstruction", "id": "particle_id",
           "stream": "stream", "probe": "pooled_probes"}[what]
    assert not res[key]["pass"] and not res["all_pass"]


def test_validation_records_the_label_free_baselines():
    torch = pytest.importorskip("torch")
    pv = _load("_pretrain_v2_gate", ROOT / "experiments" / "MTX" / "pretrain_v2.py")
    obj = pv.Objective.__new__(pv.Objective)
    obj.kind = "mpm"
    t = torch.tensor([[0.0], [2.0], [4.0]])
    acc = {"loss": torch.tensor(3.0, dtype=torch.float64), "loss_l1": torch.tensor(1.0, dtype=torch.float64),
           "loss_ce": torch.tensor(2.0, dtype=torch.float64), "id_correct": torch.tensor(6), "n_drop": 10,
           "batches": 2, "n": 4, "id_counts": torch.tensor([7.0, 2.0, 1.0], dtype=torch.float64),
           "id_hits": torch.tensor([7.0, 1.0, 0.0], dtype=torch.float64),
           "gate_t": [t], "gate_p": [torch.tensor([[1.0], [2.0], [3.0]])]}
    v = obj.val_summary(acc)
    assert v["gate_l1_model"] == pytest.approx(2 / 3) and v["gate_l1_mean_predictor"] == pytest.approx(4 / 3)
    assert v["gate_l1_median_predictor"] == pytest.approx(4 / 3) and v["gate_l1_median_per_feature"] == [
        pytest.approx(4 / 3)]
    assert v["id_recall_per_class"] == [pytest.approx(1.0), pytest.approx(0.5), pytest.approx(0.0)]
    assert v["id_majority_share"] == pytest.approx(0.7) and v["id_acc"] == pytest.approx(0.6)
    assert v["gate_rows"] == 3 and v["loss"] == pytest.approx(1.5)


def test_the_smoke_specs():
    sys.path.insert(0, str(ROOT / "scripts"))
    L = _load("_mtx_launch_smoke", ROOT / "scripts" / "build_mtx_launch.py")
    specs = L.v2_mpm_smoke_specs("sometag")
    assert sorted(specs) == ["job-mtx2-smoke-mpm-lr1em3-raunav.yaml", "job-mtx2-smoke-mpm-lr5em4-raunav.yaml"]
    for fn, text in specs.items():
        rate = "5e-4" if "5em4" in fn else "1e-3"
        assert f"--start-lr {rate} " in text and text.count("--start-lr") == 1
        assert "--mpm --mpm-mask-rate 0.40" in text and "ParT_sophon_arch_mpm.py" in text
        assert "--num-epochs 2 " in text and "--samples-per-epoch 10240000" in text and "--seed ${SEED}" in text
        assert "CEIL=90; [" in text and "|| CEIL=90" in text           # the user's storage line, never above
        assert text.count("extract_v2.py") == 2 and "mpm_smoke_gate.py" in text
        assert "smoke_gate.txt || exit 42" in text and "--reference /data/results/mtx_v2/mtx-l188-s1" in text
        assert "--out /workspace/gate_features/test " in text and "--features /workspace/gate_features " in text
        assert "suspend: true" not in text and "-raunav" in fn


def test_the_three_seed_specs():
    sys.path.insert(0, str(ROOT / "scripts"))
    L = _load("_mtx_launch_seeds", ROOT / "scripts" / "build_mtx_launch.py")
    specs = L.v2_mpm_seed_specs("sometag", "5e-4")
    assert sorted(specs) == [f"job-mtx2-mpm-s{r}-raunav.yaml" for r in (1, 2, 3)]
    for r in (1, 2, 3):
        text = specs[f"job-mtx2-mpm-s{r}-raunav.yaml"]
        assert f"RUN_ID=mtx-mpm-s{r}\n" in text and f"SEED={r}\n" in text
        assert "--num-epochs 80 " in text and "--start-lr 5e-4 " in text and "--mpm --mpm-mask-rate 0.40" in text
        assert "CEIL=90; [" in text and "|| CEIL=90" in text and "suspend: true" not in text
    with pytest.raises(SystemExit):
        L.v2_mpm_seed_specs("sometag", "3e-4")          # only a rate the smoke checked


def test_flavor_third_run_specs():
    sys.path.insert(0, str(ROOT / "scripts"))
    L = _load("_mtx_launch_flav", ROOT / "scripts" / "build_mtx_launch.py")
    specs = L.v2_flav_third_specs("sometag")
    assert sorted(specs) == [f"job-mtx2-flavf{x}-s3-raunav.yaml" for x in ("0", "1", "1r")]
    for x in ("0", "1", "1r"):
        text = specs[f"job-mtx2-flavf{x}-s3-raunav.yaml"]
        assert f"RUN_ID=mtx-flavf{x}-s3\n" in text and "SEED=3\n" in text and "--mpm" not in text
        assert "--num-epochs 80 " in text and "CEIL=90; [" in text and "|| CEIL=90" in text


def test_the_gate_names_the_decoders_targets_in_order():
    pytest.importorskip("torch")
    import yaml
    mpm = _load("_mpm_groups", ROOT / "experiments" / "MTX" / "mpm.py")
    names = [v[0] for v in yaml.safe_load((ROOT / "configs/arms/L188.yaml").read_text())["inputs"]["pf_features"]["vars"]]
    cont = mpm.feature_groups(names)[0]
    assert tuple(names[i] for i in cont) == gate.CONT_NAMES


def test_validation_samples_across_the_set_and_a_nonfinite_loss_retries():
    src = (ROOT / "experiments" / "MTX" / "pretrain_v2.py").read_text()
    assert "tc[::MPM_GATE_STRIDE][:k]" in src and "pc[::MPM_GATE_STRIDE][:k]" in src
    assert 'if not math.isfinite(val["loss"]):' in src


# ------------------------------------------------------------------ the flow-matching model (option H, 19 Dec)
def _cfm_val(**change):
    diag = {n: {"ce_nats": 1.0, "marginal_entropy_nats": 1.5, "cond_entropy_pt_decile_nats": 1.2, "rows": 100,
                "bins": 32} for n in gate.CFM_TARGETS}
    # medians tie (mostly prompt tracks), means order: the gate reads the means (audit S3); n per flavour as the
    # smoke samples them (every 16th masked charged QCD track, up to 300,000), so sigma_f = 0.25 / sqrt(n) ~ 0.0035
    samples = {f: {"n": 5000, "sample_abs_d0_mean": m, "true_abs_d0_mean": m, "sample_abs_d0_median": 0.05,
                   "true_abs_d0_median": 0.05} for f, m in zip(gate.FLAVOURS, (0.140, 0.124, 0.090, 0.079))}
    val = {"loss": 1.0, "id_acc": 0.8, "id_majority_share": 0.5, "id_recall_per_class": [0.8] * 8, "diag": diag,
           "gate_samples": samples, "seconds": 600.0}
    val.update(change)
    return val


def _cfm_run(tmp, name, shas, val, seconds=6888.0, device="Tesla V100-SXM2-32GB"):
    d = tmp / name
    (d / "metrics").mkdir(parents=True)
    for e, sha in enumerate(shas):                   # device as torch.cuda.get_device_name writes it
        (d / "metrics" / f"epoch-{e:03d}.json").write_text(json.dumps(
            {"stream_sha256": sha, "val": val, "train": {"seconds": seconds}, "device": device}))
    return d


def _cfm_feats(tmp, informative=True, ip_matters=True):
    """bestval and init as _feats; bestval.mqg (impact-parameter inputs zeroed) keeps less of the X->bb / X->cc
    information when the model uses them, all of it when it does not. bestval's signal is weaker than _feats' so that
    its Rej90 stays finite (~5, as measured) and g4's binomial uncertainty is defined."""
    f = _feats(tmp, informative)
    rng = np.random.default_rng(1)
    for split in ("train", "test"):
        y = np.load(f / split / "bestval" / "label188.npy")
        if informative:
            x = np.load(f / split / "init" / "pooled.npy").astype(np.float64)
            x[np.arange(len(y)), y] += 1.5
            np.save(f / split / "bestval" / "pooled.npy", x.astype(np.float16))
        x = rng.normal(size=(len(y), 8))
        for tag, shift in (("bestval.mqg", 0.6 if ip_matters else None), ("init.mqg", 0.0)):
            d = f / split / tag
            d.mkdir(parents=True)
            xx = np.load(f / split / "bestval" / "pooled.npy").astype(np.float64) if shift is None else x.copy()
            if shift:
                xx[np.arange(len(y)), y] += shift
            np.save(d / "pooled.npy", xx.astype(np.float16))
            np.save(d / "label188.npy", y)
    return f


CFM_KW = dict(n_epochs=2, cap=940.0, other_gpu_h=387.3, arm_epochs=240)


def test_the_flow_matching_gates_pass_on_a_model_that_learned(tmp_path):
    pytest.importorskip("sklearn")
    run = _cfm_run(tmp_path, "run", ["a", "b"], _cfm_val())
    ref = _cfm_run(tmp_path, "ref", ["a", "b", "c"], _cfm_val())
    res = gate.cfm_gates(run, _cfm_feats(tmp_path), ref, **CFM_KW)
    assert res["all_pass"], res
    assert res["cost"]["e"] == pytest.approx(2.08) and res["cost"]["projection_gpu_h"] == pytest.approx(240 * 2.08 + 387.3)
    per = res["reconstruction"]["per_target"]
    assert per["abs_d0"]["baseline"] == "cond_entropy_pt_decile_nats" and per["abs_d0"]["gain_nats"] == pytest.approx(0.2)
    assert per["d0"]["baseline"] == "marginal_entropy_nats" and per["d0"]["gain_nats"] == pytest.approx(0.5)
    assert all("cond_entropy_pt_decile_nats" in v and "marginal_entropy_nats" in v for v in per.values())
    fo = res["flavour_order"]
    assert fo["true_order_holds"] and fo["strict_order_pass"] and fo["sample_mean_abs_d0"]["bb"] == pytest.approx(0.140)
    r = fo["rule"]                                  # user 20 Dec rule (3a): heavy = n-weighted mean of bb and b
    assert r["heavy_mean"] == pytest.approx(0.132) and r["heavy_minus_light"] == pytest.approx(0.053)
    assert r["heavy_minus_light_sigma"] == pytest.approx(np.hypot(0.25 / np.sqrt(10000), 0.25 / np.sqrt(5000)))
    assert r["adjacent"]["c-light"]["sigma"] == pytest.approx(0.25 * np.sqrt(2 / 5000)) and not r["inverted_beyond_2_sigma"]
    ipz = res["pooled_probes"]["ip_zeroed"]
    assert ipz["pass"] and ipz["drop"] > ipz["drop_untrained"] and ipz["drop"] > 2 * ipz["sigma"]
    assert set(ipz["counts"]) == {"model", "model_ip_zeroed", "untrained", "untrained_ip_zeroed"}
    assert res["cost"]["devices_recorded"] and set(res["cost"]["devices"].values()) == {"Tesla V100-SXM2-32GB"}


@pytest.mark.parametrize("what", ["abs_dz", "abs_d0_pt", "d0", "order", "heavy_light", "missing_flavour", "id", "probe",
                                  "ip_unused", "stream", "cost", "no_device"])
def test_each_flow_matching_gate_fails_on_its_own(tmp_path, what):
    pytest.importorskip("sklearn")
    val = _cfm_val()
    if what in ("abs_dz", "d0"):                       # one target no better than its marginal
        val["diag"][what]["ce_nats"] = 1.6
    if what == "abs_d0_pt":                            # |d0| beats its marginal, not what the pT decile predicts
        val["diag"]["abs_d0"]["cond_entropy_pt_decile_nats"] = 0.95
    if what == "order":                                # c above b by 0.016 > 2 sigma (0.0099); heavy - light still large
        val["gate_samples"]["c"]["sample_abs_d0_mean"] = 0.14
    if what == "heavy_light":                          # ordered, but heavy - light 0.006 < 3 sigma (0.013)
        for f, m in zip(gate.FLAVOURS, (0.086, 0.084, 0.082, 0.079)):
            val["gate_samples"][f]["sample_abs_d0_mean"] = m
    if what == "missing_flavour":
        val["gate_samples"].pop("bb")
    if what == "id":
        val["id_acc"] = 0.4
    run = _cfm_run(tmp_path, "run", ["a", "x" if what == "stream" else "b"], val,
                   seconds=8000.0 if what == "cost" else 6888.0,
                   device=None if what == "no_device" else "Tesla V100-SXM2-32GB")
    ref = _cfm_run(tmp_path, "ref", ["a", "b"], _cfm_val())
    res = gate.cfm_gates(run, _cfm_feats(tmp_path, what != "probe", what != "ip_unused"), ref, **CFM_KW)
    key = {"abs_dz": "reconstruction", "abs_d0_pt": "reconstruction", "d0": "reconstruction", "order": "flavour_order",
           "heavy_light": "flavour_order", "missing_flavour": "flavour_order", "id": "particle_id", "probe": "pooled_probes",
           "ip_unused": "pooled_probes", "stream": "stream", "cost": "cost", "no_device": "cost"}[what]
    assert not res[key]["pass"] and not res["all_pass"]
    assert all(res[k]["pass"] for k in gate.CFM_GATES if k != key), {k: res[k]["pass"] for k in gate.CFM_GATES}


def test_g2_passes_an_inversion_within_two_sigma_and_records_the_strict_order(tmp_path):
    """User 20 Dec (3a): c above b by 0.004 (< 2 sigma = 0.0099) is noise, not a failure; the strict order is recorded."""
    pytest.importorskip("sklearn")
    val = _cfm_val()
    val["gate_samples"]["c"]["sample_abs_d0_mean"] = 0.128
    run = _cfm_run(tmp_path, "run", ["a", "b"], val)
    ref = _cfm_run(tmp_path, "ref", ["a", "b"], _cfm_val())
    fo = gate.cfm_gates(run, _cfm_feats(tmp_path), ref, **CFM_KW)["flavour_order"]
    assert fo["pass"] and not fo["strict_order_pass"] and fo["rule"]["adjacent"]["b-c"]["diff"] == pytest.approx(-0.004)
    assert not gate.flavour_rule({f: {"n": 0, "sample_abs_d0_mean": 0.1} for f in gate.FLAVOURS})["pass"]


def _probe(rej, k, n):
    return {"rej90_bb_vs_cc": rej, "n_bkg_pass": k, "n_bkg": n, "rej90_sigma": gate.rej_sigma(k, n)}


def test_rejection_counts_and_their_binomial_uncertainty():
    sig = np.arange(100, dtype=float)
    bkg = np.concatenate([np.full(95, -1.0), np.full(5, 50.0)])
    assert gate.rej_counts(sig, bkg) == (20.0, 5, 100)
    p = 0.05                                          # Rej = 1/p, sigma = sqrt(p (1 - p) / n) / p^2
    assert gate.rej_sigma(5, 100) == pytest.approx(np.sqrt(p * (1 - p) / 100) / p ** 2)
    assert gate.rej_sigma(0, 100) == float("inf")


def test_the_ip_zeroing_drop_must_beat_the_untrained_drop_and_its_noise():
    """Audit S2 with ~4.8k background jets: Rej90 ~5 rests on ~960 passing jets (sigma ~0.15 each)."""
    n = 4800
    m, u, uz = _probe(5.0, 960, n), _probe(1.5, 3200, n), _probe(1.45, 3310, n)
    big, small = _probe(4.0, 1200, n), _probe(4.9, 980, n)
    res = gate.ip_drop(m, big, u, uz)
    assert res["pass"] and res["n_sigma"] > 2 and res["counts"]["model"] == {"n_bkg_pass": 960, "n_bkg": n}
    assert not gate.ip_drop(m, small, u, uz)["pass"]                       # a drop of 0.1 is within the noise
    assert not gate.ip_drop(m, big, _probe(3.0, 1600, n), _probe(1.8, 2667, n))["pass"]   # untrained drops more
    assert not gate.ip_drop(_probe(float("inf"), 0, n), big, u, uz)["pass"]               # no count, no pass


def test_the_flow_matching_gates_read_exactly_the_smokes_epochs(tmp_path):
    run = _cfm_run(tmp_path, "run", ["a", "b", "c"], _cfm_val())
    with pytest.raises(SystemExit):
        gate.cfm_gates(run, tmp_path, run, **CFM_KW)


def _launch(name, monkeypatch, pin=True):
    sys.path.insert(0, str(ROOT / "scripts"))
    L = _load(name, ROOT / "scripts" / "build_mtx_launch.py")
    monkeypatch.setattr(L, "MPM_CFM_QUANTILES_SHA256", "ab" * 32 if pin else None)
    return L


def test_the_flow_matching_specs_need_the_pinned_table(monkeypatch):
    L = _launch("_mtx_launch_cfm0", monkeypatch, pin=False)
    with pytest.raises(SystemExit):
        L.v2_mpm_cfm_smoke_specs("sometag")
    with pytest.raises(SystemExit):
        L.v2_mpm_cfm_seed_specs("sometag")


def test_the_flow_matching_smoke_is_run_one_stopped_after_its_second_epoch(monkeypatch):
    L = _launch("_mtx_launch_cfm1", monkeypatch)
    specs = L.v2_mpm_cfm_smoke_specs("sometag")
    assert sorted(specs) == ["job-mtx2-mpmcfm-s1-smoke-raunav.yaml"]
    text = specs["job-mtx2-mpmcfm-s1-smoke-raunav.yaml"]
    # any of SSL_GPUS, like the seeds (user 20 Dec); g6 projects on the card measured
    assert all(g in text for g in L.SSL_GPUS) and "--device Tesla" not in text
    assert f"--arm-epochs {L.MPM_CFM_ARM_EPOCHS} 2>&1 | tee" in text      # the gate's command names no device
    assert "RUN_ID=mtx-mpmcfm-s1\n" in text and "SEED=1\n" in text and "--num-epochs 80 " in text
    assert text.count("--stop-after-epoch 1") == 1 and "--start-lr 5e-4 " in text
    assert "--mpm --mpm-mask-rate 0.40" in text and "ParT_sophon_arch_mpm_cfm.py" in text
    assert f"-o cfm_quantiles '\"{L.MPM_CFM_QUANTILES}\"'" in text and "-o cfm_quantiles_sha256 '\"" + "ab" * 32 in text
    assert "CEIL=90; [" in text and "|| CEIL=90" in text and "suspend: true" not in text
    assert 'value: "us-west"' in text
    assert text.count("extract_v2.py") == 2 and text.count("--checkpoints bestval init --variants mqg") == 2
    assert "mpm_smoke_gate.py --cfm " in text and "--epochs 2 --cap 1000 --other-gpu-h 392.8 --arm-epochs 240" in text
    assert "smoke_gate.txt || exit 42" in text and "smoke_gpu.csv" in text


def test_the_flow_matching_seeds_resume_run_one_only_after_its_gates(monkeypatch):
    L = _launch("_mtx_launch_cfm2", monkeypatch)
    specs = L.v2_mpm_cfm_seed_specs("sometag")
    assert sorted(specs) == [f"job-mtx2-mpmcfm-s{r}-raunav.yaml" for r in (1, 2, 3)]
    for r in (1, 2, 3):
        text = specs[f"job-mtx2-mpmcfm-s{r}-raunav.yaml"]
        assert f"RUN_ID=mtx-mpmcfm-s{r}\n" in text and f"SEED={r}\n" in text and "--num-epochs 80 " in text
        assert "--stop-after-epoch" not in text and "ParT_sophon_arch_mpm_cfm.py" in text
        gate = "mtx-mpmcfm-s1" if r == 1 else "mtx-mpmcfm-s1-smoke1"            # user 20 Dec 2e
        assert f"/data/results/mtx_v2/{gate}/smoke_gate.json" in text and "get('all_pass') is True" in text
        assert text.count("smoke_gate.json") == 2                             # the check and its FATAL message
        assert "CEIL=90; [" in text and 'value: "us-west"' in text and all(g in text for g in L.SSL_GPUS)
    assert sorted(L.v2_mpm_cfm_seed_specs("sometag", runs=(1,))) == ["job-mtx2-mpmcfm-s1-raunav.yaml"]


def test_the_quantile_fit_job_is_a_small_cpu_job_below_the_storage_line():
    sys.path.insert(0, str(ROOT / "scripts"))
    L = _load("_mtx_launch_cfm3", ROOT / "scripts" / "build_mtx_launch.py")
    name, text = L.v2_cfm_quantile_spec("sometag")
    assert name == "mtx2-cfm-quantiles-raunav" and f"name: {name}\n" in text
    assert "backoffLimit: 1\n" in text and "nvidia.com/gpu" not in text
    assert 'requests: { memory: "16Gi", cpu: "4"' in text and 'limits:   { memory: "16Gi", cpu: "4"' in text
    assert 'values: ["us-west"]' in text and '[ "${USE}" -le 90 ]' in text
    assert "cfm_quantiles.py fit " in text and "cfm_quantiles.py precheck " in text and "sha256sum " in text
    # each step skips when its output exists: a rerun after a failed precheck redoes only the precheck (audit N3)
    for out, step in ((L.MPM_CFM_QUANTILES, "fit"), (L.MPM_CFM_ENDS, "ends"), (L.MPM_CFM_PRECHECK, "precheck")):
        assert f"[ -f {out} ] || PYTHONUNBUFFERED=1 python3 experiments/MTX/cfm_quantiles.py {step} " in text
    assert text.index("cfm_quantiles.py fit ") < text.index("cfm_quantiles.py ends ") < text.index("precheck ")
    assert "kind: ConfigMap" not in text and "Secret" not in text

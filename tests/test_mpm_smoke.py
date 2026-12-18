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

"""The control of ledger 2026-12-22 ~08:44 UTC, B: a supervised checkpoint fine-tuned with a fresh class token, class-attention
blocks and final norm (mpm_init.py --supervised, build_ft_budget_jobs.fresh_cls_cells), the self-supervised model's rule."""
import importlib.util
import json
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("_bfb_fresh", "scripts/build_ft_budget_jobs.py")
MI = _load("_mpm_init_fresh_cls", "experiments/FT/mpm_init.py")
SC = _load("_smoke_checks_fresh_cls", "experiments/FT/smoke_checks.py")
NET, CFG = str(ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"), str(ROOT / "configs/finetune/JetClassII_L188_noweight.yaml")


@pytest.fixture(scope="module")
def ckpt():
    """(torch, a supervised 17-class checkpoint, the same trunk in a masked-particle-modelling checkpoint's layout)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver")
    torch.manual_seed(5)
    sup = {k: v.clone() for k, v in SC.build_network(NET, CFG, 17).state_dict().items()}
    ssl = {"trunk." + k: v for k, v in sup.items() if not k.startswith("mod.fc.")}
    ssl["decoder.proj.weight"] = torch.zeros(4, 4)
    return torch, sup, ssl


def test_the_default_still_refuses_a_supervised_checkpoint_and_the_option_a_self_supervised_one(ckpt):
    _, sup, ssl = ckpt
    with pytest.raises(SystemExit, match="not a masked-particle"):
        MI.convert(sup)
    with pytest.raises(SystemExit, match="takes a supervised checkpoint"):
        MI.convert(ssl, supervised=True)
    with pytest.raises(SystemExit, match="takes a supervised checkpoint"):
        MI.convert({k: v for k, v in sup.items() if not k.startswith("mod.fc.")}, supervised=True)
    with pytest.raises(SystemExit, match="neither kept nor known-untrained"):
        MI.convert({**sup, "mod.extra.weight": sup["mod.norm.weight"]}, supervised=True)
    lost = next(k for k in sup if k.startswith("mod.blocks.3."))
    with pytest.raises(SystemExit, match="kept 193"):
        MI.convert({k: v for k, v in sup.items() if k != lost}, supervised=True)


def test_the_two_paths_write_the_same_file_from_the_same_trunk(ckpt):
    torch, sup, ssl = ckpt
    a, b = MI.convert(sup, supervised=True), MI.convert(ssl)
    assert list(a) == list(b) and len(a) == 194 and all(torch.equal(a[k], b[k]) for k in a)


def test_exactly_the_39_tensors_differ_from_the_stored_cells_start(ckpt):
    """The network a stored cell trains from (the whole trunk loaded) against the control's, both built at the
    fine-tuning seed: only the class token, the class-attention blocks and the final norm differ; they are the seed's
    own initialization; the output layer starts the same."""
    torch, sup, _ = ckpt

    def start(state):
        torch.manual_seed(1)
        net = SC.build_network(NET, CFG, 188)
        fresh = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v for k, v in state.items() if not k.startswith("mod.fc.")}, strict=False)
        return net.state_dict(), fresh

    stored, fresh = start(sup)
    control, _ = start(MI.convert(sup, supervised=True))
    reset = {k for k in stored if k.startswith(MI.FRESH)}
    assert len(reset) == 39 and list(stored) == list(control) and len(stored) == 237
    assert all(torch.equal(stored[k], control[k]) for k in stored if k not in reset)
    assert all(torch.equal(control[k], fresh[k]) and torch.equal(stored[k], sup[k]) for k in reset)
    # those a random draw fills differ in value; norm weights (ones) and zero biases can start equal to the source here
    # because the stand-in checkpoint is itself untrained
    assert not torch.equal(stored["mod.cls_token"], control["mod.cls_token"])
    moved = {k: v + 1 if v.is_floating_point() else v for k, v in sup.items()}
    stored, _ = start(moved)
    control, _ = start(MI.convert(moved, supervised=True))
    assert {k for k in stored if not torch.equal(stored[k], control[k])} == reset


def test_the_converter_and_the_pre_training_check_from_the_command_line(ckpt, tmp_path):
    torch, sup, _ = ckpt
    src, out, rec = tmp_path / "l188-s1.pt", tmp_path / "l188-s1.trunk.pt", tmp_path / "fresh_check.json"
    torch.save(sup, src)
    with pytest.raises(SystemExit):
        MI.main(["--src", str(src), "--out", str(out)])
    assert not out.exists()
    assert MI.main(["--supervised", "--src", str(src), "--out", str(out)]) == 0
    doc = json.loads(pathlib.Path(str(out) + ".json").read_text())
    assert (doc["kept_tensors"], doc["fresh_tensors"], doc["supervised_source"]) == (194, 39, True)
    argv = ["fresh-check", "--src", str(src), "--trunk", str(out), "--network", NET, "--data-config", CFG, "--num-classes",
            "188", "--fresh-prefix", "mod.cls_token", "mod.cls_blocks.", "mod.norm.", "--expect-fresh", "39", "--out", str(rec)]
    assert SC.main([*argv, "--src-prefix", ""]) == 0
    r = json.loads(rec.read_text())
    assert (r["converted"], r["fresh"], r["head"], r["values_equal_source"]) == (194, 39, 4, True)
    with pytest.raises(SystemExit, match="FAIL fresh-check"):           # the self-supervised default prefix is not this file's
        SC.main(argv)


def test_the_cells_are_the_papers_with_only_the_flag_and_the_folder_changed():
    paper = B.paper_cells("jc2b", 1_000_000)
    cells = B.fresh_cls_cells()
    assert [c["init"] for c in cells] == ["l188-s1", "r16q1-s1", "l188-s2", "l188-s3", "r16q1-s2", "r16q1-s3"]
    by = {c["init"]: c for c in B.paper_fixed_cells() if (c["task"], c["n"]) == ("jc2b", 1_000_000)}
    for c in cells:
        ref = by[c["init"]]
        assert {k for k in c if c.get(k) != ref.get(k)} == {"freshcls", "out"} and c["lr"] == "1e-4" and c["mult"] == "50.0"
        assert c["out"] == f"/data/results/ft_v2/fresh_cls/leg_jc2b/{c['init']}/N1000000/s1"
        assert c["out"] not in paper.values()


def test_the_small_control_changes_only_the_flag_the_folder_and_the_outputs_kept():
    """User 27 Dec: run 1 of 188 and 17 classes at 1,000 and 10,000 jets, at each row's recorded rate."""
    cells = B.fresh_cls_small_cells()
    assert [(c["init"], c["n"], c["lr"]) for c in cells] == [
        ("l188-s1", 1_000, "1e-2"), ("r16q1-s1", 1_000, "1e-2"), ("l188-s1", 10_000, "1e-3"), ("r16q1-s1", 10_000, "1e-3")]
    paper = [c for c in B.paper_fixed_cells() + B.sizes_row_cells(with_search=True) if c["task"] == "jc2b" and c["init"]]
    for c in cells:
        ref, = [p for p in paper if (p["init"], p["n"]) == (c["init"], c["n"])]
        assert {k for k in c if c.get(k) != ref.get(k)} <= {"freshcls", "out", "lean"} and c["freshcls"] == 1
        assert c["out"] == f"/data/results/ft_v2/fresh_cls/leg_jc2b/{c['init']}/N{c['n']}/s1" and c["out"] not in {p["out"] for p in paper}


def test_the_jetclass_control_repeats_the_three_17_class_runs_at_their_recorded_rate():
    """User 29 Dec: the largest JetClass sample, 17 classes only, the paper's cells but for the flag, the folder and the outputs kept."""
    cells = B.fresh_cls_jc1_cells()
    by = {c["init"]: c for c in B.paper_fixed_cells() if (c["task"], c["n"]) == ("jc1", 1_000_000)}
    assert [c["init"] for c in cells] == ["r16q1-s1", "r16q1-s2", "r16q1-s3"]
    for c in cells:
        ref = by[c["init"]]
        assert {k for k in c if c.get(k) != ref.get(k)} == {"freshcls", "out", "lean"} and (c["lr"], c["mult"]) == ("1e-4", "50.0")
        assert c["out"] == f"/data/results/ft_v2/fresh_cls/leg2/{c['init']}/N1000000/s1" and "fixed_rate/leg2/" in ref["out"]
    text = B.cell_script(cells, 90)
    assert text.count("FRESHCLS=1;") == 3 and "WANT=43" in text and "mpm_init.py --supervised --src" in text


def test_the_scripts_lines_are_the_self_supervised_ones_with_three_words_changed():
    ref = {**B.fresh_cls_cells()[0], "freshcls": 0}
    plain = B.cell_script([ref], 90)
    control = B.cell_script([{**ref, "freshcls": 1}], 90)
    ssl = B.cell_script([{**ref, "init": "mpmcfm-s1"}], 90)
    diff = [(a, b) for a, b in zip(ssl.splitlines(), control.splitlines()) if a != b]
    assert len(ssl.splitlines()) == len(control.splitlines()) and len(diff) == 4
    (c0, c1), (k0, k1), (m0, m1), (f0, f1) = diff
    assert "INIT=mpmcfm-s1;" in c0 and "INIT=l188-s1;" in c1 and "FRESHCLS=1;" in c1
    assert k0.strip() == 'case "${INIT}" in mpm-*|mpmcfm-*)' and k1.strip() == 'case "${FRESHCLS:-0}" in 1)'
    assert m1 == m0.replace("mpm_init.py --src", "mpm_init.py --supervised --src")
    assert f1 == f0.replace("fresh-check --src", "fresh-check --src-prefix '' --src")
    # against the stored cell's script, only MPM_INIT_LINES' lines move
    gone = [x for x in plain.splitlines() if x not in control.splitlines()]
    assert len(gone) == 5 and "FRESHCLS" not in plain
    assert "Parameters with lr multiplied by" in gone[-1] and "WANT=43" in control      # the raised parameters are counted


def test_the_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "OUT_DIR", tmp_path)
    B.main(["--tag", "mtx-s9.99", "--storage-line", "90", "--parallelism", "2", "--mem", "48Gi", "--indices", "2,3,4,5", "--part", "more", "fixed-fresh-cls"])
    d = yaml.safe_load((tmp_path / "job-ft-budget-fixed-fresh-cls-more-raunav.yaml").read_text())
    s, res = d["spec"], d["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
    assert (s["completions"], s["parallelism"], s["backoffLimitPerIndex"]) == (4, 2, 1)
    assert res["memory"] == "48Gi" and res["nvidia.com/gpu"] == "1"


def test_no_paper_reader_sees_the_control(tmp_path, monkeypatch):
    pull = _load("_pull_fresh", "experiments/FIGS/pull_mlst_data.py")
    for tree in ("fixed_rate", "fresh_cls"):
        cell = tmp_path / tree / "leg_jc2b" / "l188-s1" / "N1000000" / "s1"
        cell.mkdir(parents=True)
        (cell / "ATTEMPTS").write_text("2026-12-22T10:00:00Z pod=p node=n ref=r\n")
        (cell / "DONE").touch()
    monkeypatch.setattr(pull, "FT", tmp_path)
    assert list(pull.ft_attempts()["cells"]) == ["fixed_rate/leg_jc2b/l188-s1/N1000000/s1"]
    assert not [k for k in pull.rate_search_scan()["cells"] if k.startswith("fresh_cls")]
    assert not [k for k in pull.manifests() if k.startswith("fresh_cls")]

"""CI for experiments/FT/smoke_checks.py, the assertions the fine-tuning jobs
run in-pod.

The load-log check is the one that matters: weaver loads --load-model-weights
with strict=False and only LOGS what did not match, so a checkpoint with a
different key layout leaves a randomly initialised trunk, trains it, and
reports a plausible accuracy. The log line is the only evidence. These tests
run the parser against weaver 0.4.17's verbatim message, rendered through
weaver's own log format with a tqdm carriage-return line in front of it,
because that is what the file it reads actually contains.

Run:  python3 -m pytest tests/test_smoke_checks.py -v
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEAD_KEYS = ["mod.fc.0.0.weight", "mod.fc.0.0.bias", "mod.fc.1.weight", "mod.fc.1.bias"]


@pytest.fixture(scope="module")
def sc():
    spec = importlib.util.spec_from_file_location(
        "smoke_checks_under_test", ROOT / "experiments" / "FT" / "smoke_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log(missing, unexpected, prefix=""):
    """weaver 0.4.17 train.py model_setup, through its '[%(asctime)s] %(levelname)s:
    %(message)s' formatter, with tqdm's \\r line in front as it appears in stdout.log."""
    return (prefix +
            "[2026-09-06 02:24:11,003] INFO: Model initialized with weights from "
            "/data/results/mtx/mtx-r16q1-s2/net_best_epoch_state.pt\n"
            f" ... Missing: {missing!r}\n"
            f" ... Unexpected: {unexpected!r}\n"
            "[2026-09-06 02:24:11,120] INFO: Using loss function "
            "CrossEntropyLoss() with options {}\n")


def test_parse_reads_both_key_lists_out_of_weavers_own_message(sc):
    missing, unexpected = sc.parse_load_log(_log(HEAD_KEYS, []))
    assert missing == HEAD_KEYS and unexpected == []


def test_parse_survives_the_tqdm_carriage_returns_around_it(sc):
    missing, _ = sc.parse_load_log(_log(HEAD_KEYS, [], prefix="0it [00:00, ?it/s]\r"))
    assert missing == HEAD_KEYS


def test_a_log_without_the_block_fails_rather_than_passing_silently(sc, tmp_path):
    p = tmp_path / "train.log"
    p.write_text("[2026-09-06 02:24:11,003] INFO: Epoch #0 training\n")
    with pytest.raises(SystemExit, match="did not run"):
        sc.check_load_log(str(p))


def test_the_head_only_case_passes(sc, tmp_path):
    p = tmp_path / "ok.log"
    p.write_text(_log(HEAD_KEYS, []))
    sc.check_load_log(str(p))                      # no SystemExit


def test_a_trunk_key_that_did_not_load_is_a_hard_stop(sc, tmp_path):
    """The failure the check exists for: a checkpoint of a different layout."""
    p = tmp_path / "bad.log"
    p.write_text(_log(HEAD_KEYS + ["mod.blocks.0.attn.in_proj_weight"], ["mod.embed.0.weight"]))
    with pytest.raises(SystemExit, match="trunk keys did not load"):
        sc.check_load_log(str(p))


def test_nothing_excluded_is_also_a_hard_stop(sc, tmp_path):
    """Empty Missing means the head loaded too, so --exclude-model-weights
    did not match and the fine-tune starts from the donor's head."""
    p = tmp_path / "noexcl.log"
    p.write_text(_log([], []))
    with pytest.raises(SystemExit, match="nothing was excluded"):
        sc.check_load_log(str(p))


def test_head_width_reads_the_last_fc_layer(sc, tmp_path):
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "net.pt"
    torch.save({"mod.fc.0.0.weight": torch.zeros(512, 128),
                "mod.fc.0.0.bias": torch.zeros(512),
                "mod.fc.1.weight": torch.zeros(18, 512),      # K + 1 = 17 + 1
                "mod.fc.1.bias": torch.zeros(18)}, ckpt)
    assert sc.head_width(str(ckpt)) == 18


def test_head_width_refuses_a_checkpoint_with_no_head(sc, tmp_path):
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "trunkonly.pt"
    torch.save({"mod.blocks.0.attn.in_proj_weight": torch.zeros(384, 128)}, ckpt)
    with pytest.raises(SystemExit, match="no mod.fc."):
        sc.head_width(str(ckpt))


# ------------------------------------------------------------------ fresh-check (user 20 Dec): before training
FRESH = ("mod.cls_token", "mod.cls_blocks.", "mod.norm.")


def _tiny(torch):
    """The fine-tuning network's key layout in miniature: trunk (embed, blocks), the 5 tensors pretraining never trains
    (class token, one class-attention block, final norm) and the head (mod.fc.)."""
    nn = torch.nn
    net = nn.Module()
    net.mod = nn.Module()
    net.mod.embed = nn.Linear(2, 2)
    net.mod.blocks = nn.ModuleList([nn.Linear(2, 2)])
    net.mod.cls_token = nn.Parameter(torch.zeros(1, 1, 2))
    net.mod.cls_blocks = nn.ModuleList([nn.Linear(2, 2)])
    net.mod.norm = nn.LayerNorm(2)
    net.mod.fc = nn.Sequential(nn.Linear(2, 3))
    return net


def _src_and_init(torch):
    """A pretraining checkpoint (trunk.mod.* + decoder.*) and its conversion (mpm_init: the trunk without FRESH)."""
    torch.manual_seed(3)
    src = {"trunk." + k: torch.randn_like(v) for k, v in _tiny(torch).state_dict().items() if not k.startswith("mod.fc.")}
    src["decoder.w"] = torch.randn(2, 2)
    init = {k[len("trunk."):]: v.clone() for k, v in src.items()
            if k.startswith("trunk.") and not k[len("trunk."):].startswith(FRESH)}
    return src, init


def test_fresh_check_passes_a_whole_trunk_with_only_the_untrained_tensors_and_the_head_fresh(sc):
    torch = pytest.importorskip("torch")
    src, init = _src_and_init(torch)
    model = _tiny(torch)
    rec, ok = sc.fresh_check(model, init, src, FRESH, 5)
    assert ok and rec == dict(converted=4, fresh=5, head=2, other_missing=[], unexpected=[], values_loaded=True,
                              values_equal_source=True)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in init.items())


@pytest.mark.parametrize("bad", ["missing", "unexpected", "value", "fresh_loaded", "fresh_count"])
def test_fresh_check_fails_on_a_missing_an_unexpected_or_a_changed_tensor(sc, bad):
    torch = pytest.importorskip("torch")
    src, init = _src_and_init(torch)
    expect = 5
    if bad == "missing":                 # a trunk tensor the converted file lacks
        del init["mod.blocks.0.bias"]
    elif bad == "unexpected":            # a tensor the network does not have
        init["mod.extra.weight"] = torch.zeros(2, 2)
    elif bad == "value":                 # a converted tensor that is not the source's
        init["mod.embed.weight"] = init["mod.embed.weight"] + 1
    elif bad == "fresh_loaded":          # an untrained class-attention tensor offered with the trunk
        init["mod.norm.weight"] = src["trunk.mod.norm.weight"].clone()
    else:                                # a network with another count of untrained tensors than the cell expects
        expect = 39
    rec, ok = sc.fresh_check(_tiny(torch), init, src, FRESH, expect)
    assert not ok
    assert {"missing": rec["other_missing"] == ["mod.blocks.0.bias"], "unexpected": rec["unexpected"] == ["mod.extra.weight"],
            "value": rec["values_equal_source"] is False, "fresh_loaded": rec["fresh"] == 4,
            "fresh_count": rec["fresh"] == 5}[bad]


@pytest.mark.parametrize("bad", [None, "missing", "unexpected", "value"])
def test_fresh_check_cli_exits_nonzero_and_writes_its_record(sc, tmp_path, monkeypatch, bad):
    torch = pytest.importorskip("torch")
    src, init = _src_and_init(torch)
    if bad == "missing":
        del init["mod.blocks.0.weight"]
    elif bad == "unexpected":
        init["mod.extra.bias"] = torch.zeros(2)
    elif bad == "value":
        init["mod.blocks.0.weight"] = init["mod.blocks.0.weight"] * 2
    torch.save(src, tmp_path / "src.pt")
    torch.save(init, tmp_path / "init.trunk.pt")
    got = {}
    monkeypatch.setattr(sc, "build_network", lambda network, cfg, k: got.update(net=network, cfg=cfg, k=k) or _tiny(torch))
    argv = ["fresh-check", "--src", str(tmp_path / "src.pt"), "--trunk", str(tmp_path / "init.trunk.pt"),
            "--network", "net.py", "--data-config", "c.yaml", "--num-classes", "3", "--fresh-prefix", *FRESH,
            "--expect-fresh", "5", "--out", str(tmp_path / "cell" / "fresh_check.json")]
    if bad is None:
        assert sc.main(argv) == 0
    else:
        with pytest.raises(SystemExit, match="FAIL fresh-check") as e:
            sc.main(argv)
        assert e.value.code not in (0, None)
    assert got == dict(net="net.py", cfg="c.yaml", k=3)
    import json
    rec = json.loads((tmp_path / "cell" / "fresh_check.json").read_text())
    assert set(rec) == {"converted", "fresh", "head", "other_missing", "unexpected", "values_loaded", "values_equal_source"}


def test_fresh_check_on_the_real_network_and_converter(sc):
    """The fine-tuning network of JetClass-II (ParT_sophon_arch_mtx.py, 188 classes) as the cell builds it, and a
    self-supervised checkpoint's layout put through mpm_init.convert: 194 tensors load, exactly 39 and the 4 head
    tensors start fresh."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver")
    net, cfg = str(ROOT / "experiments/MTX/ParT_sophon_arch_mtx.py"), str(ROOT / "configs/finetune/JetClassII_L188_noweight.yaml")
    torch.manual_seed(5)
    trunk = {k: v for k, v in sc.build_network(net, cfg, 188).state_dict().items() if not k.startswith("mod.fc.")}
    src = {"trunk." + k: v for k, v in trunk.items()}
    src["decoder.proj.weight"] = torch.zeros(4, 4)
    spec = importlib.util.spec_from_file_location("mpm_init_fresh", ROOT / "experiments" / "FT" / "mpm_init.py")
    mi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mi)
    init = mi.convert(src)
    torch.manual_seed(6)
    rec, ok = sc.fresh_check(sc.build_network(net, cfg, 188), init, src, mi.FRESH, mi.N_FRESH)
    assert ok and (rec["converted"], rec["fresh"], rec["head"]) == (mi.N_TRUNK, mi.N_FRESH, 4) == (194, 39, 4)

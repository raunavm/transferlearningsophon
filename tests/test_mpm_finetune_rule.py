"""Fine-tuning from the self-supervised checkpoint: every randomly initialised tensor trains at the head rate.

User 18 Dec (debate must-do): for a supervised checkpoint the fresh tensors are the head (mod.fc); for the
self-supervised one also mod.cls_token, mod.cls_blocks and mod.norm, which pretraining never trains and
experiments/FT/mpm_init.py does not carry. The rate regex must cover exactly the tensors the init does not supply.
"""
import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("_ft_budget_mpm_rule", ROOT / "scripts" / "build_ft_budget_jobs.py")
mi = _load("_mpm_init_rule", ROOT / "experiments" / "FT" / "mpm_init.py")


def test_each_line_the_mpm_variant_changes_is_in_the_cell_script_once():
    for old, _ in b.MPM_INIT_LINES:
        assert b.CELL_SCRIPT.count(old) == 1


def test_the_variant_converts_the_checkpoint_and_requires_the_39_fresh_tensors():
    script = b.CELL_SCRIPT
    for old, new in b.MPM_INIT_LINES:
        script = script.replace(old, new)
    assert "experiments/FT/mpm_init.py --src" in script
    assert "--expect-fresh 39" in script
    assert "FRESHRE='" + b.MPM_FRESH_RE + "'" in script
    assert "lr_mult \"(r'${FRESHRE}', ${MULT})\"" in script
    # a supervised init keeps the old regex
    assert "FRESHRE='mod\\.fc\\..*'" in script


@pytest.mark.parametrize("name,fresh", [
    ("mod.fc.0.0.weight", True), ("mod.fc.1.bias", True), ("mod.cls_token", True),
    ("mod.cls_blocks.1.fc2.weight", True), ("mod.norm.weight", True),
    ("mod.blocks.0.attn.in_proj_weight", False), ("mod.embed.embed.0.weight", False),
    ("mod.pair_embed.embed.0.weight", False), ("mod.blocks.7.norm.weight", False),
])
def test_the_regex_names_exactly_what_the_init_does_not_supply(name, fresh):
    assert bool(re.match(b.MPM_FRESH_RE, name)) is fresh
    assert name.startswith(mi.KEPT) is not fresh


def test_on_the_real_network_regex_and_init_are_complements():
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver")
    try:
        from weaver.utils.data.config import DataConfig
    except Exception:
        from weaver.utils.dataset import DataConfig
    arch = _load("_arch_mtx_rule", ROOT / "experiments" / "MTX" / "ParT_sophon_arch_mtx.py")
    dc = DataConfig.load(str(ROOT / "configs" / "arms" / "L188.yaml"), load_observers=False)
    torch.manual_seed(0)
    model, _ = arch.get_model(dc, num_classes=188, fc_params=[(512, 0.1)])
    names = [n for n, _ in model.named_parameters()]
    fresh = {n for n in names if re.match(b.MPM_FRESH_RE, n)}
    kept = {n for n in names if n.startswith(mi.KEPT)}
    assert fresh and kept and fresh.isdisjoint(kept) and fresh | kept == set(names)
    head = {n for n in names if n.startswith("mod.fc.")}
    assert len(head) == 4          # the 512-unit hidden layer and the output layer, weight and bias each

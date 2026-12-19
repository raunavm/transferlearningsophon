"""MPM network config with MPMv2's flow-matching head: the arms' Sophon trunk wrapped by
experiments/MTX/mpm_cfm.MPMCFMNet (option H, docs/ops/ssl_redecision_1219.txt).

Same trunk and the same guard as ParT_sophon_arch_mpm.py (the L1 model, kept as it ran): the trunk comes from
ParT_sophon_arch_mtx.py with no output layer, and the model refuses to build unless pretrain_v2 --mpm set the
masked-particle environment. The 17 trunk inputs are the arm config's, unchanged; only the reconstruction targets
and the head differ from the L1 model.

Invoke with:   -o cfm_quantiles '"<table.npz>"' -o cfm_quantiles_sha256 '"<sha256>"'
               (the table from experiments/MTX/cfm_quantiles.py fit; both pinned in scripts/build_mtx_launch.py)
Train with:    experiments/MTX/pretrain_v2.py --mpm --network-config experiments/MTX/ParT_sophon_arch_mpm_cfm.py
"""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mtx = _load("_mpm_cfm_mtx_arch", os.path.join(_HERE, "ParT_sophon_arch_mtx.py"))
_cfm = _load("_mpm_cfm_impl", os.path.join(_HERE, "mpm_cfm.py"))
_mpm = _cfm.mpm


def get_model(data_config, **kwargs):
    if not kwargs.pop("allow_without_mpm", False) and os.environ.get(_mpm.ENV_FLAG) != "1":
        raise RuntimeError(
            "ParT_sophon_arch_mpm_cfm: the masked-particle objective is not set (pretrain_v2.py --mpm). "
            "For checkpoint inspection pass -o allow_without_mpm True.")
    mask_rate = float(kwargs.pop("mask_rate", os.environ.get("MPM_MASK_RATE", _mpm.DEFAULT_MASK_RATE)))
    dec_layers = int(kwargs.pop("dec_layers", _mpm.DEFAULT_DEC_LAYERS))
    dec_heads = int(kwargs.pop("dec_heads", _mpm.DEFAULT_DEC_HEADS))
    dec_dim = int(kwargs.pop("dec_dim", _mpm.DEFAULT_DEC_DIM))
    q, refs = _cfm.load_table(kwargs.pop("cfm_quantiles", None), kwargs.pop("cfm_quantiles_sha256", None))
    kwargs.pop("num_classes", None)
    kwargs.pop("fc_params", None)
    trunk, info = _mtx.get_model(data_config, num_classes=None, fc_params=None, **kwargs)
    model = _cfm.MPMCFMNet(trunk, list(data_config.input_dicts['pf_features']), mask_rate=mask_rate,
                           dec_layers=dec_layers, dec_heads=dec_heads, quantiles=q, references=refs, dec_dim=dec_dim)
    info['output_names'] = [_cfm.OBJECTIVE]
    return model, info


def get_loss(data_config, **kwargs):
    """weaver's interface; the loss is MPMCFMNet.terms, which pretrain_v2 calls through the model."""
    import torch
    return torch.nn.CrossEntropyLoss()

"""MPM decoder and encoder masking with weaver's real blocks (runs in the cluster test image).

Two things the 18 Dec debate required before any launch:
  * the decoder's mask tokens attend to the visible particles AND to each other
    (MPMv2's full-set decoder; before the fix the dropped slots were padded keys);
  * the encoder is blind to the dropped particles, exactly (bit-identical output at
    the kept positions when only the dropped particles' inputs change).
"""
import importlib.util
import os
import pathlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("weaver")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mpm = _load("_mpm_dec_test", ROOT / "experiments" / "MTX" / "mpm.py")


def _decoder():
    torch.manual_seed(0)
    d = mpm.Decoder(embed_dim=128, dec_dim=mpm.DEFAULT_DEC_DIM, num_layers=mpm.DEFAULT_DEC_LAYERS,
                    num_heads=mpm.DEFAULT_DEC_HEADS, max_drop=128, n_cont=11, activation="gelu")
    return d.eval()


# one jet, 10 slots: 9 real particles, slot 9 padded; particles 2, 5, 7 dropped
P = 10
DROP = torch.zeros(1, P, dtype=torch.bool)
DROP[0, [2, 5, 7]] = True
REAL = torch.ones(1, P, dtype=torch.bool)
REAL[0, 9] = False
PT = torch.linspace(5.0, 0.5, P).unsqueeze(0)       # p_T falls with the slot index


def _run(dec, z, pad):
    with torch.no_grad():
        cont, ident = dec(z, DROP, pad, PT)
    return torch.cat([cont, ident], 1)                # one row per dropped particle, slot order


def test_decoder_defaults_are_mpmv2_table_2():
    assert (mpm.DEFAULT_DEC_LAYERS, mpm.DEFAULT_DEC_HEADS, mpm.DEFAULT_DEC_DIM) == (4, 4, 128)
    dec = _decoder()
    assert len(dec.blocks) == 4 and dec.proj.out_features == 128


def test_mask_tokens_attend_to_each_other():
    dec = _decoder()
    z = torch.randn(P, 1, 128)
    base = _run(dec, z, ~REAL)
    # slot 5 is the second-hardest dropped particle: change only its mask token
    with torch.no_grad():
        dec.mask_tokens[1] += 1.0
    moved = _run(dec, z, ~REAL)
    assert not torch.allclose(base[0], moved[0]), "slot 2 did not see the mask token of slot 5"
    # the pre-fix padding (dropped slots as padded keys) is blind to it: the test discriminates
    with torch.no_grad():
        dec.mask_tokens[1] -= 1.0
    old_pad = ~REAL | DROP
    a = _run(dec, z, old_pad)
    with torch.no_grad():
        dec.mask_tokens[1] += 1.0
    b = _run(dec, z, old_pad)
    assert torch.equal(a[0], b[0])


def test_mask_tokens_attend_to_visible_particles():
    dec = _decoder()
    z = torch.randn(P, 1, 128)
    base = _run(dec, z, ~REAL)
    z2 = z.clone()
    z2[3] += 1.0                                       # a kept particle
    assert not torch.allclose(base, _run(dec, z2, ~REAL))


def test_padded_slots_never_reach_the_decoder():
    dec = _decoder()
    z = torch.randn(P, 1, 128)
    z2 = z.clone()
    z2[9] += 100.0                                     # the padded slot
    assert torch.equal(_run(dec, z, ~REAL), _run(dec, z2, ~REAL))


def test_mpmnet_forward_uses_the_real_particle_mask_for_the_decoder():
    import inspect
    src = inspect.getsource(mpm.MPMNet.forward)
    assert "self.decoder(z, drop, ~mask.squeeze(1), pt)" in src


# ------------------------------------------------------------ the full network

def _models():
    try:
        from weaver.utils.data.config import DataConfig
    except Exception:
        from weaver.utils.dataset import DataConfig
    os.environ[mpm.ENV_FLAG] = "1"
    arch_mpm = _load("_arch_mpm_test", ROOT / "experiments" / "MTX" / "ParT_sophon_arch_mpm.py")
    arch_sup = _load("_arch_sup_test", ROOT / "experiments" / "MTX" / "ParT_sophon_arch_mtx.py")
    dc = DataConfig.load(str(ROOT / "configs" / "arms" / "L188.yaml"), load_observers=False)
    torch.manual_seed(0)
    model, info = arch_mpm.get_model(dc)
    sup, _ = arch_sup.get_model(dc, num_classes=188, fc_params=[(512, 0.1)])
    return dc, model.eval(), sup, info


def _batch(dc, info, N=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    shapes = {n: info["input_shapes"][n] for n in info["input_names"]}
    P = shapes[info["input_names"][0]][-1]
    X = {n: torch.rand((N,) + tuple(shapes[n][1:]), generator=g) for n in info["input_names"]}
    m = torch.zeros(N, 1, P)
    for i, k in enumerate(torch.randint(20, 60, (N,), generator=g)):
        m[i, 0, :k] = 1
    X["pf_mask"] = m
    vs = list(dc.input_dicts["pf_features"])
    ti = [vs.index(v) for v in mpm._TYPE_VARS]
    f = X["pf_features"]
    f[:, ti, :] = 0.0
    pick = torch.randint(0, len(ti), (N, P), generator=g)
    f.scatter_(1, torch.tensor(ti)[pick].unsqueeze(1), 1.0)
    f[:, vs.index("part_charge"), :] = torch.randint(-1, 2, (N, P), generator=g).float()
    for n in info["input_names"]:
        if n != "pf_mask" and X[n].dim() == 3:
            X[n] = X[n] * m
    return [X[n] for n in info["input_names"]]


def test_encoder_is_exactly_blind_to_the_dropped_particles():
    dc, model, _, info = _models()
    ins = _batch(dc, info)
    mod = model.trunk.mod
    mod.trimmer.enabled = False
    with torch.no_grad():
        x, v, m, _ = mod.trimmer(ins[1], ins[2], ins[3], None)
        torch.manual_seed(7)
        d = mpm.draw_mask(m, model.mask_rate)
        enc = m & ~d.unsqueeze(1)
        z0, _ = model.encode(x, v, enc)
        x2, v2 = x.clone(), v.clone()
        x2.permute(0, 2, 1)[d] += 5.0                 # only the dropped particles' features
        v2.permute(0, 2, 1)[d] *= 3.0                 # and their four-momenta (pair features)
        z1, _ = model.encode(x2, v2, enc)
    kept = m.squeeze(1).bool() & ~d
    assert d.any() and kept.any()
    assert torch.equal(z0.permute(1, 0, 2)[kept], z1.permute(1, 0, 2)[kept])


def test_trunk_is_the_supervised_trunk_and_loads_into_it():
    _, model, sup, _ = _models()
    mine = {k.replace("trunk.", "", 1): tuple(p.shape)
            for k, p in model.named_parameters() if k.startswith("trunk.")}
    theirs = {k: tuple(p.shape) for k, p in sup.named_parameters() if not k.startswith("mod.fc.")}
    assert mine == theirs
    sd = {k.replace("trunk.", "", 1): t for k, t in model.state_dict().items() if k.startswith("trunk.")}
    missing, unexpected = sup.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("mod.fc.") for k in missing)


def test_a_training_step_is_finite_and_reaches_the_decoder_and_trunk():
    dc, model, _, info = _models()
    model.train()
    ins = _batch(dc, info)
    pc, pi, tc, ti = model(*ins)
    loss, l1, ce = model.loss(pc, pi, tc, ti)
    assert torch.isfinite(loss) and pc.shape[1] == 11 and pi.shape[1] == 8
    loss.backward()
    assert model.decoder.mask_tokens.grad is not None and model.decoder.mask_tokens.grad.abs().sum() > 0
    assert model.trunk.mod.blocks[0].attn.in_proj_weight.grad.abs().sum() > 0

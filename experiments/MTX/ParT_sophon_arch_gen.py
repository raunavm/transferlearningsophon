"""The network of the runs with generator matching (Sophon++, arXiv:2612.37540, Sec. II and App. B 1).

  mod        the label-only runs' network, unchanged: jet encoder, class-attention branch, class outputs
  cont       a second class-attention branch on the same encoder output (its own token, two blocks, norm): the
             128 numbers used for matching
  gen        a small ParticleTransformer over at most 20 generator particles, 64 numbers
  cont_proj  128 -> 512 -> 512 -> 512 -> 512,   gen_proj  64 -> 256 -> 512

Adapted from ParticleTransformerSophonCLIPWrapper in weaver/networks/pheno2/example_Sophon_CLIP.py of
https://github.com/colizz/weaver-core-dev (branch dev-incl-train, MIT license, Copyright (c) the weaver-core authors).
That code lets two tokens share the class-attention blocks; the paper gives each branch its own two blocks, and so does
this file. The public code's widths are its defaults; the ones here are the paper's.

pretrain_v2.build_model draws `mod` from the trunk seed, as for every label-only run, and the rest from the head seed.
Invoke with:  -o num_classes <K> -o fc_params '[(512,0.1)]'  and pretrain_v2 --gen-match 0.5 --gen-match-s 0.4
"""
import importlib.util
import os

import torch
from torch import nn
from weaver.nn.model.ParticleTransformer import ParticleTransformer

_spec = importlib.util.spec_from_file_location(
    "_gen_mtx_arch", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ParT_sophon_arch_mtx.py"))
_mtx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mtx)

_NO_DROPOUT = {"dropout": 0, "attn_dropout": 0, "activation_dropout": 0}
_COMMON = dict(num_classes=None, pair_input_dim=4, use_pre_activation_pair=True, num_cls_layers=2, block_params=None,
               cls_block_params=_NO_DROPOUT, fc_params=None, activation="gelu", trim=True, for_inference=False)
PROJ_DIM = 512


def projection(dim: int, hidden) -> nn.Sequential:
    layers = []
    for h in hidden:
        layers += [nn.Linear(dim, h), nn.ReLU(), nn.Dropout(0.1)]
        dim = h
    return nn.Sequential(*layers, nn.Linear(dim, PROJ_DIM, bias=False))


def finite_rapidity(v):
    """The generator momenta (N, (px, py, pz, E), P) with a rapidity that float32 can hold. ParticleTransformer takes
    0.5 log(1 + 2 pz / (E - pz)) of them, and for a particle that flies backwards along the beam (eta below about
    -8.6) the sum rounds to zero or below: its rapidity is not finite, nor is then the whole batch's output, through
    the batch normalization. Such a particle's energy is raised by one part in a million, which puts the rapidity at
    about -7. Every other particle keeps its numbers bit for bit."""
    pz, e = v[:, 2:3], v[:, 3:4]
    bad = ~(1 + (2 * pz) / (e - pz).clamp(min=1e-20) > 0)
    return torch.cat((v[:, :3], torch.where(bad, pz.abs() * (1 + 1e-6), e)), 1)


class ClassAttention(nn.Module):
    """A ParticleTransformer's class-attention half: token, blocks and norm."""

    def __init__(self, part: ParticleTransformer):
        super().__init__()
        self.cls_token, self.cls_blocks, self.norm = part.cls_token, part.cls_blocks, part.norm


def aggregate(branch, x, padding_mask):
    """ParticleTransformer.forward from the encoder output to the 128 numbers (weaver 0.4.17)."""
    token = branch.cls_token.expand(1, x.size(1), -1)
    for block in branch.cls_blocks:
        token = block(x, x_cls=token, padding_mask=padding_mask)
    return branch.norm(token).squeeze(0)


class GenMatchNet(nn.Module):
    objective_name = "gen_match"

    def __init__(self, mod: ParticleTransformer, gen_input_dim: int, use_amp: bool):
        super().__init__()
        self.mod = mod
        dim = mod.norm.normalized_shape[0]
        self.cont = ClassAttention(ParticleTransformer(input_dim=1, embed_dims=[dim], pair_embed_dims=[8], num_heads=8,
                                                       num_layers=0, **_COMMON))
        self.gen = ParticleTransformer(input_dim=gen_input_dim, embed_dims=[64, 64, 64], pair_embed_dims=[32, 32, 32],
                                       num_heads=4, num_layers=4, use_amp=use_amp, **_COMMON)
        self.cont_proj = projection(dim, (512, 512, 512))
        self.gen_proj = projection(64, (256,))

    def branches(self, features, vectors, mask):
        """(128 numbers of the class branch, 128 of the matching branch): ParticleTransformer.forward of
        weaver 0.4.17 with a second class-attention branch."""
        m = self.mod
        with torch.no_grad():
            x, v, mask, _ = m.trimmer(features, vectors, mask, None)
            padding_mask = ~mask.squeeze(1)
        x = m.embed(x).masked_fill(~mask.permute(2, 0, 1), 0)
        attn = m.pair_embed(v, None).view(-1, v.size(-1), v.size(-1))
        for block in m.blocks:
            x = block(x, x_cls=None, padding_mask=padding_mask, attn_mask=attn)
        return aggregate(m, x, padding_mask), aggregate(self.cont, x, padding_mask)

    def forward(self, points, features, vectors, mask, gen_points=None, gen_features=None, gen_vectors=None,
                gen_mask=None):
        """Class outputs alone without generator particles; else (class outputs, jet projection, generator projection)."""
        self.gen.use_amp = self.mod.use_amp           # the gradient diagnostic turns the jet network's off
        with torch.autocast(device_type=features.device.type, dtype=torch.float16,
                            enabled=self.mod.use_amp and features.device.type == "cuda"):
            z_cls, z_cont = self.branches(features, vectors, mask)
            out = self.mod.fc(z_cls)
            if gen_features is None:
                return out
            z_gen = self.gen(gen_features, v=finite_rapidity(gen_vectors), mask=gen_mask)
            return out, self.cont_proj(z_cont), self.gen_proj(z_gen)


def get_model(data_config, **kwargs):
    base, info = _mtx.get_model(data_config, **kwargs)
    return GenMatchNet(base.mod, len(data_config.input_dicts["gen_features"]), bool(kwargs.get("use_amp"))), info


get_loss = _mtx.get_loss

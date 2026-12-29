"""The matching loss between a jet and its own generator particles (arXiv:2612.37540, Eqs. 1 to 3).

For N jets with normalized projections r_i (jet) and g_i (generator particles), S_ij = r_i . g_j / 0.07 and

    L = -(1/N) sum_ij T_ij [ log softmax_j(S_ij) + log softmax_j(S_ji) ],
    T_ij = (1 if i = j, s if y_i = y_j, else 0) / (1 + s (n_{y_i} - 1)),

n_y the number of jets of class y in the batch. s = 0 is the pair matching of CLIP, whose form in the authors' public
code (CLIPLoss in weaver/networks/pheno2/example_Sophon_CLIP.py, https://github.com/colizz/weaver-core-dev, MIT
license, Copyright (c) the weaver-core authors) this reproduces; s = 0.4 is the paper's nominal model.
"""
import torch
import torch.nn.functional as F

INVERSE_TEMPERATURE = 1 / 0.07


def match_targets(label: torch.Tensor, s: float) -> torch.Tensor:
    """T: every row and column sums to one."""
    same = label[:, None] == label[None, :]
    t = s * same.float()
    t.fill_diagonal_(1.0)
    return t / (1.0 + s * (same.sum(1, keepdim=True) - 1))


def match_loss(z_jet: torch.Tensor, z_gen: torch.Tensor, label: torch.Tensor, s: float):
    """(loss, number of jets whose highest score is their own generator particles). In float32: the scores reach 14."""
    with torch.autocast(device_type=z_jet.device.type, enabled=False):
        r, g = F.normalize(z_jet.float(), dim=-1), F.normalize(z_gen.float(), dim=-1)
        score = INVERSE_TEMPERATURE * r @ g.t()
        t = match_targets(label, s)
        loss = -(t * (F.log_softmax(score, 1) + F.log_softmax(score.t(), 1))).sum() / len(label)
    return loss, (score.detach().argmax(1) == torch.arange(len(label), device=score.device)).sum()

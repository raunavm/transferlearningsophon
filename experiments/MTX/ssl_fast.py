"""The flow-matching run's training step on 1 or 2 GPUs of one pod, with the recipe unchanged (pretrain_v2 --fast N).

Rank 0 is pretrain_v2 itself: it reads the stream, trims the whole 512-jet batch, draws the masked particles and the
flow-matching noise for the whole batch, keeps the optimizer, the EMA copy and the checkpoints. Each GPU computes the
encoder, decoder and losses of its share of the jets; batch normalization uses the whole batch (SyncBatchNorm), every
loss term is divided by the whole batch's number of rows, and the gradients are summed on rank 0. What differs from
the one-GPU code is rounding and which random numbers dropout draws on rank 1 (experiments/MTX/check_ssl_fast.py).
Also changed: Ranger and the EMA update run on all tensors at once (the same arithmetic), and attention goes through
torch's scaled_dot_product_attention instead of bmm + softmax (the same function)."""
import atexit
import datetime
import math
import os
import subprocess
import sys
import threading
import types

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

RANK_ENV = "SSL_FAST_RANK"
_mc = None      # mpm_cfm's names, from the model's own class


def rank() -> int:
    return int(os.environ.get(RANK_ENV, 0))


def use_sdpa(model):
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            f = m.forward
            m.forward = lambda *a, _f=f, **k: _f(*a, **{**k, "need_weights": False})


@torch.no_grad()
def ranger_step(opt):
    """weaver's Lookahead(RAdam).step() for one parameter group without weight decay, all tensors at once."""
    inner, (g,) = opt.optimizer, opt.optimizer.param_groups
    if g["weight_decay"]:
        raise RuntimeError("ssl_fast: weight decay is not implemented")
    ps = [p for p in g["params"] if p.grad is not None]
    st = [inner.state[p] for p in ps]
    for p, s in zip(ps, st):
        if not s:
            s.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    if len({s["step"] for s in st}) != 1:
        raise RuntimeError("ssl_fast: the parameters have taken different numbers of steps")
    gr, m, v = [p.grad for p in ps], [s["exp_avg"] for s in st], [s["exp_avg_sq"] for s in st]
    b1, b2 = g["betas"]
    torch._foreach_mul_(v, b2)
    torch._foreach_addcmul_(v, gr, gr, value=1 - b2)
    torch._foreach_mul_(m, b1)
    torch._foreach_add_(m, gr, alpha=1 - b1)
    t = st[0]["step"] + 1
    for s in st:
        s["step"] = t
    b2t, nmax = b2 ** t, 2 / (1 - b2) - 1
    n = nmax - 2 * t * b2t / (1 - b2t)
    if n >= 5:
        a = math.sqrt((1 - b2t) * (n - 4) / (nmax - 4) * (n - 2) / n * nmax / (nmax - 2)) / (1 - b1 ** t)
        d = torch._foreach_sqrt(v)
        torch._foreach_add_(d, g["eps"])
        torch._foreach_addcdiv_(ps, m, d, value=-a * g["lr"])
    else:
        torch._foreach_add_(ps, m, alpha=-g["lr"] / (1 - b1 ** t))
    opt.step_counter += 1
    if opt.step_counter >= opt.k:
        opt.step_counter = 0
        ps = list(g["params"])
        slow = [opt.state[p]["cached_params"] for p in ps]
        torch._foreach_mul_(ps, opt.alpha)
        torch._foreach_add_(ps, slow, alpha=1 - opt.alpha)
        torch._foreach_copy_(slow, ps)


# ---------------------------------------------------------------- the whole batch, on rank 0
@torch.no_grad()
def draw(model, inputs):
    """What MPMCFMNet.forward and .terms prepare and draw for the batch, in the order they draw it:
    (x, v, mask, drop, jet momentum, noise (M, 12): 4 for neutral particles' impact parameters, t, 7 eps)."""
    _, features, lorentz, mask = inputs
    jet_p = _mc.jet_momentum(lorentz, mask)
    x, v, mask, _ = model.trunk.mod.trimmer(features, lorentz, mask, None)
    drop = _mc.mpm.draw_mask(mask, model.mask_rate)
    tid = _mc.mpm.id_target(x, model.type_idx, model.charge_idx)[drop]
    neutral = (tid == _mc.NEUTRAL_IDS[0]) | (tid == _mc.NEUTRAL_IDS[1])
    m, nip, nt = tid.shape[0], len(_mc.IP_COLS), len(_mc.TARGETS)
    noise = torch.zeros(m, nip + 1 + nt, device=x.device)
    noise[neutral, :nip] = torch.randn(int(neutral.sum()), nip, device=x.device)
    noise[:, nip] = torch.sigmoid(torch.randn(m, 1, device=x.device))[:, 0]
    noise[:, nip + 1:] = torch.randn(m, nt, device=x.device)
    return x, v, mask, drop, jet_p, noise


def share_loss(model, batch, r: int, world: int):
    """Rank r's part of the batch's loss terms: sums over its jets' rows divided by the whole batch's row counts, so
    that the ranks' terms (and gradients) add up to MPMCFMNet.train_loss's. -> (loss, [loss, cfm, ce, diag])"""
    x, v, mask, drop, jet_p, noise = batch
    n = x.shape[0]
    a, b = r * n // world, (r + 1) * n // world
    with torch.no_grad():
        ids = _mc.mpm.id_target(x, model.type_idx, model.charge_idx)
        tid = ids[drop]
        m = tid.shape[0]
        charged = m - int(((tid == _mc.NEUTRAL_IDS[0]) | (tid == _mc.NEUTRAL_IDS[1])).sum())
        lo = int(drop[:a].sum())
        x, v, mask, drop, jet_p, ids = (t[a:b] for t in (x, v, mask, drop, jet_p, ids))
        raw, tid = _mc.raw_targets(x, v, jet_p, model.target_idx)[drop], ids[drop]
        noise = noise[lo:lo + tid.shape[0]]
        pt = x[:, model.pt_idx, :]
    z, _ = model.encode(x, v, mask & ~drop.unsqueeze(1))
    sel, id_logits = model.decoder(z, drop, ~mask.squeeze(1), pt)
    dec, nip = model.decoder, len(_mc.IP_COLS)
    neutral = (tid == _mc.NEUTRAL_IDS[0]) | (tid == _mc.NEUTRAL_IDS[1])
    with torch.autocast(device_type=sel.device.type, enabled=False):
        z0 = dec.qt.transform(raw).float()
        ip = slice(_mc.IP_COLS[0], _mc.IP_COLS[-1] + 1)
        z0[:, ip] = torch.where(neutral[:, None], noise[:, :nip], z0[:, ip])
        t, eps = noise[:, nip:nip + 1], noise[:, nip + 1:]
        vel = dec.cfm.velocity((1 - t) * z0 + t * eps, t, dec.cfm.ctxt(sel.float()))
        l_cfm = (vel - (eps - z0)).square().sum() / (m * z0.shape[1])
        l_ce = F.cross_entropy(id_logits.float(), tid, label_smoothing=_mc.ID_LABEL_SMOOTHING, reduction="sum") / m
        logits, bins = dec.diag(sel.detach().float()), dec.diag.bins(raw)
        l_diag = z0.new_zeros(())
        for c in range(len(_mc.TARGETS)):
            ce = F.cross_entropy(logits[c], bins[:, c], reduction="none")
            l_diag = l_diag + ((ce * ~neutral).sum() / max(charged, 1) if c in _mc.IP_COLS else ce.sum() / m)
    loss = _mc.CFM_WEIGHT * l_cfm + _mc.ID_WEIGHT * l_ce
    return loss + _mc.DIAG_WEIGHT * l_diag, torch.stack([loss, l_cfm, l_ce, l_diag]).detach()


# ---------------------------------------------------------------- the two processes
def _connect(r: int, world: int, dev):
    dist.init_process_group("nccl" if torch.cuda.device_count() >= world else "gloo", rank=r, world_size=world,
                            init_method=f"tcp://127.0.0.1:{os.environ['SSL_FAST_PORT']}",
                            timeout=datetime.timedelta(hours=3))      # rank 1 waits through each validation pass


def _prepare(model, world: int):
    global _mc
    _mc = types.SimpleNamespace(**type(model).terms.__globals__)
    use_sdpa(model)
    if world > 1:
        nn.SyncBatchNorm.convert_sync_batchnorm(model)     # same tensors, same state names


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def _unflat(flat, like):
    return [f.view_as(t) for f, t in zip(flat.split([t.numel() for t in like]), like)]


class Fast:
    """Rank 0's side: step(inputs) is one optimizer step of the recipe; close() ends rank 1."""

    def __init__(self, model, opt, scaler, amp: bool, world: int):
        self.model, self.opt, self.scaler, self.amp, self.world, self.seed = model, opt, scaler, amp, world, 0
        self.params = [p for g in opt.param_groups for p in g["params"]]
        _prepare(model, world)
        head = model.decoder.cfm
        live, ema = dict(head.mlp.named_parameters()), dict(head.ema.named_buffers())
        self.live, self.ema = [p.data for p in live.values()], [ema[n] for n in live]
        self.dev = self.params[0].device
        self.worker = None
        if world > 1:
            import socket
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                os.environ["SSL_FAST_PORT"] = str(s.getsockname()[1])
            self.worker = subprocess.Popen([sys.executable, *sys.argv], env={**os.environ, RANK_ENV: "1"})
            threading.Thread(target=self._watch, daemon=True).start()
            atexit.register(self._end)
            _connect(0, world, self.dev)

    def _watch(self):
        rc = self.worker.wait()
        if self.worker is not None and rc != 0:
            print(f"FATAL: the second GPU's process ended (rc {rc})", flush=True)
            os._exit(1)

    def _end(self):
        """Rank 0 is exiting: rank 1 would wait for its next batch for hours."""
        w, self.worker = self.worker, None
        if w is not None:
            w.kill()

    def set_epoch(self, seed: int):
        """The seed of rank 1's dropout this epoch (rank 0 draws from the run's own)."""
        self.seed = seed

    def step(self, inputs) -> dict:
        batch = draw(self.model, inputs)
        if self.world > 1:
            x, v, mask, drop, jet_p, noise = batch
            head = torch.tensor([1, self.seed, *x.shape, noise.shape[0], int(self.amp)], device=self.dev)
            dist.broadcast(head, 0)
            scale = torch.tensor([self.scaler.get_scale() if self.amp else 1.0], device=self.dev)
            dist.broadcast(_flat([scale, *(p.data for p in self.params), x, v, mask.float(), drop.float(),
                                  jet_p.double().contiguous().view(torch.float32), noise]), 0)
        self.opt.zero_grad()
        with torch.cuda.amp.autocast(enabled=self.amp):
            loss, parts = share_loss(self.model, batch, 0, self.world)
        self.scaler.scale(loss).backward()
        if self.world > 1:
            have = [p for p in self.params if p.grad is not None]
            flat = _flat([*(p.grad for p in have), parts])
            dist.reduce(flat, 0)
            parts = flat[-4:].clone()
            torch._foreach_copy_([p.grad for p in have], _unflat(flat[:-4], have))
        with torch.no_grad():                               # MPMCFMNet.train_loss: before the optimizer step
            torch._foreach_mul_(self.ema, _mc.EMA_DECAY)
            torch._foreach_add_(self.ema, self.live, alpha=1 - _mc.EMA_DECAY)
        if self.amp:
            self.scaler.unscale_(self.opt)                  # GradScaler.step: skip the update on inf or nan
            if not sum(v.item() for v in self.scaler._found_inf_per_device(self.opt).values()):
                ranger_step(self.opt)
            self.scaler.update()
        else:
            ranger_step(self.opt)
        return dict(zip(("loss", "loss_cfm", "loss_ce", "loss_diag"), parts))

    def close(self):
        """Ends rank 1; without a process group SyncBatchNorm is BatchNorm."""
        if self.world > 1:
            dist.broadcast(torch.zeros(7, dtype=torch.long, device=self.dev), 0)
            self.worker.wait()
            dist.destroy_process_group()
            self.world = 1


def worker(model, world: int) -> int:
    """Rank 1: the same network (built by pretrain_v2 from the same arguments), rank 0's weights and batch each step."""
    _prepare(model, world)
    model.train()
    params = list(model.parameters())
    dev = params[0].device
    _connect(rank(), world, dev)
    seed = None
    while True:
        head = torch.zeros(7, dtype=torch.long, device=dev)
        dist.broadcast(head, 0)
        go, s, n, f, p, m, amp = head.tolist()
        if not go:
            dist.destroy_process_group()
            return 0
        if s != seed:
            seed = s
            torch.manual_seed(s)
        nz = len(_mc.IP_COLS) + 1 + len(_mc.TARGETS)
        like = [torch.empty(k, device="meta") for k in ((1,), *(q.shape for q in params), (n, f, p), (n, 4, p),
                                                        (n, 1, p), (n, p), (n, 6), (m, nz))]
        flat = torch.empty(sum(t.numel() for t in like), device=dev)
        dist.broadcast(flat, 0)
        scale, *ps, x, v, mask, drop, jet_p, noise = _unflat(flat, like)
        with torch.no_grad():
            torch._foreach_copy_([q.data for q in params], ps)
        jet_p = jet_p.clone().view(torch.float64)
        for q in params:
            q.grad = None
        with torch.cuda.amp.autocast(enabled=bool(amp)):
            loss, parts = share_loss(model, (x, v, mask.bool(), drop.bool(), jet_p, noise), rank(), world)
        (loss * scale[0]).backward()
        dist.reduce(_flat([*(q.grad for q in params if q.grad is not None), parts]), 0)

#!/usr/bin/env python3
"""Where a step of the flow-matching run goes, and how fast it can be made with the recipe unchanged.

torchrun --standalone --nproc-per-node 4 experiments/MTX/bench_ssl_speed.py --out DIR -- <pretrain_v2 arguments>
Rank 0 reads real training batches once and keeps them in memory; every variant trains on them from the run's
initial weights (nothing under /data is written). One card first (the other ranks wait): the step as it runs, then
  opt       Ranger's update with torch._foreach (same arithmetic)
  sdpa      attention through scaled_dot_product_attention instead of bmm + softmax (same function)
  pair      pair embedding without the (N, 4, P, P) copy
  compile   torch.compile of the attention blocks and the pair embedding
then the same 512-jet batch split over 2 and 4 cards: synchronized batch normalization, losses weighted by the
global number of masked particles, gradients summed."""
import json
import math
import os
import pathlib
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
import pretrain_v2 as pv  # noqa: E402

RANK, WORLD = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
WARM, STEPS = 8, 32


def foreach_step(opt):
    """weaver's RAdam.step + Lookahead.step for one group without weight decay, all tensors at once."""
    inner, (g,) = opt.optimizer, opt.optimizer.param_groups
    ps = [p for p in g["params"] if p.grad is not None]
    st = [inner.state[p] for p in ps]
    for p, s in zip(ps, st):
        if not s:
            s.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    gr, m, v = [p.grad for p in ps], [s["exp_avg"] for s in st], [s["exp_avg_sq"] for s in st]
    b1, b2 = g["betas"]
    with torch.no_grad():
        torch._foreach_mul_(v, b2); torch._foreach_addcmul_(v, gr, gr, value=1 - b2)
        torch._foreach_mul_(m, b1); torch._foreach_add_(m, gr, alpha=1 - b1)
        t = st[0]["step"] + 1
        for s in st:
            s["step"] = t
        b2t, nmax = b2 ** t, 2 / (1 - b2) - 1
        n = nmax - 2 * t * b2t / (1 - b2t)
        if n >= 5:
            a = math.sqrt((1 - b2t) * (n - 4) / (nmax - 4) * (n - 2) / n * nmax / (nmax - 2)) / (1 - b1 ** t)
            d = torch._foreach_sqrt(v); torch._foreach_add_(d, g["eps"])
            torch._foreach_addcdiv_(ps, m, d, value=-a * g["lr"])
        else:
            torch._foreach_add_(ps, m, alpha=-g["lr"] / (1 - b1 ** t))
        opt.step_counter += 1
        if opt.step_counter >= opt.k:
            opt.step_counter = 0
            allp = list(g["params"]); slow = [opt.state[p]["cached_params"] for p in allp]
            torch._foreach_mul_(allp, opt.alpha); torch._foreach_add_(allp, slow, alpha=1 - opt.alpha)
            torch._foreach_copy_(slow, allp)


def use_sdpa(model):
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            f = m.forward
            m.forward = lambda *a, _f=f, **k: _f(*a, **{**k, "need_weights": False})


def fast_pair(model):
    pe = pv.part_of(model).pair_embed

    def forward(x, uu=None):
        n, _, L = x.shape
        with torch.no_grad():
            i, j = torch.tril_indices(L, L, offset=-1 if pe.remove_self_pair else 0, device=x.device)
            f = pe.pairwise_lv_fts(x[:, :, i], x[:, :, j])
        e = pe.embed(f)
        y = torch.zeros(n, pe.out_dim, L * L, dtype=e.dtype, device=e.device)
        y[:, :, i * L + j] = e
        y[:, :, j * L + i] = e
        return y.view(n, pe.out_dim, L, L)
    pe.forward = forward


def build(a, dev, flags):
    kind = pv.objective_kind(a)
    import stream_v2 as sv
    from src.utils.reproducibility import derive_all
    cfg = sv.load_config(pv.sidecar(a.data_config), a.extra_selection)
    model, _ = pv.make_model(a, kind, cfg, derive_all(a.seed), dev)
    if "pair" in flags:
        fast_pair(model)
    if "sdpa" in flags:
        use_sdpa(model)
    if "sync" in flags:
        nn.SyncBatchNorm.convert_sync_batchnorm(model, flags["sync"])
    if "compile" in flags:
        mod = pv.part_of(model)
        for b in list(mod.blocks) + list(model.decoder.blocks):
            b.compile(dynamic=True)
        mod.pair_embed.embed.compile(dynamic=True)
    opt, _ = pv.make_optimizer(model, a.start_lr, a.num_epochs)
    return model.train(), opt, torch.cuda.amp.GradScaler()


def sync_grads(model, group):
    gs = [p.grad for p in model.parameters() if p.grad is not None]
    flat = torch.cat([g.flatten() for g in gs])
    dist.all_reduce(flat, group=group)
    torch._foreach_copy_(gs, [f.view_as(g) for f, g in zip(flat.split([g.numel() for g in gs]), gs)])


def run(name, a, dev, batches, flags, group=None, world=1):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1000 + RANK)
    __import__("random").seed(5)
    t = time.time(); model, opt, scaler = build(a, dev, flags)
    losses, marks = [], []
    for k in range(WARM + STEPS):
        if k == WARM:
            torch.cuda.synchronize(); t0 = time.time()
        X = [x.to(dev, non_blocking=True) for x in batches[k % len(batches)]]
        opt.zero_grad()
        with torch.cuda.amp.autocast():
            loss, parts, _ = model.train_loss(*X)
            if world > 1:                                   # mean over the global batch
                n = torch.tensor([float(X[3].sum())], device=dev); w = n.clone()
                dist.all_reduce(n, group=group); loss = loss * (w / n)[0]
        scaler.scale(loss).backward()
        if world > 1:
            sync_grads(model, group)
        if "opt" in flags:
            scaler.unscale_(opt)
            if not sum(v.item() for v in scaler._found_inf_per_device(opt).values()):
                foreach_step(opt)
            scaler.update()
        else:
            scaler.step(opt); scaler.update()
        losses.append(parts["loss_cfm"])
    torch.cuda.synchronize(); dt = (time.time() - t0) / STEPS
    r = {"name": name, "ms_per_step": round(1e3 * dt, 1), "jets_per_s": round(512 / dt), "cards": world,
         "loss_cfm_last10": round(torch.stack(losses[-10:]).float().mean().item(), 4),
         "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "setup_and_run_s": round(time.time() - t, 1)}
    if RANK == 0:
        print("BENCH", json.dumps(r), flush=True)
    return r


def profile(a, dev, batches):
    from torch.profiler import ProfilerActivity, profile as prof
    model, opt, scaler = build(a, dev, {})
    mod, times = pv.part_of(model), {}

    def timed(obj, attr, tag):
        f = getattr(obj, attr)

        def g(*x, **k):
            torch.cuda.synchronize(); t = time.time(); r = f(*x, **k); torch.cuda.synchronize()
            times[tag] = times.get(tag, 0) + time.time() - t
            return r
        setattr(obj, attr, g)

    def step(X):
        opt.zero_grad()
        with torch.cuda.amp.autocast():
            loss, _, _ = model.train_loss(*X)
        torch.cuda.synchronize(); t1 = time.time()
        scaler.scale(loss).backward(); torch.cuda.synchronize(); t2 = time.time()
        scaler.step(opt); scaler.update(); torch.cuda.synchronize()
        times["backward"] = times.get("backward", 0) + t2 - t1
        times["optimizer"] = times.get("optimizer", 0) + time.time() - t2

    B = [[x.to(dev) for x in b] for b in batches[:10]]
    for X in B[:7]:
        step(X)
    with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for X in B[7:10]:
            step(X)
    print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=28, max_name_column_width=45), flush=True)
    n_ev = sum(e.count for e in p.key_averages() if e.self_device_time_total > 0)
    print("GPU operator calls per step", round(n_ev / 3), flush=True)
    for obj, attr, tag in ((mod.trimmer, "forward", "trimmer"), (mod.embed, "forward", "embed"),
                           (mod.pair_embed, "forward", "pair_embed"), (model.decoder, "forward", "decoder"),
                           (model, "terms", "loss terms")):
        timed(obj, attr, tag)
    for b in mod.blocks:
        timed(b, "forward", "8 blocks")
    times.clear(); t = time.time()
    for X in B:
        step(X)
    print("PARTS ms/step", json.dumps({k: round(1e3 * v / len(B), 1) for k, v in times.items()}),
          "total", round(1e3 * (time.time() - t) / len(B), 1), flush=True)


def main():
    k = sys.argv.index("--")
    a = pv.build_parser().parse_args(sys.argv[k + 1:])
    out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl"); dev = torch.device("cuda", int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(dev)
    pv.set_numerics(a)
    pair = dist.new_group([0, 1]); allg = dist.new_group(list(range(WORLD)))
    pv.objective_kind(a)
    from src.utils.reproducibility import derive_all
    import stream_v2 as sv
    cache = out / "batches.pt"
    if RANK == 0:
        ds = pv.train_stream(a, pv.sidecar(a.data_config), derive_all(a.seed)); ds.set_epoch(0)
        names = list(sv.load_config(pv.sidecar(a.data_config), a.extra_selection).input_names)
        it = iter(torch.utils.data.DataLoader(ds, **pv.loader_kwargs(a, dev)))
        t = time.time(); B = [[next(it)[0][n].clone() for n in names]]
        t1 = time.time(); B += [[X[n].clone() for n in names] for X, _, _ in (next(it) for _ in range(19))]
        t2 = time.time()
        for _ in range(100):
            next(it)
        print("LOADER first batch s", round(t1 - t, 1), "jets/s with", a.num_workers, "workers",
              round(100 * 512 / (time.time() - t2)), flush=True)
        del it; torch.save(B, cache)
        mult = torch.cat([b[3].sum(-1).flatten() for b in B])
        print("particles per jet: mean", round(mult.float().mean().item(), 1), "quantile .9", mult.float().quantile(.9).item(),
              torch.cuda.get_device_name(), torch.__version__, flush=True)
    dist.barrier()
    B = [[x.pin_memory() for x in b] for b in torch.load(cache)]
    R = []
    if RANK == 0:
        profile(a, dev, B)
        for name, fl in (("as it runs", {}), ("opt", {"opt": 1}), ("sdpa", {"sdpa": 1}), ("pair", {"pair": 1}),
                         ("opt+sdpa+pair", {"opt": 1, "sdpa": 1, "pair": 1}),
                         ("opt+sdpa+pair+compile", {"opt": 1, "sdpa": 1, "pair": 1, "compile": 1})):
            try:
                R.append(run(name, a, dev, B, fl))
            except Exception as e:                            # one variant failing must not hide the others
                print("BENCH FAILED", name, repr(e)[:600], flush=True)
    dist.barrier()
    fast = {"opt": 1, "sdpa": 1, "pair": 1}
    for world, grp in ((2, pair), (WORLD, allg)):
        if RANK < world:
            mine = [[x.chunk(world)[RANK].clone().pin_memory() for x in b] for b in B]
            for nm, fl in ((f"{world} cards as it runs", {}), (f"{world} cards opt+sdpa+pair", fast)):
                R.append(run(nm, a, dev, mine, {**fl, "sync": grp}, grp, world))
        dist.barrier()
    if RANK == 0:
        (out / "bench.json").write_text(json.dumps(R, indent=1)); print("BENCH COMPLETE", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

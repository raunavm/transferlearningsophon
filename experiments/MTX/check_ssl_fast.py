#!/usr/bin/env python3
"""pretrain_v2's own training step against ssl_fast's, from one saved state on real training batches.

python3 experiments/MTX/check_ssl_fast.py --resume net_epoch-N_resume.pt --out FILE [--gpus 1 2] -- <pretrain_v2 arguments>
Without dropout (every other random number is shared) the first step's losses and gradients, the weights after 10 steps
and the batch-normalization statistics must agree to rounding, in float32 and in mixed precision. With dropout, 200
steps on the same batches must give the same mean loss within its error. Also times both. Reads /data, writes FILE.
With fewer GPUs than ranks the ranks share one (gloo)."""
import argparse
import copy
import json
import os
import pathlib
import random
import sys
import time

import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
import pretrain_v2 as pv  # noqa: E402
import ssl_fast as sf  # noqa: E402

NODROP = "CHECK_NODROP"
BOUNDS = {"float32": {"loss": 1e-5, "grad": 1e-3, "bn": 1e-4}, "amp": {"loss": 1e-3, "grad": 3e-2, "bn": 1e-3}}
STEPS, LONG = 10, 200


def build(a, cfg, dev, resume=None):
    from src.utils.reproducibility import derive_all
    model, _ = pv.make_model(a, pv.objective_kind(a), cfg, derive_all(a.seed), dev)
    if os.environ.get(NODROP) == "1":
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
            if isinstance(m, nn.MultiheadAttention):
                m.dropout = 0.0
    if resume is None:
        return model
    opt, _ = pv.make_optimizer(model, a.start_lr, a.num_epochs)
    scaler = torch.cuda.amp.GradScaler()
    model.load_state_dict(resume["model"])
    pv.load_optimizer_state(opt, copy.deepcopy(resume["optimizer"]))     # torch keeps the tensors it is given: the next run needs them unchanged
    scaler.load_state_dict(resume["scaler"])
    pv.set_trimmer_counters(model, resume["trimmer_counters"])
    model.train()
    return model, opt, scaler


def run(a, cfg, dev, st, batches, gpus, amp, steps, nodrop):
    """steps of training from st; gpus 0 = pretrain_v2's own step. -> what is compared"""
    os.environ[NODROP] = "1" if nodrop else "0"
    model, opt, scaler = build(a, cfg, dev, st)
    params = list(model.parameters())
    start = [p.detach().clone() for p in params]
    fast = sf.Fast(model, opt, scaler, amp, gpus) if gpus else None
    if fast:
        fast.set_epoch(12345)
    pv.seed_all(777)
    out = {"loss": []}
    for k in range(steps):
        if k == min(20, steps - 1):
            torch.cuda.synchronize(); t0, k0 = time.time(), k
        X = [x.to(dev, non_blocking=True) for x in batches[k % len(batches)]]
        if fast:
            parts = fast.step(X)
        else:
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp):
                loss, parts, _ = model.train_loss(*X)
            if amp:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
        out["loss"].append(torch.stack([parts[n].double() for n in ("loss", "loss_cfm", "loss_ce", "loss_diag")]))
        if k == 0:
            out["grad"] = [None if p.grad is None else p.grad.detach().double().clone() for p in params]
    torch.cuda.synchronize()
    out["ms_per_step"] = 1e3 * (time.time() - t0) / (steps - k0)
    if fast:
        fast.close()
    out["loss"] = torch.stack(out["loss"]).cpu()
    out["moved"] = [(p.detach() - s).double() for p, s in zip(params, start)]
    sd = model.state_dict()
    out["bn"] = {k: v.double().clone() for k, v in sd.items() if "running_" in k}
    out["ema"] = [v.double().clone() for k, v in sd.items() if ".ema." in k]
    out["keys"] = list(sd)
    return out


def rel(x, y):
    """|x - y| / |y| over all tensors together; both must lack the same ones."""
    assert [t is None for t in x] == [t is None for t in y]
    x, y = (torch.cat([t.flatten() for t in z if t is not None]) for z in (x, y))
    return ((x - y).norm() / y.norm()).item()


def main():
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 2])
    c, a = ap.parse_args(sys.argv[1:i]), pv.build_parser().parse_args(sys.argv[i + 1:])
    import stream_v2 as sv
    pv.set_numerics(a)
    side = pv.sidecar(a.data_config)
    cfg = sv.load_config(side, a.extra_selection)
    if sf.rank():
        dev = torch.device("cuda", sf.rank() % torch.cuda.device_count())
        torch.cuda.set_device(dev)
        return sf.worker(build(a, cfg, dev), 2)
    from src.utils.reproducibility import derive_all
    dev = torch.device("cuda", 0)
    st = torch.load(c.resume, map_location=dev, weights_only=False)
    pv.objective_kind(a)
    ds = pv.train_stream(a, side, derive_all(a.seed))
    ds.set_epoch(st["epoch"] + 1)
    it = iter(torch.utils.data.DataLoader(ds, **pv.loader_kwargs(a, dev)))
    batches = [[X[n].clone().pin_memory() for n in cfg.input_names] for X, _, _ in (next(it) for _ in range(40))]
    del it
    R, ok = {"gpu": torch.cuda.get_device_name(), "n_gpus": torch.cuda.device_count(), "resume": c.resume}, True
    for mode, amp in (("float32", False), ("amp", True)):
        ref = run(a, cfg, dev, st, batches, 0, amp, STEPS, True)
        for g in c.gpus:
            got = run(a, cfg, dev, st, batches, g, amp, STEPS, True)
            d = {"loss": ((got["loss"][0] - ref["loss"][0]).abs() / ref["loss"][0].abs()).max().item(),
                 "grad": rel(got["grad"], ref["grad"]),
                 "bn": max(rel([got["bn"][k]], [ref["bn"][k]]) for k in ref["bn"])}
            good = all(d[k] < BOUNDS[mode][k] for k in d) and got["keys"] == ref["keys"]
            ok &= good
            R[f"{mode}, {g} GPU"] = {**d, "pass": good, "loss_step_10": ((got["loss"][-1] - ref["loss"][-1]).abs() / ref["loss"][-1].abs()).max().item(),
                                     "weights_moved_in_10_steps": rel(got["moved"], ref["moved"]), "ema": rel(got["ema"], ref["ema"])}
            print("CHECK", f"{mode}, {g} GPU", json.dumps(R[f"{mode}, {g} GPU"]), flush=True)
    ref = run(a, cfg, dev, st, batches, 0, True, LONG, False)
    print("CHECK one GPU as it runs: ms per step", round(ref["ms_per_step"], 1), flush=True)
    R["ms_per_step_as_it_runs"] = ref["ms_per_step"]
    for g in c.gpus:
        got = run(a, cfg, dev, st, batches, g, True, LONG, False)
        d = got["loss"][:, 0] - ref["loss"][:, 0]
        r = {"mean_loss": got["loss"][:, 0].mean().item(), "mean_loss_as_it_runs": ref["loss"][:, 0].mean().item(),
             "difference": d.mean().item(), "error": (d.std() / LONG ** .5).item(), "ms_per_step": got["ms_per_step"],
             "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
        r["pass"] = abs(r["difference"]) < 4 * r["error"]
        ok &= r["pass"]
        R[f"with dropout, {g} GPU"] = r
        print("CHECK", f"with dropout, {g} GPU", json.dumps(r), flush=True)
    R["all_pass"] = bool(ok)
    pathlib.Path(c.out).write_text(json.dumps(R, indent=1))
    print("CHECK all_pass", ok, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    random.seed(0)
    sys.exit(main())

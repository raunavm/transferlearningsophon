#!/usr/bin/env python3
"""Repeat a run's training from a private copy of its last complete epoch and stop at the first batch whose
projections or losses are not finite; say which module gives the first such value, and for which jets.

    catch_bad_gen.py REPORT.json <the arguments of pretrain_v2.py, --out = the private copy>

Same code, jets, weights and random numbers as the run: only checks are added, after each forward pass.
"""
import json
import sys

import torch
import pretrain_v2 as P

REPORT = sys.argv[1]
state = {"n": 0, "top": {}}
make_model = P.make_model


def finite(x):
    return bool(torch.isfinite(x).all())


def tensors(x):
    return [x] if torch.is_tensor(x) else [t for y in x for t in tensors(y)] if isinstance(x, (tuple, list)) else []


def first_bad(model, args):
    """Module outputs, in the order of the forward pass, that are not finite; the largest finite values beside them."""
    rows, handles = [], []

    def hook(name):
        def f(_, inp, out):
            for t in tensors(out):
                if t.is_floating_point():
                    ok = torch.isfinite(t)
                    rows.append({"module": name, "shape": list(t.shape), "dtype": str(t.dtype), "bad": int((~ok).sum()),
                                 "largest": float(t[ok].abs().float().max()) if ok.any() else None,
                                 "input_bad": sum(int((~torch.isfinite(u)).sum()) for u in tensors(inp) if u.is_floating_point())})
        return f
    for name, m in model.named_modules():
        handles.append(m.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            out = model(*args)
    finally:
        for h in handles:
            h.remove()
    return rows, out


def patched(*a, **k):
    model, loss = make_model(*a, **k)

    def before(m, args):
        if m.training:
            state.update(args=args, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                         trim=P.trimmer_counters(m), py=__import__("random").getstate())

    def after(m, args, out):
        if not m.training or len(out) != 3:
            return
        state["n"] += 1
        big = torch.stack([o.detach().abs().max().float() for o in out])
        if finite(big):
            if state["n"] % 200 == 0:
                print("CATCH step", state["n"], "largest class output, jet and generator projections", big.tolist(), flush=True)
            return
        report(m, args, out, big)
    model.register_forward_pre_hook(before)
    model.register_forward_hook(after)
    return model, loss


def report(m, args, out, big):
    bad = [(~torch.isfinite(o)).flatten(1).any(1).nonzero().flatten().tolist() for o in out]
    print("CAUGHT at forward pass", state["n"], "largest", big.tolist(), "jets", bad, flush=True)
    m._forward_hooks.clear()
    m._forward_pre_hooks.clear()

    def again():
        torch.set_rng_state(state["cpu"]); torch.cuda.set_rng_state(state["cuda"])
        __import__("random").setstate(state["py"]); P.set_trimmer_counters(m, state["trim"])
    r = {"step": state["n"], "bad_jets": bad}
    again()
    r["half"], o = first_bad(m, args)
    r["half_again_bad"] = [int((~torch.isfinite(x)).sum()) for x in o]
    m.mod.use_amp = False
    again()
    with torch.autocast("cuda", enabled=False):
        r["full"], o = first_bad(m, args)
    r["full_bad"] = [int((~torch.isfinite(x)).sum()) for x in o]
    j = sorted({i for b in bad for i in b})[:3]
    r["inputs"] = {str(i): {n: x[i].float().cpu().tolist() for n, x in zip("points features vectors mask gen_points gen_features gen_vectors gen_mask".split(), args)
                            if n.startswith("gen")} for i in j}
    json.dump(r, open(REPORT, "w"))
    torch.save({"args": [x.cpu() for x in args], "bad": bad}, REPORT.replace(".json", ".pt"))
    k = next((i for i, x in enumerate(r["half"]) if x["bad"]), None)
    for x in r["half"][max(0, (k or 0) - 6):(k or 0) + 4]:
        print("HALF", x, flush=True)
    print("again bad", r["half_again_bad"], "in full precision bad", r["full_bad"], flush=True)
    for i in j:
        print("JET", i, r["inputs"][str(i)]["gen_vectors"], flush=True)
    sys.exit(0)


if __name__ == "__main__":
    P.make_model = patched
    sys.exit(P.main(sys.argv[2:]))

"""Independent behavioural checks of experiments/MTX/mpm_cfm.py at tag mtx-cfm.2 (CPU, synthetic jets).
Run from anywhere:  python3 audit_cfm.py <repo>   (needs torch, weaver 0.4.17, numpy; no data, no GPU)
"""
import copy, importlib.util, io, math, os, pathlib, sys, tempfile
import numpy as np
import torch

ROOT = pathlib.Path(sys.argv[1]).resolve()
MTX = ROOT / "experiments" / "MTX"
torch.set_num_threads(1)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


from weaver.utils.data.config import DataConfig
dc = DataConfig.load(str(ROOT / "configs" / "arms" / "L188.yaml"), load_observers=False)
NAMES = list(dc.input_dicts["pf_features"])
cfm = load("_cfm_audit", MTX / "mpm_cfm.py")
mpm = cfm.mpm
os.environ[mpm.ENV_FLAG] = "1"
P = 64


def jets(n, seed, flavour_scale=None):
    """Synthetic jets with the arm's 17 inputs. Charged tracks get d0 = s * a, s a fair coin, a ~ per-jet scale."""
    g = torch.Generator().manual_seed(seed)
    f = torch.zeros(n, len(NAMES), P)
    npart = torch.randint(20, 50, (n,), generator=g)
    m = (torch.arange(P)[None, :] < npart[:, None]).float()[:, None, :]
    ix = {v: i for i, v in enumerate(NAMES)}
    eta_j = (torch.rand(n, generator=g) * 4 - 2)
    phi_j = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    deta = torch.randn(n, P, generator=g) * 0.25
    dphi = torch.randn(n, P, generator=g) * 0.25
    logpt = torch.randn(n, P, generator=g) * 1.0 + 1.5
    logpt, _ = logpt.sort(dim=1, descending=True)
    pt = logpt.exp()
    eta, phi = eta_j[:, None] + deta, phi_j[:, None] + dphi
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    e = pt * torch.cosh(eta)
    v = torch.stack([px, py, pz, e], 1) * m
    typ = torch.randint(0, 5, (n, P), generator=g)
    typ = torch.where(torch.rand(n, P, generator=g) < 0.5, torch.zeros_like(typ), typ)    # more charged hadrons
    charged = (typ == 0) | (typ >= 3)
    q = torch.where(charged, torch.where(torch.rand(n, P, generator=g) < 0.5, 1.0, -1.0), torch.zeros(n, P))
    scale = flavour_scale if flavour_scale is not None else torch.rand(n, generator=g) * 0.9 + 0.05
    a = scale[:, None] * (0.5 + torch.rand(n, P, generator=g))
    sgn = torch.where(torch.rand(n, P, generator=g) < 0.5, 1.0, -1.0)
    d0 = torch.where(charged, a * sgn, torch.zeros(n, P))
    dz = torch.where(charged, a * torch.where(torch.rand(n, P, generator=g) < 0.5, 1.0, -1.0) * 0.7, torch.zeros(n, P))
    f[:, ix["part_pt_scale_log"]] = (logpt - 1.7) * 0.7
    f[:, ix["part_e_scale_log"]] = (e.log() - 2.0) * 0.7
    f[:, ix["part_logptrel"]] = (logpt - 6 + 4.7) * 0.7
    f[:, ix["part_logerel"]] = (e.log() - 6 + 4.7) * 0.7
    f[:, ix["part_deltaR"]] = (torch.hypot(deta, dphi) - 0.2) * 4
    f[:, ix["part_charge"]] = q
    for k, name in enumerate(mpm._TYPE_VARS):
        f[:, ix[name]] = (typ == k).float()
    f[:, ix["part_d0"]] = torch.tanh(d0)
    f[:, ix["part_dz"]] = torch.tanh(dz)
    f[:, ix["part_d0err"]] = torch.where(charged, 0.05 + 0.1 * torch.rand(n, P, generator=g), torch.zeros(n, P))
    f[:, ix["part_dzerr"]] = torch.where(charged, 0.05 + 0.1 * torch.rand(n, P, generator=g), torch.zeros(n, P))
    f[:, ix["part_deta"]] = deta * torch.sign(eta_j)[:, None]            # JetClass-II's flipped deta
    f[:, ix["part_dphi"]] = dphi
    f = f * m
    pts = torch.stack([f[:, ix["part_deta"]], f[:, ix["part_dphi"]]], 1)
    return [pts, f, v, m], scale


def fit_table(n=3000):
    (pts, f, v, m), _ = jets(n, 123)
    tidx = cfm.target_index(NAMES)
    raw = cfm.raw_targets(f, v, cfm.jet_momentum(v, m), tidx)
    real = m[:, 0] > 0
    r = raw[real].numpy()
    tid = mpm.id_target(f, *mpm.feature_groups(NAMES)[1:3])[real].numpy()
    r[np.ix_(np.isin(tid, cfm.NEUTRAL_IDS), list(cfm.IP_COLS))] = np.nan
    return cfm.fit_quantiles(r)


Q, REFS = fit_table()


def build(seed=0):
    arch = load("_arch_mtx_audit", MTX / "ParT_sophon_arch_mtx.py")
    torch.manual_seed(seed)
    trunk, _ = arch.get_model(dc, num_classes=None, fc_params=None)
    net = cfm.MPMCFMNet(trunk, NAMES, mask_rate=0.4, dec_layers=4, dec_heads=4, quantiles=Q, references=REFS)
    for mm in net.modules():
        if type(mm).__name__ == "SequenceTrimmer":
            mm._counter = 5                      # past weaver's five-call warm-up, as in any real epoch
    return net


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    return ok


def main():
    res = []
    model = build()
    n_trunk = sum(p.numel() for p in model.trunk.parameters())
    print("trunk parameters", n_trunk, "decoder+heads", sum(p.numel() for p in model.decoder.parameters()))

    # 1. whole-forward leak test (eval mode: BatchNorm uses running statistics, trimmer deterministic)
    model.eval()
    ins, _ = jets(8, 1)
    with torch.no_grad():
        torch.manual_seed(5)
        o1 = model(*ins)
        drop_rows = o1["raw"].shape[0]
        # change every input of the dropped particles EXCEPT their pT-rank order: redo the same mask by reseeding
        torch.manual_seed(5)
        mod = model.trunk.mod
        x, v, mk, _ = mod.trimmer(ins[1], ins[2], ins[3], None)
        drop = mpm.draw_mask(mk, 0.4)
        f2, v2 = ins[1].clone(), ins[2].clone()
        keep_pt = f2[:, model.pt_idx, :].clone()
        f2.permute(0, 2, 1)[:, :drop.shape[1]][drop] += 3.0
        f2[:, model.pt_idx, :] = keep_pt                                   # pT (the rank the decoder is given) unchanged
        v2.permute(0, 2, 1)[:, :drop.shape[1]][drop] *= 3.0
        torch.manual_seed(5)
        o2 = model(ins[0], f2, v2, ins[3])
    res.append(check("1 decoder output is blind to the dropped particles' inputs (eval)",
                     torch.equal(o1["sel"], o2["sel"]) and torch.equal(o1["id_logits"], o2["id_logits"]),
                     f"rows {drop_rows}, max |diff| {float((o1['sel'] - o2['sel']).abs().max()):.2e}"))
    res.append(check("1b the targets DID change (the test perturbs what it claims)", not torch.equal(o1["raw"], o2["raw"])))

    # 1c. train mode: BatchNorm batch statistics include the dropped particles -> how large is that path?
    model.train()
    for mm in model.modules():
        if isinstance(mm, torch.nn.Dropout):
            mm.p = 0.0
    mod.trimmer.enabled = False
    torch.manual_seed(5); o1 = model(*ins)
    torch.manual_seed(5); o2 = model(ins[0], f2, v2, ins[3])
    rel = float((o1["sel"] - o2["sel"]).abs().max() / o1["sel"].abs().max())
    print(f"INFO  1c train-mode change of the decoder output through BatchNorm batch statistics, batch of 8 jets: {rel:.3e} relative")
    mod.trimmer.enabled = True

    # 2. gradients: objective reaches trunk blocks and embed, not the class-attention blocks; diag reaches nothing upstream
    model = build(); model.train()
    ins, _ = jets(16, 2)
    torch.manual_seed(1)
    L, _ = model.terms(model(*ins))
    g_obj = torch.autograd.grad(L["loss"], [p for p in model.parameters()], allow_unused=True, retain_graph=True)
    named = dict(zip([n for n, _ in model.named_parameters()], g_obj))
    blocks = sum(float(g.abs().sum()) for n, g in named.items() if n.startswith("trunk.mod.blocks.") and g is not None)
    embed = sum(float(g.abs().sum()) for n, g in named.items() if n.startswith("trunk.mod.embed.") and g is not None)
    pair = sum(float(g.abs().sum()) for n, g in named.items() if n.startswith("trunk.mod.pair_embed.") and g is not None)
    cls = [n for n, g in named.items() if (n.startswith("trunk.mod.cls_") or n.startswith("trunk.mod.norm")) and g is not None and float(g.abs().sum()) > 0]
    res.append(check("2 objective gradient reaches particle blocks, embedding and pair embedding", blocks > 0 and embed > 0 and pair > 0,
                     f"blocks {blocks:.2e} embed {embed:.2e} pair {pair:.2e}"))
    res.append(check("2b no gradient to class-attention blocks, class token or final norm", not cls, str(cls[:3])))
    g_diag = torch.autograd.grad(L["loss_diag"], [p for p in model.parameters()], allow_unused=True, retain_graph=True)
    leak = [n for (n, _), g in zip(model.named_parameters(), g_diag) if g is not None and float(g.abs().sum()) > 0 and not n.startswith("decoder.diag.")]
    res.append(check("2c diagnostic loss trains the diagnostic head only", not leak, str(leak[:3])))
    untrained_by_obj = [n for n, g in named.items() if n.startswith("decoder.diag.") and g is not None and float(g.abs().sum()) > 0]
    res.append(check("2d objective does not train the diagnostic head", not untrained_by_obj))

    # 3. neutral particles: IP targets are fresh noise, not the transform of 0; charged keep their value
    model.eval()
    torch.manual_seed(3); out = model(*ins)
    z = model.decoder.qt.transform(out["raw"]).float()
    neutral = (out["tid"] == 2) | (out["tid"] == 3)
    res.append(check("3 the fitted table maps charged d0 targets to ~N(0,1)", abs(float(z[~neutral, 3].mean())) < 0.15 and abs(float(z[~neutral, 3].std()) - 1) < 0.2,
                     f"mean {float(z[~neutral, 3].mean()):.3f} sd {float(z[~neutral, 3].std()):.3f}"))

    # 4. validation determinism and independence of training RNG position
    def val_once(seed):
        acc = {}
        torch.manual_seed(seed)
        with torch.no_grad():
            for s in (11, 12):
                b, _ = jets(16, s)
                model.val_batch(b, {"_jet_label": torch.randint(161, 188, (16,))}, torch.device("cpu"), acc)
        return model.val_summary(acc)["loss"]
    a, b_, c = val_once(9), val_once(9), val_once(10)
    res.append(check("4 validation loss is a function of the seed alone", a == b_ and a != c, f"{a:.6f} {b_:.6f} {c:.6f}"))

    # 5. checkpoint round trip incl. EMA and quantile buffers; strict load
    sd = copy.deepcopy(model.state_dict())
    m2 = build(seed=99)
    missing, unexpected = m2.load_state_dict(sd, strict=True), None
    m2.eval()
    torch.manual_seed(3); o_a = model(*ins); torch.manual_seed(3); o_b = m2(*ins)
    ema_keys = [k for k in sd if k.startswith("decoder.cfm.ema.")]
    res.append(check("5 state dict round trip reproduces the forward; EMA and table travel with it",
                     torch.equal(o_a["sel"], o_b["sel"]) and len(ema_keys) > 0 and "decoder.qt.quantiles" in sd, f"{len(ema_keys)} EMA tensors"))

    # 6. EMA moves only in training steps, by 0.001 of the difference
    model.train()
    before = {k: v.clone() for k, v in model.decoder.cfm.ema.named_buffers()}
    w = {k: v.detach().clone() for k, v in model.decoder.cfm.mlp.named_parameters()}
    torch.manual_seed(1); model.train_loss(*ins)
    after = dict(model.decoder.cfm.ema.named_buffers())
    k0 = next(iter(before))
    exp = before[k0] * 0.999 + w[k0] * 0.001
    res.append(check("6 EMA update is 0.999 / 0.001 per training step", torch.allclose(after[k0], exp, atol=1e-7)))
    model.eval(); b4 = after[k0].clone(); torch.manual_seed(1)
    with torch.no_grad():
        model.terms(model(*ins))
    res.append(check("6b no EMA update outside train_loss", torch.equal(dict(model.decoder.cfm.ema.named_buffers())[k0], b4)))

    # 7. optimizer: weaver's Ranger over model.parameters(): does the unused class-attention path drift?
    from weaver.utils.nn.optimizer.ranger import Ranger
    model = build(); model.train()
    opt = Ranger(model.parameters(), lr=5e-4)
    cls0 = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("trunk.mod.cls_")}
    for step in range(8):
        b, _ = jets(16, 100 + step)
        opt.zero_grad(); loss, _, _ = model.train_loss(*b); loss.backward(); opt.step()
    drift = max(float((p.detach() - cls0[n]).abs().max()) for n, p in model.named_parameters() if n in cls0)
    res.append(check("7 class-attention tensors stay at their initial values under Ranger (8 steps)", drift == 0.0, f"max drift {drift:.2e}"))
    print("\nSUMMARY", sum(res), "of", len(res), "passed")


if __name__ == "__main__":
    main()

"""python3 micro_train.py <repo> [steps]
End-to-end behaviour on synthetic jets (CPU): does the flow-matching objective, as coded at mtx-cfm.2, learn the
SIZE of a coin-flip-signed impact parameter from context, and does that reach the encoder's particle tokens?
Each jet has a hidden scale; every charged track has d0 = (+/-) scale * U(0.5, 1.5), sign a fair coin."""
import importlib.util, sys, time
import numpy as np
import torch

sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
HERE = __import__("pathlib").Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("a", HERE / "audit_cfm.py")
A = importlib.util.module_from_spec(spec)
_main = None
src = open(HERE / "audit_cfm.py").read().replace('if __name__ == "__main__":\n    main()', "")
exec(compile(src, "audit_cfm.py", "exec"), A.__dict__)
cfm, mpm, jets, build = A.cfm, A.mpm, A.jets, A.build
torch.set_num_threads(2)
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
B = 48


def tokens(model, n=600, seed=777):
    """Mean visible-particle token of full jets (nothing masked), and each jet's hidden scale."""
    model.eval()
    ins, scale = jets(n, seed)
    with torch.no_grad():
        mod = model.trunk.mod
        x, v, m, _ = mod.trimmer(ins[1], ins[2], ins[3], None)
        z, _ = model.encode(x, v, m)                                      # (P, N, C)
        w = m.squeeze(1).t().unsqueeze(-1).float()
        pooled = (z * w).sum(0) / w.sum(0)
    return pooled.numpy(), scale.numpy()


def r2(xa, ya, xb, yb):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xa)
    return Ridge(alpha=1.0).fit(sc.transform(xa), ya).score(sc.transform(xb), yb)


def sample_check(model, n=400, seed=888):
    """CFM samples (EMA weights) of masked charged tracks: correlation of sampled |tanh d0| with the jet's scale."""
    model.eval()
    ins, scale = jets(n, seed)
    with torch.no_grad():
        torch.manual_seed(1)
        out = model(*ins)
        L, ex = model.terms(out)
        charged = ~ex["neutral"]
        idx = charged.nonzero().flatten()
        noise = torch.randn(len(idx), 7)
        zs = model.decoder.cfm.generate(noise, ex["ctxt"][idx])
        rs = model.decoder.qt.inverse(zs)
        rs_raw = model.decoder.qt.inverse(model.decoder.cfm.generate(noise, ex["ctxt"][idx], ema=False))
    s = scale[out["jet"][idx]].numpy()
    samp, true = rs[:, cfm.D0].abs().numpy(), out["raw"][idx, cfm.D0].abs().numpy()
    lo, hi = s < np.quantile(s, 1 / 3), s > np.quantile(s, 2 / 3)
    raw_s = rs_raw[:, cfm.D0].abs().numpy()
    return {"rows": int(len(idx)), "corr_sample_vs_scale": float(np.corrcoef(samp, s)[0, 1]),
            "corr_sample_noEMA_vs_scale": float(np.corrcoef(raw_s, s)[0, 1]),
            "noEMA_mean_low_scale": float(raw_s[lo].mean()), "noEMA_mean_high_scale": float(raw_s[hi].mean()),
            "corr_true_vs_scale": float(np.corrcoef(true, s)[0, 1]),
            "sample_mean_low_scale": float(samp[lo].mean()), "sample_mean_high_scale": float(samp[hi].mean()),
            "true_mean_low_scale": float(true[lo].mean()), "true_mean_high_scale": float(true[hi].mean()),
            "sample_positive_share": float((rs[:, cfm.D0] > 0).float().mean()), "val_loss_cfm": float(L["loss_cfm"])}


def main():
    from weaver.utils.nn.optimizer.ranger import Ranger
    model = build(seed=0)
    xa, ya = tokens(model, 600, 777); xb, yb = tokens(model, 600, 778)
    print(f"untrained: R2(mean token -> jet scale) = {r2(xa, ya, xb, yb):.3f}", flush=True)
    print("untrained samples:", sample_check(model), flush=True)
    opt = Ranger(model.parameters(), lr=5e-4)
    model.train(); t0 = time.time(); hist = []
    for step in range(STEPS):
        ins, _ = jets(B, 10_000 + step)
        opt.zero_grad()
        loss, parts, _ = model.train_loss(*ins)
        loss.backward(); opt.step()
        hist.append([float(parts["loss_cfm"]), float(parts["loss_ce"]), float(parts["loss_diag"])])
        if (step + 1) % 100 == 0:
            h = np.mean(hist[-100:], 0)
            print(f"step {step + 1}: cfm {h[0]:.4f} id-ce {h[1]:.4f} diag {h[2]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            model.train()
    assert all(np.isfinite(hist).ravel())
    xa, ya = tokens(model, 600, 777); xb, yb = tokens(model, 600, 778)
    print(f"trained {STEPS} steps: R2(mean token -> jet scale) = {r2(xa, ya, xb, yb):.3f}", flush=True)
    print("trained samples:", sample_check(model), flush=True)


main()

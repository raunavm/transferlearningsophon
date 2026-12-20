import pathlib, shutil, subprocess, sys
"""Plant one bug at a time in a scratch copy of the repo and run the fast masked-particle tests.
    python3 mutate.py <repo> <scratch dir> [M1 M4 ...]
KILLED = a test failed (good). SURVIVED = every test passed with the bug in place (a hole in the tests)."""
SRC = pathlib.Path(sys.argv[1]).resolve()
DST = pathlib.Path(sys.argv[2]).resolve() / "repo"
F = "experiments/MTX/mpm_cfm.py"
MUT = [
 ("M1 encoder sees the masked particles", F, "z, _ = self.encode(x, v, enc_mask)", "z, _ = self.encode(x, v, mask)"),
 ("M2 velocity target sign flipped", F, "- (eps - x0)).square()", "- (x0 - eps)).square()"),
 ("M3 diagnostic head not detached", F, "dec.diag(sel.detach().float())", "dec.diag(sel.float())"),
 ("M4 neutral IP targets not replaced by noise", F, "            ip[neutral] = torch.randn(int(neutral.sum()), len(IP_COLS), device=z.device)\n", ""),
 ("M5 d0 lifetime sign inverted", F, "d0t.abs() * s_d0, f[4]", "d0t.abs() * (-s_d0), f[4]"),
 ("M6 d0 keeps its raw sign (no lifetime signing)", F, "d0t.abs() * s_d0, f[4]", "d0t, f[4]"),
 ("M7 dz lifetime sign inverted", F, "torch.sign(z0 * (jet_eta - trk_eta))", "torch.sign(z0 * (trk_eta - jet_eta))"),
 ("M8 EMA copy never updated", F, "            self.decoder.cfm.ema_update()          # as VectorDiffuser.get_loss: before the optimizer step\n", ""),
 # -ca 20 Dec: M8 as written leaves the if-block empty (a syntax error); M8b is the same bug as valid code
 ("M8b EMA update replaced by pass", F, "self.decoder.cfm.ema_update()          # as VectorDiffuser", "pass  # as VectorDiffuser"),
 ("M9 interpolant reversed", F, "xt = (1 - t) * x0 + t * eps", "xt = t * x0 + (1 - t) * eps"),
 ("M10 ID weight 1.0 instead of 0.3", F, "ID_WEIGHT = 0.3", "ID_WEIGHT = 1.0"),
 ("M11 mask tokens cannot attend to each other", F, "self.decoder(z, drop, ~mask.squeeze(1), pt)", "self.decoder(z, drop, ~enc_mask.squeeze(1), pt)"),
 ("M12 fold of signed bins off by one", F, "return torch.where(b > k, b - k - 1, k - b)", "return torch.where(b > k, b - k, k - b)"),
 ("M13 sampler integrates 0 -> 1", F, "times = torch.linspace(1, 0, steps, device=x1.device)", "times = torch.linspace(0, 1, steps, device=x1.device)"),
 ("M14 eta/phi targets not clipped", F, "f[1].clamp(-c, c), f[2].clamp(-c, c)", "f[1], f[2]"),
 ("M15 validation t random, not on the grid", F, "if self.training else val_times(n, z.device))", "if True else val_times(n, z.device))"),
 ("M16 jet axis from the trimmed particles only", F, "jet_p = jet_momentum(lorentz_vectors, mask)                     # every real particle, before trimming\n            x, v, mask, _ = mod.trimmer(features, lorentz_vectors, mask, None)",
      "x, v, mask, _ = mod.trimmer(features, lorentz_vectors, mask, None)\n            jet_p = jet_momentum(v, mask)"),
 ("M17 quantile fit includes neutral IP zeros", "experiments/MTX/cfm_quantiles.py", "            r[np.ix_(neutral, list(cfm.IP_COLS))] = np.nan\n", ""),
 ("M19 CFM loss weight 0 (ID only)", F, "CFM_WEIGHT = 1.0", "CFM_WEIGHT = 0.0"),
 ("M20 targets taken from the kept particles, not the masked", F, "raw = raw_targets(x, v, jet_p, self.target_idx)[drop]", "raw = raw_targets(x, v, jet_p, self.target_idx)[drop.roll(1, 0)]"),
 ("M21 dz target uses d0's sign", F, "dzt.abs() * s_z0, f[6]", "dzt.abs() * s_d0, f[6]"),
 ("M22 label smoothing dropped", F, "ID_LABEL_SMOOTHING = 0.1", "ID_LABEL_SMOOTHING = 0.0"),
 ("M23 mask rate applied to padded slots too", "experiments/MTX/mpm.py", "score = score.masked_fill(~real, 2.0)", "score = score"),
 ("M24 gate g2 accepts any order", "experiments/MTX/mpm_smoke_gate.py", "return None not in v and all(a > b for a, b in zip(v, v[1:]))", "return None not in v"),
 ("M25 gate g1 compares |d0| with the marginal only", "experiments/MTX/mpm_smoke_gate.py", 'CFM_PT_BASELINE = ("abs_d0", "abs_dz")', "CFM_PT_BASELINE = ()"),
 # -ca 20 Dec: the user's g2 rule (3a) replaced the strict order as the pass criterion; M24 still hits the strict order,
 # which the gate records beside it. M26, M27 plant the two halves of the new rule.
 ("M26 gate g2 ignores adjacent pairs inverted beyond 2 sigma", "experiments/MTX/mpm_smoke_gate.py", "margin_sigma and not inverted)", "margin_sigma)"),
 ("M27 gate g2 heavy-light margin at 0 sigma", "experiments/MTX/mpm_smoke_gate.py", "G2_HEAVY_SIGMAS = 3.0", "G2_HEAVY_SIGMAS = 0.0"),
 # -ca 20 Dec (user brief 2c): saturated tanh(d0), tanh(dz) at the table's edge interpolate; M28 restores sklearn's rule
 ("M28 d0/dz edge values clip as in sklearn (old rule)", F, "EDGE_INTERPOLATED = (D0, DZ)", "EDGE_INTERPOLATED = ()"),
]
only = sys.argv[3:]
for name, f, a, b in MUT:
    if f is None or (only and name.split()[0] not in only):
        continue
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns(".git", "figures", "paper", "results", "*.pdf"))
    p = DST / f
    s = p.read_text()
    if s.count(a) != 1:
        print(f"SKIP  {name}: pattern found {s.count(a)} times"); continue
    p.write_text(s.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_mpm_cfm.py", "tests/test_mpm_decoder.py", "tests/test_mpm_smoke.py", "tests/test_mpm.py", "tests/test_mpm_finetune_rule.py",
                        "-q", "-x", "-p", "no:cacheprovider"], cwd=DST, capture_output=True, text=True, timeout=900)
    tail = [l for l in r.stdout.splitlines() if l.startswith("FAILED") or " passed" in l or " failed" in l or "error" in l.lower()]
    killed = r.returncode != 0
    print(f"{'KILLED  ' if killed else 'SURVIVED'}  {name}  | {tail[0][:150] if tail else ''}", flush=True)

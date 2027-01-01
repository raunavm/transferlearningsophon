"""Values and significance of every pair of models for the paper's measures, from a worktree's experiments/FIGS/data/v2.
    python3 scripts/ops/paper_facts.py WORKTREE > docs/ops/final_paper/facts_0101.txt"""
import itertools, json, pathlib, sys
import numpy as np
D = pathlib.Path(sys.argv[1]) / "experiments/FIGS/data/v2"
J = lambda p: json.loads((D / p).read_text())
r3 = lambda s: [f"mtx-{s}-s{k}" for k in (1, 2, 3)]
S = {"188": r3("l188"), "17": r3("r16q1"), "ssl": r3("mpmcfm"), "untrained": [f"initbn-s{k}" for k in (1, 2, 3)], "162": r3("l162"), "43": r3("r42q1"),
     "random": ["mtx-rand2p1-s1", "mtx-rand2p2-s2", "mtx-rand2p3-s1", "mtx-rand2p4-s2", "mtx-rand2p5-s2"],
     "flavf0": r3("flavf0"), "flavf1r": r3("flavf1r"), "flavf1": r3("flavf1")}
print(__doc__.splitlines()[0])
print("Differences a - b: d +- u, u = runs' SDs of both models and the test sample's error in quadrature; SIG means |d| > 3u, ns not. Runs are values of one pretraining each.")
print("flavf0 = four-quark decays in one label, flavf1r = split at random, flavf1 = split by b quarks\n")
def show(name, v, test):
    print("==", name)
    print("   " + "   ".join(f"{k} {np.mean(x):.2f}+-{np.std(x, ddof=1):.2f}" for k, x in v.items()))
    for a in v:
        row = []
        for b in v:
            if a != b:
                d = np.mean(v[a]) - np.mean(v[b]); u = np.sqrt(np.var(v[a], ddof=1) + np.var(v[b], ddof=1) + test(a, b) ** 2)
                row.append(f"{b}: {d:+.2f}+-{u:.2f} {'SIG' if abs(d) > 3 * u else 'ns'}")
        print(f"   {a} - " + "; ".join(row))
    print()
show("JetClass-II accuracy (%), attentive probe, frozen, 958,933 jets [test error 0.07 assumed independent]",
     {k: [100 * J(f"attn/{m}.json")["test_accuracy"] for m in ms] for k, ms in S.items()}, lambda a, b: .07)
ft = {**J("budget/metrics.json")["cells"]} if (D / "budget/metrics.json").exists() else {}
ssl = J("budget/ssl_metrics.json")["cells"]
big, bs = J("large_pairs/rejection.json"), J("large_pairs/rejection_ssl.json")
for pair, what in (("bb_vs_cc", "charm rejection, X->bb against X->cc"), ("qcd_b_vs_light", "QCD b against light rejection")):
    for ro in ("attentive", "fine-tuned"):
        a, b = big[pair][ro]["0.9"], bs[pair][ro]["0.9"]
        v = {k: x["rejection"] for k, x in a["sets"].items() if k in (*S, "scratch", "initbn", "untrained")}
        v["ssl"] = b["sets"]["ssl"]["rejection"]
        rat = {**a["ratios"], **b["ratios"]}
        own = {**{k: x["test"] for k, x in a["sets"].items()}, "ssl": b["sets"]["ssl"]["test"]}
        def test(x, y):
            r = rat.get(f"{x}/{y}") or rat.get(f"{y}/{x}")
            return r["test_difference"] if r else float(np.hypot(own[x], own[y]))
        show(f"{what} at 90% signal efficiency, {ro}, large samples", v, test)
        print("   times as much background as 188: " + ", ".join(f"{k} {np.mean(v['188']) / np.mean(x):.2f}" for k, x in v.items()) + "\n")
a = J("bb_angle/summary.json")["pooled"]
t = {**a["test_difference"]}
show("opening angle of the two b quarks, accuracy in ten intervals (%), mean particle token, frozen", {k: [100 * x for x in v["accuracy"]] for k, v in a["sets"].items()},
     lambda x, y: 100 * t.get(f"{x}/{y}", t.get(f"{y}/{x}", 0)))
show("the same, share within one interval (%) [test error 0.07 assumed]", {k: [100 * x for x in v["within_one_bin"]] for k, v in a["sets"].items()}, lambda x, y: .07)
for sig in ("xbb", "xbs"):
    v = {}
    for k, ms in S.items():
        ps = [D / f"xbx_v3/{'ssl' if k == 'ssl' else 'pooled'}/{sig}/{m.replace('initbn', 'init')}.json" for m in ms]
        if all(p.exists() for p in ps):
            v[k] = [100 * json.loads(p.read_text())["signals"][sig]["linear"]["eps_s_at_star"] for p in ps]
    show(f"{sig}: signal efficiency at 1% QCD (%), linear probe on the mean particle token, frozen [test error 0.4 assumed; the build uses eq. (resonancevariance)]", v, lambda a, b: .4)

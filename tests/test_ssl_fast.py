"""experiments/MTX/ssl_fast.py on CPU: the shares of two ranks add up to the one-GPU step (batch normalization held at
its running statistics; the GPU check, experiments/MTX/check_ssl_fast.py, covers the synchronized one), and the
all-tensor Ranger update is weaver's."""
import copy
import random
import sys

import pytest

torch = pytest.importorskip("torch")
from test_mpm_cfm import MTX, _synth, needs_0417, real_net, table0417  # noqa: E402,F401

sys.path.insert(0, str(MTX))


def _still(net):
    """Training mode without dropout and with batch normalization at its running statistics."""
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if isinstance(m, torch.nn.MultiheadAttention):
            m.dropout = 0.0
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    return net


def _grads(net):
    return {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


@needs_0417
@pytest.mark.parametrize("world", (1, 2, 3))
def test_the_shares_add_up_to_the_step_as_it_runs(real_net, world):  # noqa: F811
    import ssl_fast as SF
    one, many = _still(copy.deepcopy(real_net)), _still(copy.deepcopy(real_net))
    with torch.no_grad():                                         # running statistics of real inputs, not 0 and 1
        one.trunk.mod.embed.input_bn.running_var.fill_(1.7)
        many.trunk.mod.embed.input_bn.running_var.fill_(1.7)
    ins = _synth(25, 4)
    torch.manual_seed(3), random.seed(3)                          # the trimmer draws from `random`
    loss, parts, _ = one.train_loss(*ins)
    loss.backward()
    SF._prepare(many, 1)
    torch.manual_seed(3), random.seed(3)
    batch = SF.draw(many, ins)
    got = 0
    for r in range(world):
        share, p = SF.share_loss(many, batch, r, world)
        share.backward()
        got = got + p
    for k, name in enumerate(("loss", "loss_cfm", "loss_ce", "loss_diag")):
        assert got[k].item() == pytest.approx(parts[name].item(), rel=2e-5), name
    a, b = _grads(one), _grads(many)
    assert set(a) == set(b) and len(a) > 200
    top = max(g.norm() for g in a.values())
    for n in a:
        assert (a[n] - b[n]).norm() < 1e-3 * a[n].norm() + 1e-6 * top, n


def test_the_all_tensor_ranger_step_is_weavers():
    pytest.importorskip("weaver")
    from weaver.utils.nn.optimizer.ranger import Ranger
    import ssl_fast as SF
    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(s)) for s in ((7, 3), (5,), (2, 2, 2), (4,))]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    oa, ob = Ranger(a, lr=5e-4), Ranger(b, lr=5e-4)
    for k in range(40):                                           # past RAdam's warm-up and several Lookahead steps
        for i, (p, q) in enumerate(zip(a, b)):
            if i < 3:                                             # the last tensor never gets a gradient
                p.grad = torch.randn(p.shape) * 10 ** (i - 1)
                q.grad = p.grad.clone()
        if k == 25:
            oa.param_groups[0]["lr"] = ob.param_groups[0]["lr"] = 1e-4
        oa.step()
        SF.ranger_step(ob)
        assert oa.step_counter == ob.step_counter
        for p, q in zip(a, b):
            torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-8)
            torch.testing.assert_close(oa.state[p]["cached_params"], ob.state[q]["cached_params"], rtol=1e-6, atol=1e-8)
    import pretrain_v2 as pv
    sa, sb = pv.optimizer_state(oa), pv.optimizer_state(ob)
    assert sa["step_counter"] == sb["step_counter"] and str(sa["inner"].keys()) == str(sb["inner"].keys())
    for k, s in sa["inner"]["state"].items():
        assert s.keys() == sb["inner"]["state"][k].keys() and s["step"] == sb["inner"]["state"][k]["step"]


def test_the_two_gpu_specs_check_first_and_wait_for_the_old_job_to_go():
    import importlib.util
    import subprocess

    import yaml
    s = importlib.util.spec_from_file_location("build_mtx_launch_fast", MTX.parents[1] / "scripts/build_mtx_launch.py")
    B = importlib.util.module_from_spec(s)
    s.loader.exec_module(B)
    old, new = B.v2_mpm_cfm_seed_specs("t", (2,)), B.v2_mpm_cfm_fast_specs("t", (2,))
    cmd = lambda t: next(x for x in t.splitlines() if "pretrain_v2.py --seed" in x).split(" 2>&1")[0]  # noqa: E731
    (o,), (n,) = old.values(), new.values()
    assert cmd(n) == cmd(o) + " --fast 2"                       # the recipe's command, unchanged
    c = yaml.safe_load(n)["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == "2" and yaml.safe_load(n)["metadata"]["name"] == "mtx2-mpmcfm-s2-fast-raunav"
    text = c["args"][0]
    at = [text.index(k) for k in ("check_ssl_fast.py", "exit 42; }", "FAST_READY", "until [ -f ${RUN}/FAST_GO ]", "LAST=-1", "pretrain_v2.py --seed")]
    assert at == sorted(at) and subprocess.run(["bash", "-n"], input=text, text=True).returncode == 0


def test_the_two_gpu_jobs_keep_off_every_faulty_node():
    """22 Dec: all three landed on ry-gpu-08, which refuses two-GPU pods."""
    import importlib.util
    s = importlib.util.spec_from_file_location("build_mtx_launch_nodes", MTX.parents[1] / "scripts/build_mtx_launch.py")
    B = importlib.util.module_from_spec(s)
    s.loader.exec_module(B)
    for text in B.v2_mpm_cfm_fast_specs("t").values():
        line = next(ln for ln in text.splitlines() if "ry-gpu-01.sdsc" in ln)
        assert all(f'"{n}"' in line for n in B.V2_BAD_NODES + B.V2_LATER_BAD_NODES)


def test_the_two_gpu_jobs_ask_for_cards_that_hold_the_check():
    """22 Dec: run 3's check ran out of memory on 16 GB cards (its reference is the one-GPU step on the whole batch)."""
    import importlib.util
    s = importlib.util.spec_from_file_location("build_mtx_launch_cards", MTX.parents[1] / "scripts/build_mtx_launch.py")
    B = importlib.util.module_from_spec(s)
    s.loader.exec_module(B)
    assert not [g for g in B.SSL_FAST_GPUS if "16GB" in g]
    assert all("16GB" not in text for text in B.v2_mpm_cfm_fast_specs("t").values())

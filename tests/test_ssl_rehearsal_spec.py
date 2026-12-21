"""The self-supervised pipeline's dress rehearsal (scripts/build_ssl_rehearsal_job.py, user 20 Dec): one Job on one GPU
of SSL_GPUS, five steps in order, each in its own subshell with its STEP line, the smoke folder read and never written,
the fine-tuning step the budget builder's own cell script (self-supervised init lines included); and the budget builder's
spec() still the clone preamble plus cell_script()."""
import importlib.util
import pathlib
import re
import subprocess

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load("_reh", "scripts/build_ssl_rehearsal_job.py")
B = _load("_reh_bfb", "scripts/build_ft_budget_jobs.py")
L = _load("_reh_launch_t", "scripts/build_mtx_launch.py")
NAME, TEXT = R.rehearsal_spec("mtx-sslreh-test")
DOC = yaml.safe_load(TEXT)
POD = DOC["spec"]["template"]["spec"]
SCRIPT = POD["containers"][0]["args"][0]
SRC = L.MPM_CFM_SMOKE1_DIR


def test_one_job_one_gpu_of_the_ssl_list_and_the_rules():
    assert NAME == "mtx2-ssl-rehearsal-raunav" and DOC["metadata"]["name"] == NAME and len(NAME) <= 63
    assert DOC["kind"] == "Job" and DOC["spec"]["backoffLimit"] == 1 and "completions" not in DOC["spec"]
    res = POD["containers"][0]["resources"]
    assert res["requests"]["nvidia.com/gpu"] == "1" == res["limits"]["nvidia.com/gpu"]
    terms = {e["key"]: e for e in POD["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
             ["nodeSelectorTerms"][0]["matchExpressions"]}
    assert terms["topology.kubernetes.io/region"]["values"] == ["us-west"]
    assert tuple(terms["nvidia.com/gpu.product"]["values"]) == L.SSL_GPUS
    assert set(L.V2_BAD_NODES + L.V2_LATER_BAD_NODES) <= set(terms["kubernetes.io/hostname"]["values"])
    claims = {v["name"]: v.get("persistentVolumeClaim", {}).get("claimName") for v in POD["volumes"]}
    assert claims["data"] == "transfer-learning-vol"
    assert "ConfigMap" not in TEXT and "configMap" not in TEXT and "secret" not in TEXT.lower()
    assert '[ "${USED}" -le 90 ]' in SCRIPT and "-le 85" not in SCRIPT
    assert "nvidia-smi --query-gpu=name" in SCRIPT


def test_five_steps_in_order_each_reported_and_none_stops_the_next():
    names = re.findall(r'echo "STEP (\w+) rc=\$\{RC\} seconds=\$\{DT\}"', SCRIPT)
    assert names == ["extract", "meantoken", "attn", "convert", "finetune"]
    before = SCRIPT[:SCRIPT.index("T0=$(date +%s)")]
    assert before.rstrip().endswith('T_ALL=$(date +%s)') and "\nset +e\n" in before
    assert SCRIPT.count("(\nset -euo pipefail\n") == 5 and SCRIPT.count("\nRC=$?\n") == 5
    assert SCRIPT.rstrip().endswith('[ -z "${FAILED}" ] || exit 42')
    assert subprocess.run(["bash", "-n"], input=SCRIPT, text=True).returncode == 0


def test_the_smoke_folder_is_read_never_written():
    for ln in SCRIPT.splitlines():
        assert not re.search(rf"(--out|touch|mkdir -p|rm -rf|>|>>) {re.escape(SRC)}\b", ln), ln
        assert not re.search(rf"ln -s\S* \S+ {re.escape(SRC)}", ln), ln
    assert f"--run-dir {SRC} " in SCRIPT and f"--src {SRC}/net_epoch-1_state.pt" in SCRIPT
    assert "src_sha256_before.txt" in SCRIPT and "smoke-folder-changed" in SCRIPT
    for out in re.findall(r"--out (\S+)", SCRIPT):
        assert out.startswith((R.LOCAL, R.REH, "${RUN}", "${CELL}", "${CFG}", "/workspace/")), out
    assert re.search(rf"CELL={re.escape(R.REH)}/ft/\S+;;", SCRIPT)


def test_each_step_is_the_pipeline_s_own_command_at_its_smallest_size():
    J = _load("_reh_jb", "scripts/build_jc2bal_jobs.py")
    assert SCRIPT.count("python3 experiments/EVAL/extract_v2.py") == 1 and "--checkpoints 1 " in SCRIPT
    assert "extract train_N100000 /data/finetune/jc2_bal/train_N100000_s1.parquet 0" in SCRIPT
    assert f"extract test /data/finetune/jc2_bal/test.parquet {R.TEST_JETS}" in SCRIPT
    assert 'pp.jc2bal(pb' in SCRIPT and 'pb.set_grid("v5")' in SCRIPT
    assert (f"--train {J.BAL}/{J.ATTN_SMOKE_TRAIN}.parquet" in SCRIPT
            and f"--epochs {J.ATTN_SMOKE_EPOCHS} --check-labels {J.ATTN_LABELS}" in SCRIPT)
    # the convert step's check is the fine-tuning cells' own (smoke_checks.py fresh-check), on the JetClass-II network
    convert = SCRIPT[SCRIPT.index("python3 experiments/FT/mpm_init.py --src " + SRC):SCRIPT.index('echo "STEP convert')]
    assert re.sub(r"\\\n\s+", "", convert).count(
        f"python3 experiments/FT/smoke_checks.py fresh-check --src {SRC}/net_epoch-1_state.pt "
        f"--trunk {R.LOCAL}/convert/init.trunk.pt --network {B.TASKS['jc2b'][3]} --data-config {B.TASKS['jc2b'][1]} "
        f"--num-classes 188 --fresh-prefix mod.cls_token mod.cls_blocks. mod.norm. --expect-fresh 39 "
        f"--out {R.REH}/convert/fresh_check.json") == 1


def test_the_finetuning_step_is_the_budget_builder_s_cell_with_the_self_supervised_lines():
    c = R.ft_cell(B)
    assert c["task"] == "jc2b" and c["n"] == 1_000 and c["lean"] == 1 and c["run_dir"] == R.SHIM
    assert c["lr"] == B.SSL_SEARCH_START[("jc2b", 1_000)][0] and c["out"].startswith(R.REH + "/ft/")
    assert {k: c[k] for k in ("epochs", "spe", "val")} == {k: B.ssl_search_cell("jc2b", 1_000, c["lr"])[k]
                                                           for k in ("epochs", "spe", "val")}
    ft = R.ft_script(B)
    assert ft in SCRIPT
    assert "--rule bestval --n-epochs 2 --link" in ft and "--rule best70" not in ft
    assert "python3 experiments/FT/mpm_init.py --src /workspace/ckpt/${INIT}.pt" in ft
    assert "--expect-fresh 39" in ft and "mod\\.(fc\\.|cls_token|cls_blocks\\.|norm\\.)" in ft
    assert ft.index("smoke_checks.py fresh-check") < ft.index("python3 experiments/FT/ft_weaver.py")
    assert f"touch {R.SHIM}/DONE" in SCRIPT and "export JOB_COMPLETION_INDEX=0" in SCRIPT


def test_spec_is_the_clone_preamble_plus_cell_script():
    cells = B.ssl_search_cells()[:3]
    text = B.spec("x-raunav", cells, "T", 2, "48Gi", 4, 90)
    body = yaml.safe_load(text)["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert body.endswith(B.cell_script(cells, 90).lstrip("\n"))

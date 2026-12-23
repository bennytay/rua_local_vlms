"""The cloud step scripts, run for real in a scratch checkout where every program is a recorder."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the steps run on Linux machines")

# Stands in for every environment's python: records `rua` commands, answers /health as SGLang.
PYTHON = f"""#!{sys.executable}
import os, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["-m", "rua_vlm.cli"]:
    with open("calls.txt", "a") as f:
        print("rua", *args[2:], file=f)
    if "score" in args:
        Path("data/smoke_scored_samples").mkdir(parents=True, exist_ok=True)
        Path("data/smoke_scored_samples/scoring_stats.json").write_text("{{}}")
    if "gate" in args:
        sys.exit(int(os.environ.get("GATE", 0)))
elif args[:2] == ["-m", "sglang.launch_server"]:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    port = int(args[args.index("--port") + 1])
    with open("calls.txt", "a") as f:
        print("serve", args[args.index("--model-path") + 1], port, args[args.index("--mem-fraction-static") + 1], file=f)
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
        def log_message(self, *a): pass
    HTTPServer.allow_reuse_address = True
    HTTPServer(("127.0.0.1", port), Health).serve_forever()
elif args and args[0] == "-c" and "load_config" in args[1]:
    sys.path.insert(0, {str(REPO)!r})
    sys.argv = args[1:]
    sys.argv[0] = "-c"
    exec(args[1])
"""
SAM3 = '#!/bin/bash\necho "sam3 $*" >> "$(dirname "$0")/../../../../calls.txt"\n'


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REPO / "infra", root / "infra")
    shutil.copytree(REPO / "configs", root / "configs")
    harness = root / "third_party/Fast-RUA/harness"
    for env in (root / ".venv", root / ".venv-sglang", root / ".venv-sam3", harness / ".venvs/bench-libero"):
        (env / "bin").mkdir(parents=True)
        (env / "bin/python").write_text(PYTHON)
        (env / "bin/python").chmod(0o755)
    for path, text in ((harness / ".bench-data/libero-pro/env.sh", "export MUJOCO_GL=egl\n"),
                       (harness / "scripts/sam3_service.sh", SAM3), (root / "checkpoints/sam3/sam3.pt", "")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _run(root, step, **env):
    out = subprocess.run(["bash", f"infra/steps/{step}.sh"], cwd=root, env={**os.environ, **env},
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return (root / "calls.txt").read_text().splitlines()


def test_the_run_through_does_every_step_on_one_task(checkout):
    calls = _run(checkout, "run_through")
    did = [c.split()[3] for c in calls if c.startswith("rua")]  # "rua --config FILE <command> ..."
    assert did == ["check", "collect", "eval", "lengths", "samples", "lengths", "train", "eval", "eval", "report",
                   "practice", "score", "train", "cost", "cost"]
    assert all("configs/smoke.yaml" in c for c in calls if c.startswith("rua") and "cost project" not in c)
    assert all(c.endswith("--tasks 0") for c in calls if c.split()[-3:-2] == ["--tasks"] or " collect " in c or " eval " in c)
    served = [c.split()[1] for c in calls if c.startswith("serve")]
    assert served == ["Haodong082399/Fast-RUA-27B-RL", "Qwen/Qwen3.5-2B", "checkpoints/smoke_sft/final",
                      "checkpoints/smoke_sft/final", "Haodong082399/Fast-RUA-27B-RL"]
    # SAM 3 is stopped before the teacher is loaded to score: it needs the memory
    last_teacher = max(i for i, c in enumerate(calls) if c.startswith("serve") and "Fast-RUA" in c)
    assert [c for c in calls[:last_teacher] if c.startswith("sam3")][-1] == "sam3 stop 18300"


def test_a_real_step_uses_the_study_settings(checkout):
    calls = _run(checkout, "eval", EVALS="semi_opd=checkpoints/semi_opd/final")
    assert [c for c in calls if c.startswith("rua")] == [
        "rua --config configs/study.yaml eval --model sglang:http://127.0.0.1:30001 --label semi_opd",
        "rua --config configs/study.yaml report"]


def test_a_crashed_server_fails_the_step_at_once(checkout):
    (checkout / ".venv-sglang/bin/python").write_text("#!/bin/bash\necho out of memory; exit 1\n")
    out = subprocess.run(["bash", "infra/steps/practice.sh"], cwd=checkout, capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "out of memory" in out.stderr
    assert not any(c.startswith("rua") for c in (checkout / "calls.txt").read_text().splitlines())


def test_cpu_rendering_settings_reach_the_simulator(checkout):
    try:
        from rua_vlm.robot import harness  # noqa: F401
    except ImportError as exc:
        pytest.skip(str(exc))
    from rua_harness.benches.session import read_env_file

    (checkout / "third_party/Fast-RUA/harness/.bench-data/libero-pro/env.sh").write_text(
        "export MUJOCO_GL=egl\nexport PYOPENGL_PLATFORM=egl\n")
    _run(checkout, "practice", MUJOCO_GL="osmesa")
    env = read_env_file(checkout / "logs/libero_osmesa.sh")
    assert env["MUJOCO_GL"] == env["PYOPENGL_PLATFORM"] == "osmesa"


def test_the_student_step_trains_then_tests_the_trained_model_first(checkout):
    (checkout / "logs").mkdir()
    (checkout / "logs/installed").touch()
    calls = _run(checkout, "student", GRIPPER_ONLY="1")
    assert _served(calls) == ["checkpoints/sft/final", "checkpoints/sft/final", "Qwen/Qwen3.5-2B"]
    assert [c.split()[3] for c in calls if c.startswith("rua --config")][:4] == ["samples", "lengths", "train", "eval"]


def test_the_student_step_stops_if_an_install_failed(checkout):
    (checkout / "logs").mkdir()
    (checkout / "logs/install_failed").touch()
    out = subprocess.run(["bash", "infra/steps/student.sh"], cwd=checkout, capture_output=True, text=True, timeout=60)
    assert out.returncode == 1 and "an install failed" in out.stderr


def test_the_semi_opd_step_ends_with_the_tests(checkout):
    calls = _run(checkout, "semi_opd")
    assert _served(calls) == ["checkpoints/sft/final", "Haodong082399/Fast-RUA-27B-RL", "checkpoints/semi_opd/final"]
    assert [c.split()[3] for c in calls if c.startswith("rua")] == ["practice", "score", "train", "eval", "report", "report"]


def _served(calls):
    return [c.split()[1] for c in calls if c.startswith("serve")]


def test_the_study_checks_the_student_early_then_does_the_rest(checkout):
    calls = _run(checkout, "study")
    did = [(c.split()[2], c.split()[3]) for c in calls if c.startswith("rua")]
    pilot, study = "configs/pilot.yaml", "configs/study.yaml"
    assert did == [(study, "check"),
                   *((pilot, c) for c in ("collect", "lengths", "samples", "lengths", "train", "eval", "report", "gate")),
                   *((study, c) for c in ("collect", "eval", "lengths", "samples", "lengths", "train", "eval", "eval",
                                          "report"))]
    assert _served(calls) == ["Haodong082399/Fast-RUA-27B-RL", "checkpoints/pilot_sft/final",
                              "Haodong082399/Fast-RUA-27B-RL", "Qwen/Qwen3.5-2B", "checkpoints/sft/final"]
    (checkout / "calls.txt").unlink()  # run again, as after an interruption: the pilot is not repeated
    assert not any("pilot.yaml" in c for c in _run(checkout, "study"))


def test_the_early_check_can_run_alone(checkout, monkeypatch):
    monkeypatch.setenv("PILOT_ONLY", "1")
    calls = _run(checkout, "study")
    assert any("pilot.yaml" in c for c in calls) and not any("study.yaml collect" in c for c in calls)


def test_the_study_stops_if_the_student_learned_nothing(checkout):
    out = subprocess.run(["bash", "infra/steps/study.sh"], cwd=checkout, env={**os.environ, "GATE": "3"},
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 3
    assert _served((checkout / "calls.txt").read_text().splitlines())[-1] == "checkpoints/pilot_sft/final"


UV = """#!/bin/bash
echo "sync ${*: -1}" >> calls.txt
[ "${*: -1}" != "${SYNC_FAILS:-}" ]
"""


def _run_pod(checkout, tmp_path, **env):
    """infra/runpod/run.sh with recorders for uv, the installers and the step."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/uv").write_text(UV)
    (tmp_path / "bin/uv").chmod(0o755)
    for path, text in (("setup_gpu.sh", "echo install$ONLY >> calls.txt"), ("setup_sim.sh", "true"),
                       ("steps/study.sh", "echo step >> calls.txt; sleep ${STEP_SECONDS:-0}; exit ${STEP_CODE:-0}")):
        (checkout / "infra" / path).write_text(text + "\n")
    out = subprocess.run(["bash", "infra/runpod/run.sh"], cwd=checkout, capture_output=True, text=True, timeout=60, env={
        **os.environ, "HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "STEP": "study",
        "MAX_HOURS": "1", "WORKSPACE": str(tmp_path / "ws"), **env})
    return out.returncode, (checkout / "calls.txt").read_text().splitlines()


def test_the_pod_saves_whatever_happens(checkout, tmp_path):
    code, calls = _run_pod(checkout, tmp_path, STEP_CODE="3")
    assert code == 3 and sorted(calls[2:6]) == ["install.venv", "install.venv-sam3", "install.venv-sglang", "sync weights"]
    assert calls[:2] + calls[6:] == ["sync check", "sync down", "step", "sync up"]


def test_the_pod_can_train_while_the_rest_installs(checkout, tmp_path):
    code, calls = _run_pod(checkout, tmp_path, TRAIN_FIRST="1", STEP_SECONDS="3")
    assert code == 0 and calls[2] == "install.venv" and calls[-1] == "sync up" and "step" in calls
    assert {"install.venv-sam3", "install.venv-sglang", "sync weights"} <= set(calls)
    assert (checkout / "logs/installed").exists() and not (checkout / "logs/install_failed").exists()


def test_the_pod_stops_the_step_at_the_cap_and_saves(checkout, tmp_path):
    code, calls = _run_pod(checkout, tmp_path, STEP_SECONDS="50", MAX_HOURS="0.001")  # 3.6 seconds
    assert code == 124 and calls[-1] == "sync up"


def test_a_bad_token_ends_the_pod_before_the_installs(checkout, tmp_path):
    assert _run_pod(checkout, tmp_path, SYNC_FAILS="check") == (1, ["sync check"])


def test_a_failed_download_ends_the_pod(checkout, tmp_path):
    code, calls = _run_pod(checkout, tmp_path, SYNC_FAILS="weights")
    assert code == 1 and "step" not in calls


def test_the_pod_can_never_restart_or_name_a_token():
    pod = json.loads((REPO / "infra/runpod/pod.json").read_text())
    assert pod["restarts"] == {"policy": "NEVER"}
    assert pod["env"]["HF_TOKEN"].startswith("{{ RUNPOD_SECRET_")

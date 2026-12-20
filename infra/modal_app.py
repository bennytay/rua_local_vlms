"""Run the study's cloud steps on Modal (modal.com). Nothing runs without `--confirm`.

Each step is a script in infra/steps/ run inside one image on one of two machines:

    gpu   A100 80GB + 8 cores + 48 GiB   cost test, SFT, teacher scoring + Semi-OPD training
    sim   L4 + 16 cores + 32 GiB         student rollouts and evaluation (LIBERO workers)

Spend guards: every command prints its machine, $/hour and a hard cap in hours and dollars, and
refuses to start without --confirm. The step is killed at the cap (results so far are kept on the
Volume), and Modal's own function timeout is a second backstop. Set a workspace budget in Modal's
settings as a third.

    pip install modal && modal setup                    # once, on your laptop
    modal run infra/modal_app.py::cost_test             # prints the plan and cap, runs nothing
    modal run infra/modal_app.py::cost_test --confirm   # step 0
    modal run infra/modal_app.py::sft --confirm
    modal run infra/modal_app.py::evaluate --ckpt checkpoints/sft/final --label sft --confirm
    modal run infra/modal_app.py::semi_opd --seed 0 --confirm
    modal run infra/modal_app.py::evaluate --ckpt checkpoints/semi_opd/s0/r3/final --label semi_opd_s0 --confirm
    modal volume get rua-runs runs ./runs                # results to the laptop
    modal volume get rua-runs checkpoints/semi_opd/s0/r3/final ./checkpoints/semi_opd_s0

Data, checkpoints and runs live on the Volume `rua-runs`; model weights are cached on `rua-hf`.
Code is added to the image at the end, so editing rua_vlm/ doesn't rebuild the environments.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
ROOT = "/root/rua"
APP = "rua-local-vlms"
HOUR = 3600
MAX_ATTEMPT_HOURS = 23.5  # Modal's function timeout is at most 24 h; longer steps resume in a new attempt

app = modal.App(APP)
runs = modal.Volume.from_name("rua-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("rua-hf", create_if_missing=True)
VOLUMES = {"/vol": runs, "/root/.cache/huggingface": hf_cache}

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "build-essential", "libegl1", "libgl1", "libglvnd0", "libosmesa6",
                 "libglib2.0-0", "ffmpeg", "libmagickwand-dev")
    .pip_install("uv")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
          "HF_HOME": "/root/.cache/huggingface", "UV_LINK_MODE": "copy"})
    # Environments first (slow, rarely change): pyproject + setup scripts only.
    .add_local_file(REPO / "pyproject.toml", f"{ROOT}/pyproject.toml", copy=True)
    .add_local_file(REPO / "README.md", f"{ROOT}/README.md", copy=True)
    .add_local_file(REPO / "infra/setup_gpu.sh", f"{ROOT}/infra/setup_gpu.sh", copy=True)
    .add_local_file(REPO / "infra/setup_sim.sh", f"{ROOT}/infra/setup_sim.sh", copy=True)
    .run_commands(f"cd {ROOT} && RUA_DEPS_ONLY=1 bash infra/setup_gpu.sh && RUA_DEPS_ONLY=1 SGLANG=1 bash infra/setup_gpu.sh",
                  f"cd {ROOT} && RUA_DEPS_ONLY=1 PLUS=1 bash infra/setup_sim.sh")
    # Code last, so a code change only re-adds these files.
    .add_local_dir(REPO / "rua_vlm", f"{ROOT}/rua_vlm", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "configs", f"{ROOT}/configs")
    .add_local_dir(REPO / "infra/steps", f"{ROOT}/infra/steps")
)

# Must match PricesConfig in rua_vlm/config.py (used for the cost projection).
MACHINES = {
    "gpu": dict(gpu="A100-80GB", cpu=8.0, memory=48 * 1024),
    "sim": dict(gpu="L4", cpu=16.0, memory=32 * 1024),
}


def _link_volume() -> None:
    """data/, checkpoints/, runs/ and logs/ in the repo point into the Volume."""
    for name in ("data", "checkpoints", "runs", "logs"):
        target = Path("/vol") / name
        target.mkdir(parents=True, exist_ok=True)
        link = Path(ROOT) / name
        if not link.exists():
            link.symlink_to(target)


def _commit_every(seconds: float, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        try:
            runs.commit()
        except Exception as exc:  # noqa: BLE001 - a failed periodic commit is retried next time
            print(f"volume commit failed: {exc}", flush=True)


def _run_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    """Run infra/steps/<script> with a hard time cap; keep whatever it wrote."""
    _link_volume()
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    start = time.time()
    proc = subprocess.Popen(["bash", f"infra/steps/{script}"], cwd=ROOT, env={**os.environ, **env},
                            start_new_session=True)
    try:
        code = proc.wait(timeout=cap_hours * HOUR)
        status = "ok" if code == 0 else f"failed ({code})"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 15)
        time.sleep(20)
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
        status = "time cap reached"
    stop.set()
    runs.commit()
    return {"script": script, "status": status, "hours": round((time.time() - start) / HOUR, 2)}


@app.function(image=image, volumes=VOLUMES, timeout=int(24 * HOUR), **MACHINES["gpu"])
def gpu_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=int(24 * HOUR), **MACHINES["sim"])
def sim_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=300, cpu=0.25)
def exists(path: str) -> bool:
    runs.reload()
    return (Path("/vol") / path).exists()


# --- local side: plans, caps and confirmation ----------------------------------------------------

def _rates() -> dict[str, float]:
    sys.path.insert(0, str(REPO))
    from rua_vlm.config import load_config

    p = load_config(REPO / "configs/study.yaml").prices
    return {"gpu": p.gpu_machine, "sim": p.sim_machine}


def _plan(steps: list[tuple[str, str, float]], confirm: bool) -> bool:
    """steps: (description, machine, cap hours). Prints the plan; True if it may run."""
    rates = _rates()
    total = 0.0
    print("\nPlan (Modal list prices from configs/study.yaml; refresh them before running):")
    for desc, machine, hours in steps:
        cap = hours * rates[machine]
        total += cap
        spec = MACHINES[machine]
        print(f"  {desc:<44} {spec['gpu']:>9} + {spec['cpu']:g} cores  ${rates[machine]:.2f}/h"
              f"  cap {hours:g} h = ${cap:.0f}")
    print(f"  {'maximum spend':<44} ${total:.0f} (most steps stop well before their cap)\n")
    if not confirm:
        print("Nothing was started. Add --confirm to run this plan.")
    return confirm


def _call(machine: str, script: str, env: dict[str, str], cap_hours: float) -> dict:
    fn = gpu_step if machine == "gpu" else sim_step
    left, result = cap_hours, {}
    while left > 0.05:  # a step longer than one Modal attempt continues (resuming) in the next
        attempt = min(left, MAX_ATTEMPT_HOURS)
        result = fn.remote(script, env, attempt)
        print(result)
        left -= result["hours"]
        if result["status"] != "time cap reached" or attempt < MAX_ATTEMPT_HOURS:
            break
    return result


@app.local_entrypoint()
def cost_test(confirm: bool = False, cap_hours: float = 5.0):
    if _plan([("0 cost test (measures throughput)", "gpu", cap_hours)], confirm):
        _call("gpu", "cost_test.sh", {}, cap_hours)
        print("Next: modal volume get rua-runs runs/cost_test ./runs/cost_test")


@app.local_entrypoint()
def sft(confirm: bool = False, cap_hours: float = 30.0):
    if _plan([("1 SFT on Neso-18K (resumes if interrupted)", "gpu", cap_hours)], confirm):
        _call("gpu", "sft.sh", {}, cap_hours)


@app.local_entrypoint()
def evaluate(ckpt: str, label: str, confirm: bool = False, cap_hours: float = 20.0):
    if _plan([(f"eval {label} on Spatial / PRO / Plus", "sim", cap_hours)], confirm):
        _call("sim", "eval.sh", {"CKPT": ckpt, "LABEL": label}, cap_hours)


@app.local_entrypoint()
def semi_opd(seed: int = 0, rounds: int = 3, episodes: int = 1000, init: str = "checkpoints/sft/final",
             confirm: bool = False, rollout_cap_hours: float = 5.0, distill_cap_hours: float = 6.0):
    """One seed: `rounds` x (student rollouts on fresh layouts -> teacher scoring + distillation)."""
    plan = []
    for r in range(1, rounds + 1):
        plan += [(f"seed {seed} round {r}: rollouts ({episodes} episodes)", "sim", rollout_cap_hours),
                 (f"seed {seed} round {r}: teacher scoring + training", "gpu", distill_cap_hours)]
    if not _plan(plan, confirm):
        return
    ckpt = init
    for r in range(1, rounds + 1):
        base = f"runs/semi_opd/s{seed}/r{r}"
        out = f"checkpoints/semi_opd/s{seed}/r{r}"
        if exists.remote(f"{out}/final/trainer_state.json"):
            print(f"round {r} already done")
        else:
            res = _call("sim", "rollout.sh", {"CKPT": ckpt, "OUT": f"{base}/rollouts", "SEED": str(seed),
                                              "ROUND": str(r), "EPISODES": str(episodes)}, rollout_cap_hours)
            if res["status"] != "ok":
                raise SystemExit(f"rollouts stopped: {res['status']}")
            res = _call("gpu", "score_and_distill.sh", {"INIT": ckpt, "ROLLOUTS": f"{base}/rollouts", "OUT": out,
                                                        "SEED": str(seed)}, distill_cap_hours)
            if res["status"] != "ok":
                raise SystemExit(f"scoring/training stopped: {res['status']}")
        ckpt = f"{out}/final"
    print(f"done: {ckpt}")

"""Run the study's cloud steps on Modal (modal.com). Nothing runs without `--confirm`.

Each step is a script in infra/steps/ run inside one image on one of two machines:

    gpu   A100 80GB + 8 cores + 48 GiB   cost test, SFT, teacher scoring + Semi-OPD training
    sim   L4 + 16 cores + 32 GiB         student rollouts and evaluation (LIBERO workers)
    cpu   4 cores + 16 GiB               Neso-18K download and conversion

The plan is to run only step 0 here, on Modal's free monthly credit, and the study on RunPod
(cheaper; infra/runpod/). Every step works on both.

Spend guards: every command prints its machine, $/hour and a hard cap in hours and dollars, and
refuses to start without --confirm. The step is killed at the cap (results so far are kept on the
Volume), and Modal's own function timeout is a second backstop. Set a workspace budget in Modal's
settings as a third.

    pip install modal && modal setup                    # once, on your laptop
    modal run infra/modal_app.py::preflight --confirm   # CPU only (~$0.30 cap): catches install/data bugs
    modal run infra/modal_app.py::cost_test             # prints the plan and cap, runs nothing
    modal run infra/modal_app.py::cost_test --confirm   # step 0
    modal run infra/modal_app.py::probe_h100 --confirm  # optional: is an H100 cheaper per unit of work?
    # The rest of the study, if it ever runs here:
    modal run infra/modal_app.py::prepare_data --confirm
    modal run infra/modal_app.py::sft --confirm
    modal run infra/modal_app.py::evaluate --evals sft=checkpoints/sft/final --confirm
    modal run infra/modal_app.py::semi_opd --seeds 0,1,2 --confirm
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
    # The setup scripts download LIBERO files through the HF cache; the rua-hf Volume mounts there
    # at run time, and Modal refuses to mount a Volume on a non-empty path.
    .run_commands("rm -rf /root/.cache/huggingface")
    # Code last, so a code change only re-adds these files.
    .add_local_dir(REPO / "rua_vlm", f"{ROOT}/rua_vlm", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "configs", f"{ROOT}/configs")
    .add_local_dir(REPO / "infra/steps", f"{ROOT}/infra/steps")
)

# Must match the prices in configs/modal.yaml (used for caps and the cost projection).
MODAL_CONFIG = "configs/modal.yaml"
MACHINES = {
    "gpu": dict(gpu="A100-80GB", cpu=8.0, memory=48 * 1024),
    "sim": dict(gpu="L4", cpu=16.0, memory=32 * 1024),
    "cpu": dict(cpu=4.0, memory=16 * 1024),
    "h100": dict(gpu="H100", cpu=8.0, memory=48 * 1024),
}
H100_PER_HOUR = 4.291 + 8 * 0.0472 + 48 * 0.0080  # only for the optional throughput probe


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
    hf_cache.commit()  # weights downloaded by this step are reused by later steps
    return {"script": script, "status": status, "hours": round((time.time() - start) / HOUR, 2)}


@app.function(image=image, volumes=VOLUMES, timeout=int(24 * HOUR), **MACHINES["gpu"])
def gpu_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=int(24 * HOUR), **MACHINES["sim"])
def sim_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=int(24 * HOUR), **MACHINES["cpu"])
def cpu_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=int(4 * HOUR), **MACHINES["h100"])
def h100_step(script: str, env: dict[str, str], cap_hours: float) -> dict:
    return _run_step(script, env, cap_hours)


@app.function(image=image, volumes=VOLUMES, timeout=300, cpu=0.25)
def exists(path: str) -> bool:
    runs.reload()
    return (Path("/vol") / path).exists()


# --- local side: plans, caps and confirmation ----------------------------------------------------

def _rates(config: str) -> dict[str, float]:
    sys.path.insert(0, str(REPO))
    from rua_vlm.config import load_config

    p = load_config(REPO / config).prices
    if p.provider != "modal":
        raise SystemExit(f"{config} has {p.provider} prices; use configs/modal.yaml (or one inheriting it) here")
    return {"gpu": p.gpu_per_hour, "sim": p.sim_per_hour, "cpu": p.cpu_per_hour, "h100": H100_PER_HOUR}


def _plan(steps: list[tuple[str, str, float]], confirm: bool, config: str = MODAL_CONFIG) -> bool:
    """steps: (description, machine, cap hours). Prints the plan; True if it may run."""
    rates = _rates(config)
    total = 0.0
    print(f"\nPlan (Modal list prices from {config}; refresh them before running):")
    for desc, machine, hours in steps:
        cap = hours * rates[machine]
        total += cap
        spec = MACHINES[machine]
        print(f"  {desc:<52} {spec.get('gpu') or 'CPU':>9} + {spec['cpu']:g} cores  ${rates[machine]:.2f}/h"
              f"  cap {hours:g} h = ${cap:.0f}")
    print(f"  {'maximum spend':<52} ${total:.0f} (most steps stop well before their cap)\n")
    if not confirm:
        print("Nothing was started. Add --confirm to run this plan.")
    return confirm


def _call(machine: str, script: str, env: dict[str, str], cap_hours: float) -> dict:
    fn = {"gpu": gpu_step, "sim": sim_step, "cpu": cpu_step, "h100": h100_step}[machine]
    left, result = cap_hours, {}
    while left > 0.05:  # a step longer than one Modal attempt continues (resuming) in the next
        attempt = min(left, MAX_ATTEMPT_HOURS)
        result = fn.remote(script, env, attempt)
        print(result)
        left -= result["hours"]
        if result["status"] != "time cap reached" or attempt < MAX_ATTEMPT_HOURS:
            break
    return result


def _check(result: dict, what: str) -> None:
    if result.get("status") != "ok":
        raise SystemExit(f"{what} stopped: {result.get('status')}")


@app.local_entrypoint()
def preflight(confirm: bool = False, cap_hours: float = 1.0):
    """CPU only, before cost_test: installs, one real Neso-18K shard, step 0 checks, LIBERO sessions."""
    if _plan([("preflight (no GPU)", "cpu", cap_hours)], confirm):
        _check(_call("cpu", "preflight.sh", {"CONFIG": MODAL_CONFIG}, cap_hours), "preflight")


@app.local_entrypoint()
def cost_test(confirm: bool = False, cap_hours: float = 5.0, smoke: bool = False):
    """Step 0. Fits in Modal's $30 monthly credit (estimate ~$14, cap ~$17).
    --smoke: same steps with tiny counts (cap 0.75 h, ~$2.60) to prove the GPU pipeline end to end first."""
    if smoke:
        cap_hours = min(cap_hours, 0.75)
    what = "0 cost test SMOKE (tiny counts, proves the pipeline)" if smoke else "0 cost test (measures throughput)"
    if _plan([(what, "gpu", cap_hours)], confirm):
        _check(_call("gpu", "cost_test.sh", {"CONFIG": MODAL_CONFIG, "SMOKE": "1" if smoke else "0"}, cap_hours),
               "cost test")
        print("Next: modal volume get rua-runs runs/cost_test ./runs/cost_test")


@app.local_entrypoint()
def probe_h100(confirm: bool = False, cap_hours: float = 1.0):
    """Optional, after cost_test: is an H100 cheaper per unit of work than an A100?"""
    if _plan([("H100 throughput probe (scoring + SFT)", "h100", cap_hours)], confirm):
        _call("h100", "throughput_probe.sh", {"GPU_NAME": "h100", "CONFIG": MODAL_CONFIG}, cap_hours)


@app.local_entrypoint()
def prepare_data(confirm: bool = False, cap_hours: float = 4.0, config: str = MODAL_CONFIG):
    if _plan([("1a download + convert Neso-18K (CPU only)", "cpu", cap_hours)], confirm, config):
        _check(_call("cpu", "prepare_data.sh", {"CONFIG": config}, cap_hours), "data preparation")


@app.local_entrypoint()
def sft(confirm: bool = False, cap_hours: float = 30.0, config: str = MODAL_CONFIG):
    if _plan([("1b SFT on Neso-18K (resumes if interrupted)", "gpu", cap_hours)], confirm, config):
        _call("gpu", "sft.sh", {"CONFIG": config}, cap_hours)


@app.local_entrypoint()
def evaluate(evals: str, confirm: bool = False, cap_hours: float = 20.0, config: str = MODAL_CONFIG):
    """evals: space-separated label=checkpoint pairs, run one after another on one machine."""
    n = len(evals.split())
    if _plan([(f"eval {n} model(s) on Spatial / PRO / Plus", "sim", cap_hours * n)], confirm, config):
        _call("sim", "eval.sh", {"EVALS": evals, "CONFIG": config}, cap_hours * n)


@app.local_entrypoint()
def semi_opd(seeds: str = "0,1,2", rounds: int = 3, episodes: int = 1000, init: str = "checkpoints/sft/final",
             confirm: bool = False, rollout_cap_hours: float = 5.0, distill_cap_hours: float = 6.0,
             config: str = MODAL_CONFIG):
    """All seeds in lockstep: per round, one sim machine runs every seed's rollouts, then one A100
    loads the teacher once, scores every seed and trains every seed. Caps are per seed."""
    seed_list = [s for s in seeds.replace(",", " ").split() if s]
    k = len(seed_list)
    plan = []
    for r in range(1, rounds + 1):
        plan += [(f"round {r}: rollouts, seeds {seeds} ({episodes} episodes each)", "sim", rollout_cap_hours * k),
                 (f"round {r}: teacher scoring + training, seeds {seeds}", "gpu", distill_cap_hours * k)]
    if not _plan(plan, confirm, config):
        return
    env = {"SEEDS": " ".join(seed_list), "INIT": init, "EPISODES": str(episodes), "CONFIG": config}
    for r in range(1, rounds + 1):
        if all(exists.remote(f"checkpoints/semi_opd/s{s}/r{r}/final/trainer_state.json") for s in seed_list):
            print(f"round {r} already done")
            continue
        _check(_call("sim", "rollout.sh", {**env, "ROUND": str(r)}, rollout_cap_hours * k), f"round {r} rollouts")
        _check(_call("gpu", "score_and_distill.sh", {**env, "ROUND": str(r)}, distill_cap_hours * k),
               f"round {r} scoring/training")
    print("done: " + ", ".join(f"checkpoints/semi_opd/s{s}/r{rounds}/final" for s in seed_list))

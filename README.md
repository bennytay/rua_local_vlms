# rua_local_vlms

Can a small vision-language model learn one robot job from a much larger robot-use agent, and run on a
laptop?

We fine-tune Qwen3.5-2B on successful runs of [Fast-RUA-27B](https://github.com/roboterax/Fast-RUA), then
test both in simulation on LIBERO-Spatial: pick the right one of two bowls and put it on the plate. The
2B also runs on an M2 MacBook Air and controls a real SO-101 arm.

## How it works

The model gets the task and camera pictures, and replies with a short Python script that calls robot
tools: find an object with SAM 3, move the arm, open or close the gripper. After each turn it gets the
script's output back and continues until it says the task is done or runs out of turns. Teacher and
student get the same prompts and tools, from Fast-RUA's own harness.

## Results

Success on LIBERO-Spatial, in simulation:

| Model | Black bowl | Green bowl (not in training) |
|---|---|---|
| Fast-RUA-27B (teacher) | 90/100 | 18/20 |
| **[Qwen3.5-2B, SFT](https://huggingface.co/bennytay07/rua-qwen3.5-2b-sft)** | **85/100** | **17/20** |
| [Qwen3.5-2B, SFT + Semi-OPD](https://huggingface.co/bennytay07/rua-qwen3.5-2b-semi-opd) | 83/100 | 12/20 |
| Qwen3.5-2B, untrained | 0/30 | |

- **SFT:** supervised fine-tuning on 492 successful teacher runs.
- **Semi-OPD:** one extra round in which the teacher scores the 2B's own attempts. It did not help.
- **Drawer task:** neither the teacher nor the 2B solves the one task of ten with the bowl in a drawer
  (0 of 10 each). It was left out of training.
- **Real SO-101:** the SFT 2B put the bowl on the plate in 2 of 3 attempts, using only the gripper camera and
  extra code that corrects its aim (`aim_help`). The simulation scores above don't use that code.
- One training seed. All models play the same starting layouts, none of them used in training.

## Layout

| Path | What |
|---|---|
| `rua_vlm/` | the package and its `rua` command |
| `rua_vlm/robot/` | runs any model in Fast-RUA's harness and LIBERO, and records every reply |
| `rua_vlm/robot/so101/` | the real SO-101: motion, camera calibration, and a simulated arm |
| `rua_vlm/data/` | turns recorded runs into training samples |
| `rua_vlm/train/` | SFT, teacher scoring and Semi-OPD |
| `rua_vlm/eval/` | statistics and results tables |
| `rua_vlm/deploy/` | MLX export and timing on a Mac |
| `configs/` | settings for the study, smaller trial runs and the real arm |
| `infra/` | setup scripts, one script per step, RunPod and Modal launchers |
| `docs/` | [training guide](docs/training.md) and [real-arm guide](docs/so101.md) |
| `tests/` | CPU tests |

## Reproduce

Needs Linux, an 80 GB NVIDIA GPU, and a Hugging Face token with access to
[SAM 3](https://huggingface.co/facebook/sam3):

```bash
export HF_TOKEN=...
bash infra/setup_gpu.sh          # Python environments
bash infra/setup_sim.sh          # Fast-RUA's harness and LIBERO
bash infra/steps/preflight.sh    # checks the installs and downloads the models
bash infra/steps/study.sh        # teacher runs, SFT, tests and the results table
```

- **Rented GPUs, single steps and costs:** see [docs/training.md](docs/training.md).
- **Mac:** `bash infra/setup_mac.sh && source .venv-mac/bin/activate`, then `rua mac export --model <checkpoint folder>`.
- **Real arm:** see [docs/so101.md](docs/so101.md).
- **Tests:** `pip install -e ".[dev,train,cloud]"`, then `pytest -q`.

---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
base_model_relation: finetune
pipeline_tag: image-text-to-text
library_name: transformers
language:
- en
tags:
- robotics
- robot-use-agent
- libero
- distillation
- sft
---

# rua-qwen3.5-2b-sft

A 2B vision-language model that controls a robot arm by writing short Python scripts. It is [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) fine-tuned on successful runs of a 27B robot agent, [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL), at one job: picking up the right one of two bowls and putting it on a plate.

The model gets a task and camera pictures and replies with a short Python script that calls robot tools. It gets the script's output back and carries on until the task is done or it runs out of turns.

**It is not useful on its own.** It needs [Fast-RUA's harness](https://github.com/roboterax/Fast-RUA), which supplies the prompt and runs the scripts, and [SAM 3](https://huggingface.co/facebook/sam3), which finds the objects. In simulation, depth cameras turn what SAM 3 finds into 3D positions. The setup is in [bennytay/rua_local_vlms](https://github.com/bennytay/rua_local_vlms).

To run it on a Mac, convert it to MLX with `rua mac export`, as in the [real-arm guide](https://github.com/bennytay/rua_local_vlms/blob/main/docs/so101.md).

## Results

Success on LIBERO-Spatial in simulation, on the same starting layouts for every model. None of the layouts were used in training. Sampling: temperature 1.0, top-p 0.95.

| Model | Black bowl | Green bowl (not in training) |
|---|---|---|
| [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) (teacher) | 90/100 | 18/20 |
| **SFT (this model)** | **85/100** | **17/20** |
| [SFT + Semi-OPD](https://huggingface.co/bennytay07/rua-qwen3.5-2b-semi-opd) | 83/100 | 12/20 |
| Qwen3.5-2B, untrained | 0/30 | not tested |

- **One camera, no depth:** with only the gripper camera, it solved 41 of 50 attempts on five of the ten tasks, after a fix to how SAM 3's outlines are filtered (34 of 50 before it).
- **Scripts:** 25% of its scripts in the black-bowl test ended in an error, against 2% for the teacher. Most of these were in runs that failed.

## Use

To rerun the tests, on Linux with an NVIDIA GPU (24 GB is enough for a 2B) and a Hugging Face token with access to SAM 3:

```bash
git clone https://github.com/bennytay/rua_local_vlms && cd rua_local_vlms
export HF_TOKEN=...
bash infra/setup_gpu.sh && bash infra/setup_sim.sh
EVALS="sft=bennytay07/rua-qwen3.5-2b-sft" bash infra/steps/eval.sh
```

To load only the weights:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained("bennytay07/rua-qwen3.5-2b-sft", dtype="bfloat16")
processor = AutoProcessor.from_pretrained("bennytay07/rua-qwen3.5-2b-sft")
```

Use the harness's prompts with thinking turned off (`enable_thinking=False`), as in training.

The weights are the ones that were tested. The one file changed for release is `generation_config.json`, which now also stops at `<|im_end|>`, the token the model ends its replies with. The base model's multi-token prediction (MTP) weights are not included.

## Training

Supervised fine-tuning on 492 successful teacher runs (of 495 attempts) on nine of the ten LIBERO-Spatial tasks. About 40% used a red, blue or yellow bowl. Turns where the teacher's own script failed were left out.

| Setting | Value |
|---|---|
| Epochs | 4 (492 steps) |
| Learning rate | 1e-5, 3% warmup, cosine decay |
| Batch | 4 whole runs |
| Longest sequence | 32,768 tokens |
| Trained weights | all but the vision encoder (no LoRA) |
| Hardware | one A100 80GB |

The log is in [`train_log.jsonl`](train_log.jsonl), the full config in [`configs/study.yaml`](https://github.com/bennytay/rua_local_vlms/blob/main/configs/study.yaml) and the steps in the [training guide](https://github.com/bennytay/rua_local_vlms/blob/main/docs/training.md).

## Limits

- **One job.** It was trained and tested only on picking up a bowl and putting it on a plate.
- **The drawer task.** It solves 0 of 10 attempts at the one task where the bowl is in a drawer. The teacher also solves 0 of 10, so that task was left out of training.
- **One training seed.** With 100 attempts per model, small differences could be noise.
- **Real arm.** An 8-bit MLX copy put the bowl on the plate in 2 of 3 attempts on a real SO-101, using only the gripper camera. Extra code (`aim_help`) corrected its aim there. The simulation scores above do not use that code.
- **No safety layer.** On a real arm, use speed and workspace limits and keep a person ready to stop it.

## Licence and credits

Apache 2.0, the same as the base model, [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), and the teacher, [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) ([paper](https://arxiv.org/abs/2612.06021)). See [LICENSE](LICENSE). SAM 3 is not included and has its own licence.

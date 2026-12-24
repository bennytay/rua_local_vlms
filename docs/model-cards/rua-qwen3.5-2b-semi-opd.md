---
license: apache-2.0
base_model: bennytay07/rua-qwen3.5-2b-sft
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
- on-policy-distillation
---

# rua-qwen3.5-2b-semi-opd

**This is the ablation. Use [rua-qwen3.5-2b-sft](https://huggingface.co/bennytay07/rua-qwen3.5-2b-sft) instead, which scored higher.** This model is published so that the comparison can be checked.

It is that SFT model after one small extra round of Semi-OPD, in which the 27B teacher scores the 2B's own attempts and the 2B is trained towards the teacher's probabilities.

The model gets a task and camera pictures and replies with a short Python script that calls robot tools. It gets the script's output back and carries on until the task is done or it runs out of turns.

**It is not useful on its own.** It needs [Fast-RUA's harness](https://github.com/roboterax/Fast-RUA), which supplies the prompt and runs the scripts, and [SAM 3](https://huggingface.co/facebook/sam3), which finds the objects. In simulation, depth cameras turn what SAM 3 finds into 3D positions. The setup is in [bennytay/rua_local_vlms](https://github.com/bennytay/rua_local_vlms).

## Results

Success on LIBERO-Spatial in simulation, on the same starting layouts for every model. None of the layouts were used in training. Sampling: temperature 1.0, top-p 0.95.

| Model | Black bowl | Green bowl (not in training) |
|---|---|---|
| [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) (teacher) | 90/100 | 18/20 |
| [SFT](https://huggingface.co/bennytay07/rua-qwen3.5-2b-sft) | 85/100 | 17/20 |
| **SFT + Semi-OPD (this model)** | **83/100** | **12/20** |
| Qwen3.5-2B, untrained | 0/30 | not tested |

- **Black bowl:** no measurable difference from the SFT model. It solved 4 starts the SFT model failed and failed 6 that it solved.
- **Green bowl:** in 6 of the 20 runs it asked SAM 3 for "akita green bowl", copied from the instruction. SAM 3 found nothing, and 5 of those 6 runs failed. The SFT model always asked for "green bowl".

## Use

To rerun the tests, on Linux with an NVIDIA GPU (24 GB is enough for a 2B) and a Hugging Face token with access to SAM 3:

```bash
git clone https://github.com/bennytay/rua_local_vlms && cd rua_local_vlms
export HF_TOKEN=...
bash infra/setup_gpu.sh && bash infra/setup_sim.sh
EVALS="semi_opd=bennytay07/rua-qwen3.5-2b-semi-opd" bash infra/steps/eval.sh
```

To load only the weights:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained("bennytay07/rua-qwen3.5-2b-semi-opd", dtype="bfloat16")
processor = AutoProcessor.from_pretrained("bennytay07/rua-qwen3.5-2b-semi-opd")
```

Use the harness's prompts with thinking turned off (`enable_thinking=False`), as in training.

The weights are the ones that were tested. The one file changed for release is `generation_config.json`, which now also stops at `<|im_end|>`, the token the model ends its replies with. The base model's multi-token prediction (MTP) weights are not included.

## Training

The SFT model played 99 new layouts, 11 for each of nine tasks. [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) scored all 661 usable turns, giving its 32 most likely tokens at each position. The loss is a forward KL over those tokens, clipped at 10. The method follows [Semi-OPD](https://arxiv.org/abs/2610.11291), with a different loss.

| Setting | Value |
|---|---|
| Epochs | 3 (153 steps) |
| Learning rate | 5e-6, 5% warmup, cosine decay |
| Batch | 2 whole runs |
| Longest sequence | 32,768 tokens |
| Hardware | one A100 80GB |

The log is in [`train_log.jsonl`](train_log.jsonl) and the full config in [`configs/study.yaml`](https://github.com/bennytay/rua_local_vlms/blob/main/configs/study.yaml).

## Limits

- **One job.** It was trained and tested only on picking up a bowl and putting it on a plate.
- **The drawer task.** It solves 0 of 10 attempts at the one task where the bowl is in a drawer. The teacher also solves 0 of 10, so that task was left out of training.
- **One training seed.** With 100 attempts per model, small differences could be noise.
- **One small round.** This does not show that Semi-OPD fails in general.
- **No safety layer.** On a real arm, use speed and workspace limits and keep a person ready to stop it.

## Licence and credits

Apache 2.0, the same as the base model, [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), and the teacher, [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) ([paper](https://arxiv.org/abs/2612.06021)). See [LICENSE](LICENSE). SAM 3 is not included and has its own licence.

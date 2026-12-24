---
license: apache-2.0
base_model: bennytay07/rua-qwen3.5-2b-sft
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: mlx
language:
- en
tags:
- robotics
- robot-use-agent
- libero
- distillation
- mlx
---

# rua-qwen3.5-2b-sft-mlx-8bit

An 8-bit [MLX](https://github.com/ml-explore/mlx) version of [rua-qwen3.5-2b-sft](https://huggingface.co/bennytay07/rua-qwen3.5-2b-sft), for Macs with Apple silicon. It is a 2B vision-language model that controls a robot arm by writing short Python scripts, trained at one job: putting a bowl on a plate.

The model gets a task and camera pictures and replies with a short Python script that calls robot tools. It gets the script's output back and carries on until the task is done or it runs out of turns.

**It is not useful on its own.** It needs [Fast-RUA's harness](https://github.com/roboterax/Fast-RUA), which supplies the prompt and runs the scripts, and [SAM 3](https://huggingface.co/facebook/sam3), which finds the objects. In simulation, depth cameras turn what SAM 3 finds into 3D positions. The setup is in [bennytay/rua_local_vlms](https://github.com/bennytay/rua_local_vlms).

## Results

- **Real arm:** the 8-bit model put the bowl on the plate in 2 of 3 attempts on a real SO-101, using only the gripper camera. Extra code (`aim_help`) corrected its aim.
- **Speed:** on a 16 GB M2 MacBook Air it takes 4.9 s a step beside SAM 3, with a peak of 6.9 GB of memory. SAM 3 adds about 3.2 s per new picture and 1 to 1.5 s per object.
- **Simulation:** the full-precision model solves 85 of 100 LIBERO-Spatial attempts. **The 8-bit version has not been put through that test**, so its score there is unknown.

## Use

```bash
git clone https://github.com/bennytay/rua_local_vlms && cd rua_local_vlms
bash infra/setup_mac.sh && source .venv-mac/bin/activate
hf download bennytay07/rua-qwen3.5-2b-sft-mlx-8bit --local-dir models/8bit
```

Then follow the [real-arm guide](https://github.com/bennytay/rua_local_vlms/blob/main/docs/so101.md), giving `mlx:models/8bit` as the model. Without an arm, the guide's simulated one works too.

Converted from the SFT model with `mlx-vlm` 0.8.6 (`rua mac export`), the same way as the copy used on the real arm.

## Limits

- **One job.** It was trained and tested only on picking up a bowl and putting it on a plate.
- **The drawer task.** It solves 0 of 10 attempts at the one task where the bowl is in a drawer. The teacher also solves 0 of 10, so that task was left out of training.
- **One training seed.** With 100 attempts per model, small differences could be noise.
- **No safety layer.** On a real arm, use speed and workspace limits and keep a person ready to stop it.

## Licence and credits

Apache 2.0, the same as the base model, [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), and the teacher, [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) ([paper](https://arxiv.org/abs/2612.06021)). See [LICENSE](LICENSE). SAM 3 is not included and has its own licence.

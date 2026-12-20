# We must go smaller, part 2: distilling a 27B robot agent into a 2B VLM that runs on a laptop

Part 1 ([rua_local_llms](https://github.com/bennytay/rua_local_llms)) trained a text-only
Qwen3.5-0.8B from a scripted expert. Part 2 improves each piece of that recipe:

| | Part 1 | Part 2 |
|---|---|---|
| Inputs | text with ground-truth object positions | camera images (main + wrist) and tool results |
| Teacher | scripted expert | Neso-27B (RL-trained on LIBERO, open weights) |
| Training | SFT | SFT, then SFT + Semi-OPD (offline on-policy distillation) |

Student: **Qwen3.5-2B**, a VLM planner that calls robot tools (`move_to`, `move_by`, `set_gripper`,
`get_observation`). Domain: LIBERO only. Headline result: the drop from LIBERO-Spatial to
LIBERO-PRO Spatial (swapped positions), next to timing on an M2 MacBook Air.

## Study design

* **Data**: Neso-18K (18,249 successful Neso-27B runs, MIT) converted to our chat format.
* **Arms**: (A) SFT on Neso-18K. (B) A + Semi-OPD, 3 seeds from the same SFT checkpoint.
  Semi-OPD = student rollouts on fresh layouts, then offline teacher top-32 scores
  (SGLang prefill), then clipped forward-KL over the teacher's top-k.
* **Eval**: LIBERO-Spatial, LIBERO-PRO Spatial (headline), LIBERO-Plus Spatial (500-variant stratified
  sample). Bootstrap CIs clustered by task. Training rollouts never use the 50 eval init states.
* **Laptop**: MLX export; 16-bit is the main row, 8/4-bit are extra rows.

## Layout

```
rua_vlm/
  config.py        dataclass config, YAML with inherit: and key.sub=value overrides
  chat.py          normalized messages (image parts point into an image list)
  context.py       student context window (system, task, init, last N exchanges, latest images)
  render.py        chat template rendering; prompt/target split
  parsing.py       model output -> reasoning + tool call (Qwen XML, JSON fallback)
  tools.py         tool schemas and validation
  episodes.py      Episode type + resumable Parquet shards
  rollout.py       run_episode / run_many (process pool, resumable, DAgger mixing)
  sim/             RobotSession protocol; Neso LIBERO session, mock world, suites, privileged state
  policies/        model policy (SGLang / MLX / HF backends), scripted expert
  data/            Neso-18K converter, sample builder (SFT, DAgger labels, rollouts)
  train/           model loading/LoRA, collate, losses, trainer, SFT, distill, teacher scoring
  eval/            stats (bootstrap CI) and report tables
  deploy/mlx.py    MLX export and laptop benchmark (TTFT, decode tok/s, peak memory)
  costs.py         cost projection; cost_measure.py turns measured runs into a projection
  checks.py        step 0 consistency checks (vocab, template stability, tool format)
  cli.py           `rua` command
configs/           study.yaml (full), smoke.yaml (tiny), pilot.yaml (optional local pilot)
infra/             setup scripts, optional local pilot, RunPod step scripts with a spend guard
tests/             unit + integration tests on a tiny tokenizer and a mock sim (no GPU needed)
```

The Neso harness (github.com/molinx-ai/neso) is used as a pinned dependency on `PYTHONPATH`
(`infra/setup_sim.sh` clones it into `third_party/`). None of its code is copied here, because its
license is not stated.

## Steps

Every GPU step needs an explicit go-ahead on price first. Prices are estimates until step 0 measures them.

| Step | Command | Est. cost |
|---|---|---|
| 0. Cost test (1x A100, ~4 h, auto-stops) | `bash infra/runpod/cost_test.sh` | ~$5-7 |
| 1. Convert Neso-18K | `rua neso18k convert <shards> data/neso18k` | free (CPU) |
| 2. SFT | `bash infra/runpod/sft.sh` | ~$21 |
| 3. Eval SFT | `bash infra/runpod/eval.sh <ckpt>` | ~$10 |
| 4. Top-k overlap check | `rua overlap ...` | ~$0-2 |
| 5. Semi-OPD rollouts x3 seeds | `SEED=<s> ROUND=<r> bash infra/runpod/rollout.sh` | ~$20 |
| 6. Score + distill x3 | `bash infra/runpod/score_and_distill.sh` | ~$39 |
| 7. Eval x3 + report | `bash infra/runpod/eval.sh ...; rua report` | ~$31 |
| 8. Mac export + timing | `bash infra/setup_mac.sh; rua mac export ...; rua mac bench ...` | free |

Total ≈ **$125** (`rua cost project --config configs/study.yaml`). After step 0,
`rua cost measure runs/cost_test` replaces the estimates with measured throughput.

### Optional local pilot (free, RTX 5070 laptop)

`bash infra/pilot.sh`: scripted expert demos with camera frames → VLM SFT on Qwen3.5-0.8B (LoRA) →
3 DAgger rounds with privileged script labels → eval on Spatial and PRO. It checks the pipeline end to
end before renting anything. Skip it if you go straight to step 0.

## Development

```
pip install -e ".[dev,train]"
pytest -q          # runs on CPU, no simulator or HF access needed
ruff check rua_vlm
```

## Not yet verified (checked by `rua check` in step 0)

* Neso-18K's exact message schema (inferred from the dataset card).
* SGLang logprob response details; alignment uses token ids with a safety margin.
* Qwen3.5 chat template prefix stability and teacher/student vocab equality.
* mlx-vlm API names; LIBERO closed-loop on macOS.
* The teacher's tool list is approximated with Neso's MCP tool schemas (Codex adds its own wrapper).
* Neso-27B writes ~1K tokens per turn over ~40 turns, so only 8 turns per episode are scored.

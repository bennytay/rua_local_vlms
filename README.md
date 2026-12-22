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
  rollout.py       run_episode / run_many (process pool, resumable)
  sim/             RobotSession protocol; Neso LIBERO session, mock world for tests, suites
  policies/        model policy (SGLang / MLX / HF backends), mock-world oracle for tests
  data/            Neso-18K converter, sample builder (SFT, rollouts)
  train/           model loading/LoRA, collate, losses, trainer, SFT, distill, teacher scoring
  eval/            stats (bootstrap CI) and report tables
  deploy/mlx.py    MLX export and laptop benchmark (TTFT, decode tok/s, peak memory)
  costs.py         cost projection; cost_measure.py turns measured runs into a projection
  checks.py        step 0 consistency checks (vocab, template stability, tool format)
  cli.py           `rua` command
configs/           study.yaml (full, RunPod prices), lean.yaml, modal.yaml (Modal prices), smoke.yaml
infra/             setup scripts; steps/ (one script per cloud step); modal_app.py and runpod/ (runners)
tests/             unit + integration tests on a tiny tokenizer and a mock sim (no GPU needed)
```

The Neso harness (github.com/molinx-ai/neso) is used as a pinned dependency on `PYTHONPATH`
(`infra/setup_sim.sh` clones it into `third_party/`). None of its code is copied here, because its
license is not stated.

## Steps

Each cloud step is one provider-neutral script in `infra/steps/`, and every one resumes when re-run.
Two runners wrap them with spend guards:

* **Modal** (`infra/modal_app.py`, prices in `configs/modal.yaml`): used for step 0 on Modal's free
  $30/month credit. Each command prints machine, $/h and a hard hour/dollar cap and starts nothing
  without `--confirm`.
* **RunPod** (`infra/runpod/run.sh`, prices in `configs/study.yaml`): the main study (cheaper). You
  start the pod; the script installs, syncs inputs, runs the step, saves outputs, and stops the pod
  at `MAX_MINUTES`.

| Step | Modal (`modal run infra/modal_app.py::…`) | RunPod (`STEP=… bash infra/runpod/run.sh`) | Machine | Est. RunPod cost |
|---|---|---|---|---|
| 0. Cost test (~4 h) | `cost_test --confirm` (~$14) | `cost_test` | A100 | ~$6 |
| 0b. H100 probe (optional) | `probe_h100 --confirm` (cap ~$5) | `throughput_probe GPU_NAME=h100` | H100 | – |
| 1a. Download + convert Neso-18K | `prepare_data --confirm` | `prepare_data` | CPU | <$1 |
| 1b. SFT | `sft --confirm` | `sft` | A100 | ~$23 |
| 2. Eval SFT | `evaluate --evals sft=checkpoints/sft/final --confirm` | `eval EVALS="sft=checkpoints/sft/final"` | sim | ~$8 |
| 3–4. Semi-OPD, 3 seeds in lockstep, per round | `semi_opd --seeds 0,1,2 --confirm` | `rollout SEEDS="0 1 2" ROUND=r`, then `score_and_distill` (same vars) | sim, A100 | ~$60 total |
| 5. Eval Semi-OPD (all seeds, one machine) | `evaluate --evals "semi_opd_s0=… semi_opd_s1=… semi_opd_s2=…"` | `eval EVALS="…"` | sim | ~$25 |
| 6. Report | `modal volume get rua-runs runs ./runs` | (in the HF repo) | laptop | free |
| 7. Mac export + timing | `bash infra/setup_mac.sh; rua mac export …; rua mac bench …` | | M2 Air | free |

Totals, estimates until step 0 measures throughput (`rua --config <file> cost project`):
**RunPod ~$122** (`configs/study.yaml`), **~$100 lean** (`configs/lean.yaml`: each model evaluated
once on the 500 standard starts per benchmark instead of three times), **Modal ~$334**. After step 0,
`runs/cost_test/projection.md` has all three with measured throughput.

Where the money goes and what keeps it down:

* Teacher scoring is prefill-only, with 16 episodes in flight so SGLang batches them, and each
  episode's turns in order so its prefix cache is reused. Only 8 turns per rollout are scored.
* SFT and distillation batches are length-bucketed, so little compute goes to padding; logits are
  computed for target tokens only. Step 0 also times SFT without gradient checkpointing.
* All seeds move through each Semi-OPD round together: per round one sim machine and one A100,
  and Neso-27B is loaded once for all seeds. Each model evaluation runs on one machine.
* Neso-18K is downloaded and converted on a CPU machine, not the A100.
* Final checkpoints are bf16 (half the bytes to move); fp32 optimizer state exists only while
  training, for resuming.
* `STORAGE=volume` on RunPod keeps environments and the 54 GB teacher on a network volume, so pods
  after the first skip ~20 minutes of setup each.

## Development

```
pip install -e ".[dev,train,cloud]"
pytest -q          # runs on CPU, no simulator, GPU or Modal account needed
ruff check rua_vlm tests infra/modal_app.py
```

## Not yet verified (checked by `rua check` in step 0)

* Neso-18K's exact message schema (inferred from the dataset card).
* SGLang logprob response details; alignment uses token ids with a safety margin.
* Qwen3.5 chat template prefix stability and teacher/student vocab equality.
* mlx-vlm API names; LIBERO closed-loop on macOS.
* EGL rendering inside Modal containers (falls back to `MUJOCO_GL=osmesa`, slower); the Modal image has not been built yet.
* The teacher's tool list is approximated with Neso's MCP tool schemas (Codex adds its own wrapper).

## Measured on Neso-18K

3,804 of its runs, 80,753 turns, tokenised with the student's own prompt settings (2026-12-22):

| Tokens | Mean | Median | p99 | Max |
|---|---|---|---|---|
| Reply | 300 | 146 | 2,635 | 8,302 |
| Prompt + reply | 3,818 | 4,173 | 6,814 | 13,121 |

Runs average ~22 turns, of which 8 are trained on or scored. `model.max_new_tokens` (4,096) and
`max_seq_len` (8,192) are set from this table. Training drops samples above `max_seq_len` and stops
with an error if more than `max_skipped_fraction` (5%) of them are dropped.

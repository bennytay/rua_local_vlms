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
configs/           study.yaml (full), smoke.yaml (tiny)
infra/             setup scripts; steps/ (one script per cloud step); modal_app.py (runs them on Modal)
tests/             unit + integration tests on a tiny tokenizer and a mock sim (no GPU needed)
```

The Neso harness (github.com/molinx-ai/neso) is used as a pinned dependency on `PYTHONPATH`
(`infra/setup_sim.sh` clones it into `third_party/`). None of its code is copied here, because its
license is not stated.

## Steps

Cloud steps run on [Modal](https://modal.com) through `infra/modal_app.py`. Each command first
prints its machine, hourly price and a hard cap in hours and dollars, and starts nothing without
`--confirm`. A step is stopped at its cap (results so far are kept), and every step resumes if
re-run. The scripts in `infra/steps/` also run on any Linux GPU machine.

```
pip install -e ".[cloud]" && modal setup      # once, on the laptop
```

| Step | Command (`modal run infra/modal_app.py::...`) | Machine | Est. cost |
|---|---|---|---|
| 0. Cost test (~4 h) | `cost_test --confirm` | A100 | ~$14 |
| 1. Convert Neso-18K + SFT | `sft --confirm` | A100 | ~$56 |
| 2. Eval SFT | `evaluate --ckpt checkpoints/sft/final --label sft --confirm` | L4 + 16 cores | ~$26 |
| 3–4. Semi-OPD, per seed (3 rounds; overlap check in seed 0 round 1) | `semi_opd --seed 0 --confirm` (then 1, 2) | both | ~$53 each |
| 5. Eval Semi-OPD, per seed | `evaluate --ckpt checkpoints/semi_opd/s0/r3/final --label semi_opd_s0 --confirm` | L4 + 16 cores | ~$26 each |
| 6. Report | `modal volume get rua-runs runs ./runs && rua report` | laptop | free |
| 7. Mac export + timing | `bash infra/setup_mac.sh; rua mac export ...; rua mac bench ...` | M2 Air | free |

Total ≈ **$333** at Modal list prices (`rua --config configs/study.yaml cost project`). Modal's
Starter plan includes $30 of free compute a month. After step 0, `rua cost measure` replaces the
estimates with measured throughput, and the projection is redone before anything else runs.

Machines (must match `PricesConfig`): **gpu** = A100 80GB + 8 cores + 48 GiB ($3.45/h);
**sim** = L4 + 16 cores + 32 GiB ($1.75/h). Data, checkpoints and runs live on the Modal Volume
`rua-runs`; model weights are cached on `rua-hf`. Training writes a resumable checkpoint every
30 minutes, so a preempted or time-capped run continues where it stopped.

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
* Neso-27B writes ~1K tokens per turn over ~40 turns, so only 8 turns per episode are scored.

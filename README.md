# We must go smaller, part 2: distilling a 27B robot agent into a 2B that runs on a laptop

[Part 1](https://github.com/bennytay/rua_local_llms) trained a text-only Qwen3.5-0.8B on a scripted
expert. Part 2 asks whether a near-frontier robot agent's skill at one job can be moved into a model
small enough to run on a MacBook Air, working from camera pictures.

| | |
|---|---|
| Teacher | [Fast-RUA-27B](https://github.com/roboterax/Fast-RUA) (RL-trained, open weights) |
| Student | Qwen3.5-2B |
| Job | LIBERO-Spatial: put the right one of two bowls on the plate, 10 tasks |
| How both act | short Python scripts over the same robot tools, with SAM 3 to find things in the pictures |
| Method | SFT on the teacher's successful runs; one round of Semi-OPD only if that falls short |

## The plan

1. The teacher plays 495 fresh layouts (all tasks but the drawer one, which it can't do), 40% of them with a red, blue or yellow bowl.
2. Fine-tune the 2B on the clean turns of its successful runs, one whole run at a time.
3. Test the 27B and the fine-tuned 2B on the same 100 stored starts, plus 20 with a green bowl, which no
   training run has, and the untrained 2B on 30. Count how many of each model's scripts run without errors.
4. Decide. Within 5 points of the teacher: done. Too close to call: play another 100 each. Clearly behind but solving some: one Semi-OPD round
   (99 practice runs by the 2B, scored by the teacher, trained on). Near zero: look for a bug in the
   data, or try a 4B. `rua report` prints the tables and which of these applies.

Two rules keep the test honest. LIBERO's stored starts are only ever used for testing: training layouts
are sampled anew from the same regions. And green is only ever used for testing.

## Running it

Every step is one script in `infra/steps/`, and running it again carries on from where it stopped.

| Step | What it does | GPU |
|---|---|---|
| `preflight` | installs, a scripted LIBERO episode, all downloads | none |
| `run_through` | every step below on one task with tiny counts, then a cost estimate from measured speeds | A100 80GB |
| `study` | everything up to the SFT result, in one go: `pilot`, `teacher`, `sft`, `eval` | A100 80GB |
| `pilot` | trains the 2B on the first 100 teacher runs and tests it 30 times; stops the study if it solves 5% or less | A100 80GB |
| `teacher` | the 27B's training runs and its test | A100 80GB |
| `sft` | builds the samples, trains | A100 80GB |
| `eval` | tests the 2B models, prints the report | 24 GB |
| `student` | `sft` and `eval` in one go, once the teacher has played | A100 80GB |
| `semi_opd` | one Semi-OPD round and its tests (`practice`, `score_and_distill`, `eval`) | A100 80GB |

Two ways to run them, both with a hard limit on time:

* **RunPod** (cheaper): create the pod in `infra/runpod/pod.json`, adding a `stopAt` time. It asks for a
  secure-cloud machine ($2.19 an hour): community ones ($1.39) couldn't start their GPU on three hosts. It
  checks the Hugging Face token, installs, runs `study`, saves results to a private dataset on that account as
  it goes, and stops itself. `infra/runpod/run.sh` explains the settings and the limits on spending.
* **Modal**: `modal run infra/modal_app.py::run_through` prints the machine, price and cap, and starts
  nothing without `--confirm`.

SAM 3's weights are gated: ask for access at
[huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) and set `HF_TOKEN`.

`rua cost project` prints the estimate. At the speeds measured in the full run (2026-12-23), on RunPod: about
$10 (4.5 hours) to the SFT result, plus about $2 for the pilot's own training and test. One Semi-OPD round:
about $3 more. On Modal: about $13 and $2.

## On a real SO-101

The arm is played through the same tools the models were trained with, using only the camera on its gripper.
`rua so101` sets it up and runs it, on the Mac the arm is plugged into. **It has only run on a simulated arm so
far**, with a script in the model's place: set the first runs up as if it will do something unexpected.

You need an SO-101 follower, a wide-angle USB camera on the official 32x32 wrist mount (written for the InnoMaker
U20CAM-1080P, whose figures are the starting point; the calibration finds the real ones), and one bowl and one round
plate, measured with a ruler.

```
bash infra/setup_mac.sh && source .venv-mac/bin/activate
HARNESS_ONLY=1 bash infra/setup_sim.sh
alias arm='rua --config configs/so101.yaml so101'
```

1. **Joints.** If the arm was never calibrated with LeRobot: `lerobot-calibrate
   --robot.type=so101_follower --robot.port=<port> --robot.id=<name>`. That file is found by itself.
2. **Camera.** `arm cameras` saves a picture from each camera; set `so101.camera` in `configs/so101.yaml` to its
   number, or on a Mac to its name. If macOS doesn't offer 1920x1080 for it, set `so101.camera_size: [1280, 720]`.
   `so101.camera_setup` is a command to run once the camera is open, for one that needs its exposure set.
   In its picture the fingers come in from the bottom. If the moving jaw is on the left, the camera is on the other side
   of the hand than the official mount: set `so101.camera_other_side: true`. If the joint file was made with the wrist
   turned, set `so101.roll_zero_deg` to what is missing (90, say).
3. **Sizes.** Measure the bowl and the plate into `configs/so101.yaml`. SAM 3 runs in a second terminal from here on:
   `python -m rua_vlm.robot.sam3_mac` (first ask for access to huggingface.co/facebook/sam3 and `hf auth login`).
4. **Calibrate** (5 minutes): `arm calibrate`, the motors off. You stand the closed fingertips on the table three times,
   then put the plate 24 cm in front of the arm and hold the hand still above it in 16 places. It finds the lens, the
   camera's place on the hand and the table's height, and says how many millimetres off it is. In simulation things
   end up 1 to 3 mm from where they are. Do it again whenever the camera or the arm has been moved.
5. **Check:** `arm check`, the plate still there. The arm moves: it looks at the table, then points at up to three
   places on the plate's rim. Go on when it is within 1 cm.
   (A printed sheet is more accurate, under 1 mm: `arm board` makes it; add `--sheet-mm 33` to both commands.)
6. **Play:** put the bowl and plate 17 to 31 cm from the middle of the arm's base, not touching, with nothing under
   the folded arm. A 16 cm bowl and a 22 cm plate fit at 22 cm in front, the bowl 13 cm to the right and the plate 12 cm to the left, handles pointing away from the arm (set `work_x: [0.12, 0.36]` and `work_y: [-0.23, 0.24]`).

   ```
   rua mac export --model <checkpoint folder>       # once: writes runs/mac/models/4bit, 8bit and bf16
   arm play --model mlx:runs/mac/models/4bit --task "pick up the black bowl and place it on the plate"
   ```

If the model misses the rim, `so101.aim_help: true` (off by default) lets it choose the thing, the place and the moment,
and works out the exact spots itself: which point of the bowl's rim to grip, and where the bowl's middle is over the
plate's. `rua_vlm/robot/so101/aim.py` lists every change it makes. Name it wherever you report a result.
`so101.step_limit: 400` gives the model time for a second try.

The arm moves at up to 12 cm/s, plans around the table and itself (not around other things), stops when it is held
back, and lies down where it lay when the attempt ends. Ctrl-C stops it and holds it still until you have it in
your hand. A solved attempt is one where the camera, looking again after the bowl was let go, sees it on the plate, or, if both have one colour, sees nothing beside the
plate. It looks for what the task names ("the black bowl"), so give the colour. An attempt ends after 8 failed scripts in a row.
Pictures, scripts and results are kept in `runs/so101/`.

On a 16 GB M2 Air a step of the 2B takes 4.0 s in 4-bit, 4.9 s in 8-bit and 6.6 s in bf16 beside SAM 3, which adds
about 3 s for each new picture and 1 to 1.5 s for each thing looked for. Whether 4-bit solves as many tasks as bf16
hasn't been tested. One gap: on a Mac the harness's sandbox for the model's scripts lacks the Linux kernel's
protection (it still blocks imports and file access in Python).

Without the arm: `bash infra/setup_so101_sim.sh`, then add `--sim` to `arm play`, and `--attempts 12` for that many
attempts with the bowl and plate in other places each time (the same places for every model). To try only the arm's code, start
`python -m rua_vlm.robot.fake_sam3` in SAM 3's place and
`arm play --sim --model script:tests/scripts/so101_red_bowl.py --task "pick up the red bowl and place it on the plate"`.

## The code

```
rua_vlm/
  tasks.py       which episodes: tasks, starts, bowl colours
  robot/         Fast-RUA's harness and LIBERO, driven by any model, recording every reply
                 (-o play.gripper_only=true: one camera on the gripper, no depth, as on the SO-101)
    so101/       the real arm: servos, motion, camera calibration, and a simulated stand-in
  render.py      messages -> prompt text        parsing.py   reply -> tool calls
  generate.py    model backends: SGLang, MLX (generate_mlx.py), transformers, a fixed script
  rollout.py     many episodes at once, resumable
  episodes.py    what an episode is on disk     data/        episodes -> training samples, lengths
  train/         SFT, teacher scoring, Semi-OPD, on one trainer
  eval/          statistics, report, the decision
  deploy/mlx.py  the Mac: export and timing
  costs.py       measured speeds -> hours and dollars
  checks.py      assumptions to verify before a long run
  cli.py         the `rua` command
configs/         study.yaml (RunPod prices), modal.yaml, smoke.yaml (the run-through),
                 pilot.yaml
```

Things worth knowing:

* **Fast-RUA's harness is a pinned checkout, not a copy.** `infra/setup_sim.sh` clones it into
  `third_party/`. Prompts, settings and tools are those of its published LIBERO evaluation
  (`harness/prompts/libero`; its RL code uses a version that differs in a few sentences).
* **Training sees exactly what was played.** Each turn stores the prompt text and the raw reply, and SFT,
  scoring and Semi-OPD use those strings. The teacher's chat template renders the student's prompts too.
* **Fresh layouts are checked.** LIBERO sometimes samples overlapping objects, which the simulator then
  throws apart (about 4 in 10 layouts on three of the tasks). Those are drawn again.
* **A dead server is not a failed attempt.** If the model server, SAM 3 or the simulator breaks, the
  episode isn't saved and is played again next time; eight in a row stop the run.

## Development

```
pip install -e ".[dev,train,cloud]"
bash infra/setup_sim.sh     # optional: without it the tests that need the harness or LIBERO are skipped
pytest -q                   # no GPU needed
ruff check .
```

`python -m rua_vlm.robot.fake_sam3` stands in for SAM 3 by segmenting colours, which is enough for
`rua collect --model script:tests/scripts/red_bowl_next_to_ramekin.py`-style dry runs, never for results.

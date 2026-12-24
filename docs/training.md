# Running the study

Commands run from the repo root.

## Steps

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

## What the study does

1. The teacher plays 495 fresh layouts (all tasks but the drawer one, which it can't do), 40% of them with a red, blue or yellow bowl.
2. Fine-tune the 2B on the clean turns of its successful runs, one whole run at a time.
3. Test the 27B and the fine-tuned 2B on the same 100 stored starts, plus 20 with a green bowl, which no
   training run has, and the untrained 2B on 30. Count how many of each model's scripts run without errors.
4. Decide. Within 5 points of the teacher: done. Too close to call: play another 100 each. Clearly behind but solving some: one Semi-OPD round
   (99 practice runs by the 2B, scored by the teacher, trained on). Near zero: look for a bug in the
   data, or try a 4B. `rua report` prints the tables and which of these applies.

Two rules keep the test honest. LIBERO's stored starts are only ever used for testing: training layouts
are sampled anew from the same regions. And green is only ever used for testing.

## Design notes

* **Fast-RUA's harness is a pinned checkout, not a copy.** `infra/setup_sim.sh` clones it into
  `third_party/`. Prompts, settings and tools are those of its published LIBERO evaluation
  (`harness/prompts/libero`; its RL code uses a version that differs in a few sentences).
* **Training sees exactly what was played.** Each turn stores the prompt text and the raw reply, and SFT,
  scoring and Semi-OPD use those strings. The teacher's chat template renders the student's prompts too.
* **Fresh layouts are checked.** LIBERO sometimes samples overlapping objects, which the simulator then
  throws apart (about 4 in 10 layouts on three of the tasks). Those are drawn again.
* **A dead server is not a failed attempt.** If the model server, SAM 3 or the simulator breaks, the
  episode isn't saved and is played again next time; eight in a row stop the run.

## Without SAM 3

`python -m rua_vlm.robot.fake_sam3` stands in for SAM 3 by segmenting colours, which is enough for
`rua collect --model script:tests/scripts/red_bowl_next_to_ramekin.py`-style dry runs, never for results.

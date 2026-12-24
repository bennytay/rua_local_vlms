"""`rua`: one command line for every step of the study. Each subcommand is a thin wrapper.

    rua collect      the teacher plays training layouts            -> data/teacher_runs
    rua samples      clean turns of its successful runs            -> data/sft_samples
    rua lengths      how long the prompts and replies are
    rua train sft    fine-tune the 2B on them                      -> checkpoints/sft
    rua eval         any model on the same 100 starts, plus the held-out colour -> runs/eval/<label>
    rua report       results tables, and what the plan says to do next

    rua practice     only if SFT falls short: the student plays    -> data/practice_runs
    rua score        the teacher scores what the student wrote     -> data/scored_samples
    rua train distill  Semi-OPD on those scores                    -> checkpoints/semi_opd

    rua check        assumptions to verify on a machine before a long run
    rua cost         measure speeds, project hours and dollars
    rua mac          MLX export and laptop timing
    rua so101        the real arm: cameras, board, calibrate, check, play

Every command takes `--config` (default configs/study.yaml) and `-o key.sub=value` overrides.
Models are given as sglang:URL, mlx:PATH, hf:PATH or script:FILE.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from .config import StudyConfig, load_config

DEFAULT_CONFIG = "configs/study.yaml"
log = logging.getLogger("rua")

# Training layouts: teacher and practice runs never share a start, however many are played.
COLLECT_OFFSET, PRACTICE_OFFSET = 0, 500_000


# --- playing ---------------------------------------------------------------------------------------

def _play(args, cfg: StudyConfig, specs, output: str, label: str) -> None:
    from .rollout import Player, run_many

    player = Player(args.model, cfg.model.teacher, cfg.play, label=label, seed=cfg.seed)
    print(json.dumps({"output": output, **run_many(player, specs, output, workers=cfg.play.workers)}))


def cmd_collect(args, cfg: StudyConfig) -> None:
    from .tasks import training_specs

    specs = training_specs(cfg.collect.per_task, recoloured=cfg.collect.recoloured, offset=COLLECT_OFFSET,
                           tasks=args.tasks, seed=cfg.seed)
    specs = [s for s in specs if s.task not in cfg.collect.leave_out]
    _play(args, cfg, specs, cfg.collect.output, "teacher")


def cmd_practice(args, cfg: StudyConfig) -> None:
    from .tasks import NUM_TASKS, training_specs

    # not the task that the teacher can't solve: it has nothing to teach there
    tasks = [t for t in args.tasks or range(NUM_TASKS) if t not in cfg.collect.leave_out]
    specs = training_specs(cfg.distill.per_task, recoloured=cfg.distill.recoloured, offset=PRACTICE_OFFSET,
                           tasks=tasks, seed=cfg.seed)
    _play(args, cfg, specs, cfg.distill.practice, "practice")


def cmd_eval(args, cfg: StudyConfig) -> None:
    from .tasks import HELD_OUT_COLOUR, eval_specs

    root = Path(cfg.eval.output) / args.label
    untrained = args.label == "untrained"
    per_task = min(cfg.eval.per_task, cfg.eval.untrained_per_task) if untrained else cfg.eval.per_task
    _play(args, cfg, eval_specs(per_task, tasks=args.tasks), str(root / "black"), args.label)
    if not untrained and cfg.eval.held_out_colour_per_task:
        specs = eval_specs(cfg.eval.held_out_colour_per_task, colour=HELD_OUT_COLOUR, tasks=args.tasks)
        _play(args, cfg, specs, str(root / "held_out_colour"), args.label)


def cmd_report(args, cfg: StudyConfig) -> None:
    from .eval.report import report

    print(report(cfg.eval.output, student=args.student))


def cmd_gate(args, cfg: StudyConfig) -> None:
    from .eval.report import BARELY_WORKS, tally

    t = tally(Path(cfg.eval.output) / args.student / "black")
    ok = t.n > 0 and t.rate > BARELY_WORKS
    print(f"{args.student} solved {t.successes} of {t.n}: " +
          ("worth going on" if ok else f"not above {BARELY_WORKS:.0%}, so stop here"))
    raise SystemExit(0 if ok else 3)


# --- data ------------------------------------------------------------------------------------------

def cmd_samples(args, cfg: StudyConfig) -> None:
    from .data.samples import sft_samples, write_samples
    from .episodes import read_episodes

    if any(Path(cfg.sft.samples).glob("*.parquet")):
        raise SystemExit(f"{cfg.sft.samples} already has samples; delete it to rebuild")
    dropped: Counter = Counter()
    n = write_samples((s for e in read_episodes(cfg.collect.output) for s in sft_samples(e, dropped)),
                      cfg.sft.samples, seed=cfg.seed)
    print(json.dumps({"samples": n, "turns_left_out": dict(dropped)}))


def cmd_lengths(args, cfg: StudyConfig) -> None:
    from .data.lengths import cut_off_share, lengths
    from .episodes import read_episodes

    episodes = list(read_episodes(args.episodes or cfg.collect.output, with_images=False))
    for name, row in lengths(episodes).items():
        print(f"{name:<24}" + "  ".join(f"{k} {v:,.0f}" for k, v in row.items()))
    print(f"replies cut off at max_new_tokens={cfg.play.max_new_tokens}: {cut_off_share(episodes):.2%}")


# --- training --------------------------------------------------------------------------------------

def cmd_train(args, cfg: StudyConfig) -> None:
    if args.stage == "sft":
        from .train.sft import run_sft

        print(run_sft(cfg, cfg.sft.samples, max_steps=args.max_steps, num_workers=args.loader_workers))
    else:
        from .train.distill import run_distill

        print(run_distill(cfg, cfg.distill.scored, init=args.init or f"{cfg.sft.output}/final",
                          output=cfg.distill.output, max_steps=args.max_steps, num_workers=args.loader_workers))


def cmd_score(args, cfg: StudyConfig) -> None:
    from .render import PromptRenderer
    from .train.teacher import SGLangScorer, score_rollouts, scoring_problem

    scorer = SGLangScorer(args.url, PromptRenderer(cfg.model.teacher), top_k=cfg.distill.top_k)
    stats = score_rollouts(cfg.distill.practice, cfg.distill.scored, scorer=scorer, seed=cfg.seed,
                           concurrency=cfg.distill.scoring_concurrency, max_tokens=cfg.distill.max_seq_len)
    print(json.dumps(stats))
    problem = scoring_problem(stats)
    # scoring_stats.json marks the scoring as done (steps skip it when resuming), so a failed one
    # leaves its numbers under another name.
    name = "scoring_stats.failed.json" if problem else "scoring_stats.json"
    (Path(cfg.distill.scored) / name).write_text(json.dumps(stats, indent=2))
    if problem:
        raise SystemExit(f"teacher scoring failed: {problem} (see the log for why)")


# --- checks, cost, Mac -----------------------------------------------------------------------------

def cmd_check(args, cfg: StudyConfig) -> None:
    from .checks import run_checks

    raise SystemExit(0 if run_checks(cfg, live=args.live) else 1)


def cmd_cost(args, cfg: StudyConfig) -> None:
    from . import costs

    if args.action == "measure":
        Path(args.speeds).parent.mkdir(parents=True, exist_ok=True)
        Path(args.speeds).write_text(json.dumps(costs.measure(cfg), indent=2))
        print(Path(args.speeds).read_text())
    else:
        print(costs.render(cfg, *costs.Speeds.load(args.speeds)))


def cmd_mac(args, cfg: StudyConfig) -> None:
    from .deploy import mlx

    if args.action == "export":
        for precision in cfg.mac.precisions:
            print(mlx.export(args.model, f"{cfg.mac.output}/models", precision))
    else:
        if not args.episodes:
            raise SystemExit("mac bench needs --episodes (evaluation runs to take real prompts from)")
        result = mlx.bench(cfg, args.model, args.episodes, n=cfg.mac.latency_prompts, label=args.label)
        print(json.dumps(result, indent=2))
        mlx.write_result(result, cfg.mac.output)


def cmd_so101(args, cfg: StudyConfig) -> None:
    from .robot.so101 import cli as so101

    if args.action == "play" and not args.model:
        raise SystemExit("so101 play needs --model")
    if args.action == "cameras":
        so101.cameras(cfg.so101)
    elif args.action == "board":
        so101.make_board(cfg.so101)
    elif args.action == "calibrate":
        so101.run_calibration(cfg.so101, cfg.play.sam3_url, args.sheet_mm)
    elif args.action == "check":
        so101.check(cfg.so101, cfg.play.sam3_url, args.sheet_mm)
    else:
        if args.sim:
            so101.play_simulated(cfg, args.model, args.task, args.attempts)
        else:
            so101.play_real(cfg, args.model, args.task)


# --- parser ----------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rua", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-o", "--override", action="append", default=[], help="key.sub=value (repeatable)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name: str, fn, help: str) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        return s

    for name, fn, help in (("collect", cmd_collect, "teacher runs on training layouts"),
                           ("practice", cmd_practice, "student runs on training layouts, for Semi-OPD"),
                           ("eval", cmd_eval, "test a model on the stored starts")):
        s = command(name, fn, help)
        s.add_argument("--model", required=True, help="sglang:URL | mlx:PATH | hf:PATH | script:FILE")
        s.add_argument("--tasks", type=int, nargs="+", help="only these tasks (default: all ten)")
        if name == "eval":
            s.add_argument("--label", required=True, help="teacher, untrained, sft, semi_opd ...")

    s = command("report", cmd_report, "results tables")
    s.add_argument("--student", default="sft", help="the label to compare with the teacher")
    s = command("gate", cmd_gate, "exit code 3 if the student barely solves anything")
    s.add_argument("--student", default="sft")
    command("samples", cmd_samples, "SFT samples from the teacher's runs")
    s = command("lengths", cmd_lengths, "prompt and reply lengths")
    s.add_argument("--episodes", help="default: the teacher's runs")

    s = command("train", cmd_train, "SFT, or Semi-OPD on scored samples")
    s.add_argument("stage", choices=["sft", "distill"])
    s.add_argument("--init", help="distill only: checkpoint to start from (default: the SFT one)")
    s.add_argument("--max-steps", type=int)
    s.add_argument("--loader-workers", type=int, default=4)
    s = command("score", cmd_score, "teacher scores on the practice runs")
    s.add_argument("--url", default="http://127.0.0.1:30000", help="SGLang server with the teacher")

    s = command("check", cmd_check, "verify assumptions before a long run")
    s.add_argument("--live", action="store_true", help="also play a scripted episode (LIBERO and SAM 3)")
    s = command("cost", cmd_cost, "speeds and cost projection")
    s.add_argument("action", choices=["measure", "project"])
    s.add_argument("--speeds", default="runs/speeds.json")
    s = command("mac", cmd_mac, "MLX export and laptop timing")
    s.add_argument("action", choices=["export", "bench"])
    s.add_argument("--model", required=True, help="HF checkpoint (export) or MLX folder (bench)")
    s.add_argument("--episodes")
    s.add_argument("--label", default="")
    s = command("so101", cmd_so101, "the real arm")
    s.add_argument("action", choices=["cameras", "board", "calibrate", "check", "play"])
    s.add_argument("--sheet-mm", type=float, help="calibrate, check: use the printed sheet, a square of which measures this (33)")
    s.add_argument("--model", help="play: as for eval")
    s.add_argument("--task", default="pick up the black bowl and place it on the plate", help="play: what to do")
    s.add_argument("--sim", action="store_true", help="play: on the simulated arm")
    s.add_argument("--attempts", type=int, default=1, help="play --sim: this many, each with the things in another place")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for chatty in ("httpx", "httpx2"):
        logging.getLogger(chatty).setLevel(logging.WARNING)
    args.fn(args, load_config(args.config, args.override))


if __name__ == "__main__":
    main()

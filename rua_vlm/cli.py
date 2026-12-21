"""`rua`: one command line for every step of the study. Each subcommand is a thin wrapper.

    rua neso18k inspect|convert      Neso-18K -> episodes (+ teacher_prefix.json)
    rua samples build                episodes -> SFT sample shards
    rua rollout                      play episodes with a policy (student or teacher)
    rua eval                         rollout over the evaluation benchmarks, one dir per cell
    rua train sft                    SFT on Neso-18K
    rua teacher score                Neso-27B top-k scores on student rollouts (Semi-OPD)
    rua train distill                one Semi-OPD training round on scored samples
    rua overlap                      teacher/student top-k overlap (step 3)
    rua check                        step 0 checks: tokenizers, templates, tool format
    rua report                       results table
    rua mac export|bench             MLX export and laptop timing
    rua cost project|measure         GPU-hour and $ projection

Every command takes `--config` (default configs/study.yaml) and `-o key.sub=value` overrides.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

from .config import StudyConfig, load_config

DEFAULT_CONFIG = "configs/study.yaml"
log = logging.getLogger("rua")


def _config(args) -> StudyConfig:
    path = args.config if args.config and Path(args.config).exists() else None
    return load_config(path, args.override or [])


# --- data ------------------------------------------------------------------------------------

def cmd_neso18k(args, cfg: StudyConfig) -> None:
    from .data import neso18k

    if args.action == "inspect":
        print(neso18k.inspect_rows(args.source, args.n))
    else:
        stats = neso18k.convert(args.source, args.output, limit=args.limit)
        print(json.dumps(stats, indent=2))


def cmd_samples(args, cfg: StudyConfig) -> None:
    from .context import ContextBuilder
    from .data.samples import sft_samples, write_samples
    from .episodes import read_episodes

    builder = ContextBuilder(cfg.context)
    rng = random.Random(cfg.seed)

    def generate():
        for source in args.episodes:
            for e in read_episodes(source):
                if args.successes_only and not e.success:
                    continue
                if not cfg.sft.include_subtasks and e.meta.get("kind", "full") != "full":
                    continue
                yield from sft_samples(e, builder, turns_per_episode=args.turns_per_episode
                                       if args.turns_per_episode is not None else cfg.sft.turns_per_episode, rng=rng)

    n = write_samples(generate(), args.output, seed=cfg.seed)
    print(f"wrote {n} samples to {args.output}")


# --- rollouts and evaluation ---------------------------------------------------------------------

def _job(args, cfg: StudyConfig, *, temperature: float, extra: dict | None = None):
    from .rollout import RolloutJob

    return RolloutJob(policy=args.policy, model=args.template_model or cfg.model.student, context=cfg.context,
                      tools=cfg.context.tools, temperature=temperature, top_p=cfg.eval.top_p,
                      max_new_tokens=cfg.model.max_new_tokens, enable_thinking=cfg.model.enable_thinking,
                      max_turns=cfg.sim.max_turns, max_actions=cfg.sim.max_actions, resolution=cfg.sim.resolution,
                      prompt=getattr(args, "prompt", "student"), teacher_prefix=getattr(args, "prefix", None),
                      template_kwargs={"reasoning_effort": "medium"} if getattr(args, "prompt", "") == "teacher" else {},
                      extra_meta=extra or {})


def _specs(benchmark: str, *, per_task: int, seed: int, first_init: int = 0, limit: int | None = None):
    from .sim.suites import EpisodeSpec, eval_episodes, get_benchmark

    if first_init:
        bench = get_benchmark(benchmark)
        specs = [EpisodeSpec(benchmark, suite, t, first_init + i, seed)
                 for suite in bench.suites for t in range(bench.tasks or 0) for i in range(per_task)]
    else:
        specs = eval_episodes(benchmark, per_task=per_task, seed=seed)
    if limit:
        specs = random.Random(seed).sample(specs, min(limit, len(specs)))
    return specs


def cmd_rollout(args, cfg: StudyConfig) -> None:
    from .rollout import run_many

    specs = _specs(args.benchmark, per_task=args.per_task, seed=args.seed, first_init=args.first_init,
                   limit=args.limit)
    job = _job(args, cfg, temperature=args.temperature if args.temperature is not None else cfg.distill.temperature,
               extra={"stage": args.stage})
    counts = run_many(job, specs, args.output, workers=args.workers or cfg.sim.workers)
    print(json.dumps(counts))


def cmd_eval(args, cfg: StudyConfig) -> None:
    from .episodes import read_metas
    from .eval.stats import markdown_table, summarize
    from .rollout import run_many

    for bench in args.benchmarks or cfg.eval.suites:
        for seed in args.seeds or cfg.eval.env_seeds:
            out = Path(cfg.eval.output) / args.label / bench / f"s{seed}"
            specs = _specs(bench, per_task=cfg.eval.episodes_per_task, seed=seed, limit=args.limit)
            job = _job(args, cfg, temperature=cfg.eval.temperature, extra={"stage": "eval", "label": args.label})
            counts = run_many(job, specs, str(out), workers=args.workers or cfg.sim.workers)
            log.info("%s %s seed %s: %s", args.label, bench, seed, counts)
            print(markdown_table(summarize(read_metas(out), by=("benchmark",))))


def cmd_report(args, cfg: StudyConfig) -> None:
    from .eval.report import results_table

    print(results_table(args.root or cfg.eval.output))


# --- training ----------------------------------------------------------------------------------

def cmd_train(args, cfg: StudyConfig) -> None:
    if args.stage == "sft":
        from .train.sft import run_sft

        print(run_sft(cfg, args.samples, init=args.init, output=args.output, max_steps=args.max_steps,
                      num_workers=args.workers))
    else:
        from .train.distill import run_distill

        if not args.init:
            raise SystemExit("distill needs --init (the SFT or previous-round checkpoint)")
        print(run_distill(cfg, args.samples, init=args.init, output=args.output or cfg.distill.output,
                          max_steps=args.max_steps, num_workers=args.workers))


def _dataset_targets(cfg: StudyConfig):
    from .render import PromptRenderer
    from .tools import get_tools

    return PromptRenderer(cfg.model.student, enable_thinking=cfg.model.enable_thinking), get_tools(cfg.context.tools)


def cmd_teacher(args, cfg: StudyConfig) -> None:
    from .context import ContextBuilder
    from .render import PromptRenderer
    from .train.teacher import HFScorer, SGLangScorer, TeacherContext, score_rollouts

    renderer = PromptRenderer(cfg.model.teacher, enable_thinking=True,
                              template_kwargs={"reasoning_effort": "medium"})
    window = ContextBuilder(cfg.context) if args.teacher_context == "student" else None
    teacher = TeacherContext.load(args.prefix, window=window)
    if cfg.distill.teacher_backend == "sglang":
        scorer = SGLangScorer(args.url or cfg.distill.teacher_url, renderer, top_k=cfg.distill.top_k)
    else:
        from .train.modeling import load_student

        model, processor = load_student(cfg.model.teacher, dtype=cfg.model.dtype)
        scorer = HFScorer(model, processor, top_k=cfg.distill.top_k)
    stats = score_rollouts(args.episodes, args.output, scorer=scorer, teacher_renderer=renderer, teacher=teacher,
                           student_builder=ContextBuilder(cfg.context),
                           success_fraction=args.success_fraction if args.success_fraction is not None
                           else cfg.distill.success_fraction, seed=cfg.seed, limit=args.limit, skip=args.skip,
                           turns_per_episode=cfg.distill.turns_per_episode,
                           concurrency=(args.concurrency or cfg.distill.scoring_concurrency)
                           if cfg.distill.teacher_backend == "sglang" else 1,
                           dataset_targets=_dataset_targets(cfg) if args.dataset else None)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    print(json.dumps(stats))
    problem = scoring_problem(stats, max_failed_fraction=args.max_failed_fraction)
    # scoring_stats.json marks the scoring as done (steps skip it on resume), so a failed scoring
    # writes its stats under another name.
    name = "scoring_stats.failed.json" if problem else "scoring_stats.json"
    (Path(args.output) / name).write_text(json.dumps(stats, indent=2))
    if problem:
        raise SystemExit(f"teacher scoring failed: {problem} (see the log for why)")


def scoring_problem(stats: dict, *, max_failed_fraction: float = 0.05) -> str | None:
    """Why a scoring run can't be used, or None. A dead or out-of-memory teacher server shows up as
    failed turns (connection refused), so too many failures means the scores (and timings) are wrong."""
    if stats["episodes"] and not stats["turns"]:
        return "no turn was scored, nothing to distil"
    tried = stats["turns"] + stats["failed"]
    if tried and stats["failed"] / tried > max_failed_fraction:
        return f"{stats['failed']} of {tried} turns failed (limit {max_failed_fraction:.0%})"
    return None


def cmd_overlap(args, cfg: StudyConfig) -> None:
    from .train.distill import measure_overlap

    print(json.dumps(measure_overlap(cfg, args.scored, model_path=args.model, limit=args.limit), indent=2))


def cmd_check(args, cfg: StudyConfig) -> None:
    from .checks import run_checks

    ok = run_checks(cfg, episodes=args.episodes, live=args.live)
    raise SystemExit(0 if ok else 1)


# --- Mac and cost ------------------------------------------------------------------------------

def cmd_mac(args, cfg: StudyConfig) -> None:
    from .deploy import mlx

    if args.action == "export":
        for precision in args.precisions or cfg.mac.precisions:
            print(mlx.export(args.model, args.output or cfg.mac.output + "/models", precision))
    else:
        result = mlx.bench(cfg, args.model, args.template_model or cfg.model.student, args.episodes,
                           n=args.n or cfg.mac.latency_prompts, label=args.label)
        print(json.dumps(result, indent=2))
        mlx.write_result(result, cfg.mac.output)


def cmd_cost(args, cfg: StudyConfig) -> None:
    from . import costs

    if args.action == "measure":
        from .cost_measure import measure

        tp, missing = measure(rollouts=args.rollouts, rollout_wall_s=args.rollout_wall_s, scoring=args.scoring,
                              sft_log=args.sft_log, distill_log=args.distill_log, workers=args.workers,
                              reference=args.reference)
        costs.save_measurements(tp, args.output)
        print(json.dumps(tp.__dict__, indent=2))
        if missing:
            msg = "not measured (the projection would use the plan's guesses): " + ", ".join(missing)
            if args.strict:
                raise SystemExit(msg)
            log.warning(msg)
    else:
        tp = costs.Throughput.load(args.measurements)
        print(costs.render(costs.project(cfg, tp, seeds=args.seeds), tp))


# --- parser ------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rua", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-o", "--override", action="append", help="key.sub=value (repeatable)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("neso18k", help="inspect or convert Neso-18K shards")
    s.add_argument("action", choices=["inspect", "convert"])
    s.add_argument("source", help="raw Neso-18K parquet file, directory or glob")
    s.add_argument("output", nargs="?", default="data/neso18k")
    s.add_argument("-n", type=int, default=3)
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_neso18k)

    s = sub.add_parser("samples", help="build training sample shards from episodes")
    s.add_argument("action", choices=["build"])
    s.add_argument("episodes", nargs="+")
    s.add_argument("--output", required=True)
    s.add_argument("--turns-per-episode", type=int)
    s.add_argument("--successes-only", action="store_true")
    s.set_defaults(fn=cmd_samples)

    def policy_args(sp):
        sp.add_argument("--policy", required=True, help="sglang:URL | mlx:PATH | hf:PATH | oracle (mock only)")
        sp.add_argument("--template-model", help="checkpoint whose chat template renders prompts")
        sp.add_argument("--workers", type=int)
        sp.add_argument("--limit", type=int)
        sp.add_argument("--prompt", choices=["student", "teacher"], default="student",
                        help="teacher = Neso's own context (to run Neso-27B itself)")
        sp.add_argument("--prefix", default="data/neso18k/teacher_prefix.json", help="for --prompt teacher")

    s = sub.add_parser("rollout", help="play episodes and save them")
    policy_args(s)
    s.add_argument("--benchmark", default="libero_spatial")
    s.add_argument("--output", required=True)
    s.add_argument("--per-task", type=int, default=50)
    s.add_argument("--first-init", type=int, default=0, help="first init-state index (>= 1000000 = fresh training layouts)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--temperature", type=float)
    s.add_argument("--stage", default="rollout")
    s.set_defaults(fn=cmd_rollout)

    s = sub.add_parser("eval", help="evaluate a policy on the study's benchmarks")
    policy_args(s)
    s.add_argument("--label", required=True)
    s.add_argument("--benchmarks", nargs="*")
    s.add_argument("--seeds", nargs="*", type=int)
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("report", help="results table from evaluation runs")
    s.add_argument("--root")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("train", help="SFT or one Semi-OPD round")
    s.add_argument("stage", choices=["sft", "distill"])
    s.add_argument("--samples", required=True, nargs="+", help="sample shard dirs (scored shards for distill)")
    s.add_argument("--init")
    s.add_argument("--output")
    s.add_argument("--max-steps", type=int)
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("teacher", help="score student rollouts with the teacher")
    s.add_argument("action", choices=["score"])
    s.add_argument("--episodes", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--url")
    s.add_argument("--prefix", default="data/neso18k/teacher_prefix.json")
    s.add_argument("--teacher-context", choices=["full", "student"], default="full")
    s.add_argument("--success-fraction", type=float)
    s.add_argument("--max-failed-fraction", type=float, default=0.05,
                   help="fail if more than this share of turns could not be scored")
    s.add_argument("--dataset", action="store_true",
                   help="episodes are dataset episodes (Neso-18K): targets are rendered turns, not sampled text")
    s.add_argument("--limit", type=int)
    s.add_argument("--skip", type=int, default=0, help="pass over this many episodes first")
    s.add_argument("--concurrency", type=int, help="episodes in flight (default: distill.scoring_concurrency)")
    s.set_defaults(fn=cmd_teacher)

    s = sub.add_parser("overlap", help="teacher/student top-k overlap on scored samples")
    s.add_argument("--scored", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--limit", type=int, default=2000)
    s.set_defaults(fn=cmd_overlap)

    s = sub.add_parser("check", help="step 0 consistency checks")
    s.add_argument("--episodes", help="converted Neso-18K dir to compare tool formats against")
    s.add_argument("--live", action="store_true", help="also open a LIBERO session (simulator venv)")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("mac", help="MLX export and laptop timing")
    s.add_argument("action", choices=["export", "bench"])
    s.add_argument("--model", required=True, help="HF checkpoint (export) or MLX dir (bench)")
    s.add_argument("--template-model")
    s.add_argument("--episodes", help="eval episodes to take prompts from (bench)")
    s.add_argument("--precisions", nargs="*")
    s.add_argument("--output")
    s.add_argument("--label", default="")
    s.add_argument("-n", type=int)
    s.set_defaults(fn=cmd_mac)

    s = sub.add_parser("cost", help="cost projection")
    s.add_argument("action", choices=["project", "measure"])
    s.add_argument("--measurements", default="runs/cost_test/measurements.json")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--rollouts")
    s.add_argument("--rollout-wall-s", type=float)
    s.add_argument("--scoring", nargs="+", help="scoring_stats.json files; the fastest is used")
    s.add_argument("--strict", action="store_true", help="fail if any rate could not be measured")
    s.add_argument("--sft-log", nargs="+")
    s.add_argument("--workers", type=int, default=8, help="simulator workers used for --rollouts")
    s.add_argument("--distill-log")
    s.add_argument("--reference", help="episodes whose turns per episode stand for a trained policy (Neso-18K)")
    s.add_argument("--output", default="runs/cost_test/measurements.json")
    s.set_defaults(fn=cmd_cost)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    args.fn(args, _config(args))


if __name__ == "__main__":
    main()

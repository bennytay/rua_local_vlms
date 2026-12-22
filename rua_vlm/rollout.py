"""Many episodes in parallel processes, saved as they finish.

Teacher runs, the student's practice runs and evaluation all come through here. The model and SAM 3
are servers shared by every worker; each worker starts a simulator of its own per episode.
"""

from __future__ import annotations

import logging
import traceback
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass

from .config import PlayConfig
from .episodes import Episode, EpisodeWriter
from .generate import Sampling, make_generator
from .render import PromptRenderer
from .tasks import EpisodeSpec

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Player:
    """What a worker needs to play: plain data, so it can cross to another process."""

    model: str  # a rua_vlm.generate.make_generator spec
    template: str  # checkpoint or hub id whose chat template renders the prompts
    play: PlayConfig
    label: str = ""  # stored with every episode
    seed: int = 0

    def __call__(self, spec: EpisodeSpec) -> Episode:
        from .robot.gateway import RecordingGateway
        from .robot.play import play

        sampling = Sampling(temperature=self.play.temperature, top_p=self.play.top_p,
                            max_new_tokens=self.play.max_new_tokens, seed=_seed(spec, self.seed))
        gateway = RecordingGateway(make_generator(self.model), _renderer(self.template), sampling)
        episode = play(spec, gateway, self.play)
        episode.meta["label"] = self.label
        return episode


_RENDERERS: dict[str, PromptRenderer] = {}  # one tokenizer per worker process, not per episode


def _renderer(template: str) -> PromptRenderer:
    return _RENDERERS.setdefault(template, PromptRenderer(template))


def _seed(spec: EpisodeSpec, seed: int) -> int:
    # A turn adds its number, so episodes need seeds well apart; SGLang takes 32-bit seeds.
    return zlib.crc32(f"{seed}/{spec.id}".encode()) % 2_000_000 * 1000


def _attempt(player, spec: EpisodeSpec) -> tuple[EpisodeSpec, Episode | None, str]:
    try:
        return spec, player(spec), ""
    except Exception:  # noqa: BLE001 - one broken episode must not end a long run
        return spec, None, traceback.format_exc()


MAX_BROKEN_IN_A_ROW = 8  # a dead server breaks every episode: stop paying for the machine


def run_many(player, specs: list[EpisodeSpec], output: str, *, workers: int = 6, shard_size: int = 25,
             max_age_s: float = 600.0) -> dict[str, int]:
    """Play `specs` and append them to `output`. Episodes already there are skipped, so re-running resumes.

    Broken episodes (a server or simulator failure) are not saved, so a re-run plays them again.
    """
    writer = EpisodeWriter(output, shard_size=shard_size, max_age_s=max_age_s)
    todo = [s for s in specs if s.id not in writer.done_ids]
    counts = {"wanted": len(specs), "done_before": len(specs) - len(todo), "played": 0, "succeeded": 0, "broken": 0}
    log.info("%d episodes to play, %d already done", len(todo), counts["done_before"])
    broken_in_a_row = 0
    pool = ProcessPoolExecutor(max_workers=max(1, workers))
    try:
        queue = iter(todo)
        pending = {pool.submit(_attempt, player, s) for _, s in zip(range(workers), queue)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                spec, episode, error = future.result()
                if episode is None:
                    counts["broken"] += 1
                    broken_in_a_row += 1
                    log.error("episode %s broke:\n%s", spec.id, error)
                    if broken_in_a_row >= MAX_BROKEN_IN_A_ROW:
                        raise RuntimeError(f"{broken_in_a_row} episodes in a row broke; last: {error.splitlines()[-1]}")
                else:
                    broken_in_a_row = 0
                    counts["played"] += 1
                    counts["succeeded"] += episode.success
                    writer.write(episode)
                    log.info("%s %s in %d turns (%d of %d)", spec.id, "solved" if episode.success else "failed",
                             len(episode.turns), counts["played"], len(todo))
                following = next(queue, None)
                if following is not None:
                    pending.add(pool.submit(_attempt, player, following))
        pool.shutdown()
    except BaseException:  # including Ctrl-C and a time limit: don't wait for episodes in flight
        for process in list(getattr(pool, "_processes", {}).values()):
            process.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        writer.close()
    return counts

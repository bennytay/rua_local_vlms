"""Play one episode with Fast-RUA's harness and return it as an `Episode`.

The prompt, tools, sandbox, perception and pass/fail check are all the harness's. We only supply the
model (`RecordingGateway`) and the start (`StudySession`), and join the harness's records to each turn.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import httpx

from ..config import PlayConfig
from ..episodes import Episode, Turn
from ..tasks import EpisodeSpec
from .gateway import RecordingGateway
from .gripper_only import GripperOnlySession
from .harness import SimInstall
from .session import StudySession

from rua_harness.runtime import episode as runtime  # isort: skip


class InfrastructureError(RuntimeError):
    """The episode says nothing about the model: a server or the simulator failed. Play it again."""


class RecordedEpisode(runtime.Episode):
    def __init__(self, session, settings: runtime.Settings, result_dir: Path, gateway: RecordingGateway):
        super().__init__(session, settings, result_dir)
        self._ours = gateway

    def _setup(self) -> None:
        super()._setup()
        self.gateway.close()  # the harness's own HTTP client, never used
        self.gateway = self._ours


def play(spec: EpisodeSpec, gateway: RecordingGateway, cfg: PlayConfig, *, keep_records: Path | None = None) -> Episode:
    """`keep_records`: a folder to keep the harness's own files in (transcript, pictures, simulator log)."""
    check_sam3(cfg.sam3_url)
    root = Path(tempfile.mkdtemp(prefix="rua-episode-"))
    try:
        session = (GripperOnlySession if cfg.gripper_only else StudySession)(spec, SimInstall.find())
        run = play_session(session, gateway, cfg, root)
        episode = to_episode(spec.id, run.rec.dir, gateway)
        if not session.perception:
            raise InfrastructureError(f"SAM 3 was not usable: {session.errors}")
    finally:
        if keep_records is not None:
            shutil.copytree(root, keep_records, dirs_exist_ok=True)
        shutil.rmtree(root, ignore_errors=True)
    check_sam3(cfg.sam3_url)  # it may have died part-way, which looks like failing scripts
    episode.meta["spec"] = spec.to_dict()
    return episode


def play_session(session, gateway: RecordingGateway, cfg: PlayConfig, root: Path) -> RecordedEpisode:
    os.environ.setdefault("OPENAI_API_KEY", "unused")  # the harness builds its own client before we replace it
    run = RecordedEpisode(session, harness_settings(cfg, gateway), root, gateway)
    run.run()
    return run


def harness_settings(cfg: PlayConfig, gateway: RecordingGateway) -> runtime.Settings:
    """Fast-RUA's published LIBERO evaluation settings (examples/eval/eval_libero.sh)."""
    return runtime.Settings(
        api_key_file="", model=gateway.renderer.model, reasoning_effort="", stream=False, responses=False,
        max_tokens=gateway.sampling.max_new_tokens, max_turns=cfg.max_turns, budget_s=cfg.budget_s,
        images_max=cfg.images_max, images_low=cfg.images_low, sam3_url=cfg.sam3_url, depth=True)


def check_sam3(url: str) -> None:
    try:
        ok = httpx.get(f"{url}/health", timeout=30, trust_env=False).json().get("ok")
    except (httpx.HTTPError, ValueError) as exc:
        raise InfrastructureError(f"SAM 3 at {url} does not answer: {exc}") from exc
    if not ok:
        raise InfrastructureError(f"SAM 3 at {url} is not healthy")


def to_episode(episode_id: str, records: Path, gateway: RecordingGateway) -> Episode:
    result = json.loads((records / "result.json").read_text())
    failure = (result.get("verdict") or {}).get("failure")
    if failure:
        raise InfrastructureError(f"the simulator failed: {failure}")
    if result["end"] == "error" or (result["end"] == "gateway_error" and not gateway.prompt_refused):
        log = records / "server.log"
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:]) if log.exists() else ""
        raise InfrastructureError(f"the episode broke off ({result['end']}): {result['errors']}\n{tail}")
    attach_errors(gateway.turns, records / "cells.jsonl")
    return Episode(episode_id, gateway.turns, gateway.images, {
        "instruction": result.get("instruction"), "success": result["success"],
        "end": "prompt_too_long" if gateway.prompt_refused else "gave_up" if gateway.gave_up else result["end"],
        "steps": result["step"], "seconds": result["seconds"], "open_s": result["open_s"],
        "robot_calls": result["robot_calls"], "sampling": gateway.settings()})


def attach_errors(turns: list[Turn], cells: Path) -> None:
    """Mark the turns whose script raised. A script stopped by the end of the episode did not fail."""
    if not cells.exists():
        return
    for line in cells.read_text().splitlines():
        cell = json.loads(line)
        if cell["error"] and not cell["stopped"]:
            turn = turns[cell["turn"] - 1]
            turn.error = turn.error or cell["error"]

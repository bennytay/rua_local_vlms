"""The whole path in real LIBERO, with a script for the model and a stand-in for SAM 3.

Skipped unless infra/setup_sim.sh has run (or RUA_HARNESS_ROOT, RUA_LIBERO_PYTHON and RUA_LIBERO_ENV
point at an install). About a minute on one CPU core.
"""

import os
import subprocess
import threading
from dataclasses import replace
from pathlib import Path

import pytest

try:
    from rua_vlm.robot.harness import HARNESS, SimInstall

    SimInstall.find()
except (ImportError, FileNotFoundError) as exc:
    pytest.skip(str(exc), allow_module_level=True)

from rua_vlm.checks import check_episode
from rua_vlm.config import load_config
from rua_vlm.data.samples import read_samples, sft_samples, write_samples
from rua_vlm.episodes import read_episodes
from rua_vlm.robot.fake_sam3 import make_server
from rua_vlm.rollout import Player, run_many
from rua_vlm.tasks import TRAIN_SEED_BASE, EpisodeSpec

SCRIPT = Path(__file__).parent / "scripts" / "red_bowl_next_to_ramekin.py"


@pytest.fixture(scope="module")
def cfg():
    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tiny = Path(__file__).parent / "fixtures" / "tiny_qwen"
    yield load_config(None, [f"play.sam3_url=http://127.0.0.1:{server.server_address[1]}", f"model.teacher={tiny}"])
    server.shutdown()


def test_a_scripted_robot_puts_a_red_bowl_on_the_plate_and_becomes_training_data(cfg, tmp_path):
    spec = EpisodeSpec(task=1, seed=TRAIN_SEED_BASE, colour="red")
    counts = run_many(Player(f"script:{SCRIPT}", cfg.model.teacher, cfg.play), [spec], str(tmp_path / "runs"), workers=1)
    assert counts["succeeded"] == 1
    (episode,) = read_episodes(tmp_path / "runs")
    assert "red bowl" in episode.meta["instruction"] and 0 < episode.meta["steps"] < 220
    assert write_samples(sft_samples(episode), str(tmp_path / "samples")) == 1  # the whole run
    (sample,) = read_samples(str(tmp_path / "samples"))
    assert len(sample.earlier) == 2 and "akita red bowl next to the ramekin" in sample.prompt and len(sample.images) >= 2


def test_the_same_script_works_with_only_the_gripper_camera(cfg, tmp_path):
    spec = EpisodeSpec(task=1, seed=TRAIN_SEED_BASE, colour="red")
    play = replace(cfg.play, gripper_only=True)
    counts = run_many(Player(f"script:{SCRIPT}", cfg.model.teacher, play), [spec], str(tmp_path / "runs"), workers=1)
    assert counts["succeeded"] == 1
    (episode,) = read_episodes(tmp_path / "runs")
    assert 0 < episode.meta["steps"] < 220  # going to look isn't counted


def test_the_live_check_passes(cfg):
    ok, detail = check_episode(cfg)
    assert ok, detail


@pytest.mark.parametrize("task", [4, 7, 9])  # a bowl starts in the cabinet's drawer, on the stove, on the cabinet
def test_training_layouts_look_like_the_stored_ones(task):
    """Up to 2026-12-23 the bowls on fixtures landed up to 70 cm off, and the 27B failed those tasks."""
    sim = SimInstall.find()
    run = f'. "{sim.env_file}"; exec "{sim.python}" "{SCRIPT.parent / "layouts.py"}" {task}'
    path = f"{HARNESS / 'src'}:{Path(__file__).parents[1]}"
    out = subprocess.run(["bash", "-c", run], capture_output=True, text=True, timeout=300,
                         env={**os.environ, "PYTHONPATH": path})
    lines = [x for x in out.stdout.splitlines() if x.startswith("outside")]
    assert lines and float(lines[0].split()[2]) < 0.03, lines or out.stderr[-2000:]

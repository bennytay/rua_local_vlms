"""The SO-101's control software, without the arm.

The servo driver talks to an imitation of the servos on a pseudo-terminal. The rest runs on the simulated
arm and is skipped without MuJoCo, the arm's model (infra/setup_so101_sim.sh) or Fast-RUA's harness.
"""

import json
import math
import os
import sys
import threading
import tty
from pathlib import Path

import numpy as np
import pytest

from rua_vlm.robot.so101 import model
from rua_vlm.robot.so101.servos import GOAL, IDS, MOTORS, PRESENT, TORQUE_ON, JointMap, ServoError, Servos

HERE = Path(__file__).parent


class FakeServos(threading.Thread):
    """Six STS3215s on one wire: enough of their protocol to be read and written, and to follow at once."""

    def __init__(self, homing: int = -300, low: int = 800, high: int = 3300):
        super().__init__(daemon=True)
        self.fd, slave = os.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self.memory = {i: bytearray(128) for i in IDS}
        for m in self.memory.values():
            self._put(m, 9, low)
            self._put(m, 11, high)
            self._put(m, 31, abs(homing) | (1 << 11 if homing < 0 else 0))
            self._put(m, PRESENT[0], 2050)
            m[62], m[63] = 74, 31

    @staticmethod
    def _put(memory: bytearray, at: int, value: int) -> None:
        memory[at:at + 2] = value.to_bytes(2, "little")

    def _write(self, i: int, at: int, data: bytes) -> None:
        m = self.memory[i]
        m[at:at + len(data)] = data
        if m[TORQUE_ON[0]]:
            m[PRESENT[0]:PRESENT[0] + 2] = m[GOAL[0]:GOAL[0] + 2]

    def _answer(self, i: int, data: bytes = b"") -> None:
        body = bytes([i, len(data) + 2, 0]) + data
        os.write(self.fd, b"\xff\xff" + body + bytes([~sum(body) & 0xFF]))

    def run(self) -> None:
        waiting = b""
        while True:
            try:
                waiting += os.read(self.fd, 256)
            except OSError:
                return
            while len(waiting) >= 4 and len(waiting) >= 4 + waiting[3]:
                i, size = waiting[2], waiting[3]
                kind, rest, waiting = waiting[4], waiting[5:3 + size], waiting[4 + size:]
                if kind == 2:
                    self._answer(i, bytes(self.memory[i][rest[0]:rest[0] + rest[1]]))
                elif kind == 3:
                    self._write(i, rest[0], rest[1:])
                    self._answer(i)
                elif kind == 0x82:
                    for k in rest[2:]:
                        self._answer(k, bytes(self.memory[k][rest[0]:rest[0] + rest[1]]))
                elif kind == 0x83:
                    at, each = rest[0], rest[1] + 1
                    for k in range(2, len(rest), each):
                        self._write(rest[k], at, rest[k + 1:k + each])


def calibration_file(folder: Path, homing: int = -300) -> Path:
    path = folder / "arm.json"
    path.write_text(json.dumps({m: {"id": i, "drive_mode": 0, "homing_offset": homing, "range_min": 800, "range_max": 3300}
                                for m, i in zip(MOTORS, IDS)}))
    return path


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS gives a pseudo-terminal no 1 Mbaud")
def test_the_servos_are_read_and_driven_over_their_cable(tmp_path):
    pytest.importorskip("scservo_sdk")
    fake = FakeServos()
    fake.start()
    servos = Servos(fake.port, JointMap.load(calibration_file(tmp_path)))
    reading = servos.read()
    assert np.allclose(reading.joints[:5], 0) and (reading.volts, reading.hottest) == (7.4, 31)
    servos.power(True)
    assert np.allclose(servos.read().joints[:5], 0)  # switching on moves nothing
    wanted = np.radians([20, -40, 10, 60, -90, 30])
    servos.write(wanted)
    for _ in range(20):
        now = servos.read().joints
    assert np.abs(now - wanted).max() < math.radians(0.1)
    servos.close()


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS gives a pseudo-terminal no 1 Mbaud")
def test_another_arms_calibration_is_refused(tmp_path):
    pytest.importorskip("scservo_sdk")
    fake = FakeServos()
    fake.start()
    with pytest.raises(ServoError, match="another arm"):
        Servos(fake.port, JointMap.load(calibration_file(tmp_path, homing=120)))


def test_joints_found_for_a_pose_put_the_grasp_point_there():
    for x, y, yaw in ((0.2, 0.1, 0.0), (0.28, -0.05, 0.8), (0.25, 0.0, math.pi / 2)):
        pose = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        pose[:3, :3] = np.array([[0, -s, c], [0, c, s], [-1, 0, 0]])  # straight down, the jaws closing along y at yaw 0
        pose[:3, 3] = (x, y, 0.03)
        for gap in (0.0, 0.08):
            reach = model.inverse(pose, gap)
            assert reach.ok and reach.lean < 1e-6
            assert np.linalg.norm(model.tool(reach.q, gap)[:3, 3] - pose[:3, 3]) < 1e-3
    pose[:3, 3] = (0.6, 0, 0.03)
    assert not model.inverse(pose, 0.0).ok


@pytest.fixture(scope="module")
def sim():
    try:
        from rua_vlm.robot.so101 import session, sim  # noqa: F401
    except ImportError as exc:
        pytest.skip(str(exc))
    if not sim.ARM_XML.exists():
        pytest.skip("no arm model: run infra/setup_so101_sim.sh")
    return sim


def test_the_instruction_names_the_things():
    pytest.importorskip("rua_vlm.robot.so101.session", exc_type=ImportError)
    from rua_vlm.config import So101Config
    from rua_vlm.robot.so101.session import full_name, shapes

    task = "Pick up the black bowl next to the ramekin and place it on the plate"
    assert [full_name(s, task) for s in shapes(So101Config())] == ["black bowl", "plate"]


class UnsureSam:
    """Scores as the real SAM 3 gave them on the simulated table: it knows "black bowl" (here red), but by the
    plain words takes either thing for the other, and the bowl in the hand for the plate it hides."""

    def encode(self, rgb):
        return rgb

    def by_prompt(self, rgb, *prompt):
        from rua_vlm.robot.fake_sam3 import Engine

        return Engine().by_prompt(rgb, *prompt)

    def by_text(self, rgb, text, _most, least):
        from rua_vlm.robot.fake_sam3 import by_text

        bowls, plates = by_text(rgb, "red bowl")[:1], by_text(rgb, "plate")[:1]
        scores = {"red bowl": ((bowls, 0.91), (plates, 0.05)), "bowl": ((bowls, 0.20), (plates, 0.22)),
                  "plate": ((plates, 0.69), (bowls, 0.56 if plates else 0.10))}
        found = [(mask, score) for masks, score in scores[text] for mask in masks if score >= least]
        return sorted(found, key=lambda f: -f[1])


@pytest.mark.parametrize("script", ["so101_red_bowl.py", "so101_middle.py"])
def test_an_arm_calibrated_with_the_board_puts_the_bowl_on_the_plate(sim, tmp_path, script):
    """The camera is mounted 5 degrees and 6 mm off, the joints' zeros 2 degrees and the gears have play. One script
    aims at the bowl's empty middle, which works with `aim_help`."""
    from rua_vlm.config import load_config
    from rua_vlm.generate import make_generator
    from rua_vlm.robot.sam3_http import Server
    from rua_vlm.robot.so101.cli import calibrate_simulated, play_once

    off = {"mount_off_deg": 5.0, "mount_off_m": 0.006, "zero_off_deg": 2.0, "slack_deg": 0.15, "seed": 1}
    sam = Server(UnsureSam)
    threading.Thread(target=sam.serve_forever, daemon=True).start()
    cfg = load_config(None, [f"play.sam3_url=http://127.0.0.1:{sam.server_address[1]}",
                             f"model.teacher={HERE / 'fixtures' / 'tiny_qwen'}", f"so101.output={tmp_path / 'runs'}",
                             f"so101.calibration={tmp_path / 'calibration.json'}",
                             f"so101.aim_help={str(script == 'so101_middle.py').lower()}"])
    found = calibrate_simulated(cfg.so101, off)
    assert found.good
    world = sim.World({"bowl": (sim.RED_BOWL, 0.25, -0.09), "plate": (sim.PLATE, 0.23, 0.08)}, **off)
    episode = play_once(cfg, sim.SimServos(world), sim.SimCamera(world), make_generator(f"script:{HERE / 'scripts' / script}"),
                        "pick up the red bowl and place it on the plate")
    sam.shutdown()
    bowl, plate = world.where("bowl"), world.where("plate")
    assert np.linalg.norm((bowl - plate)[:2]) < 0.03 and 0.003 < bowl[2] < 0.02
    assert episode.success and 0 < episode.meta["steps"] < 220


def test_the_plate_does_instead_of_a_sheet(sim):
    """A 720p camera with another lens than its maker says, and a table below the arm's foot."""
    from rua_vlm.robot.fake_sam3 import by_text
    from rua_vlm.robot.so101 import plate
    from rua_vlm.robot.so101.camera import Eye, Lens

    size, table = (1280, 720), -0.02
    usual = Eye.nominal(size)
    eye = Eye(Lens(usual.lens.k * [[1.2, 1, 1.02], [1, 1.2, 0.97], [1, 1, 1]], usual.lens.d, size), usual.in_hand)
    world = sim.World({"plate": (sim.PLATE, 0.24, 0.0)}, table_z=table, eye=eye, mount_off_deg=4.0, mount_off_m=0.005,
                      zero_off_deg=2.0, slack_deg=0.15, seed=1)
    servos, random, touches = sim.SimServos(world), np.random.default_rng(1), []
    jaw = model.jaw_of(0.0)
    for x, y in ((0.24, 0.0), (0.28, 0.08), (0.2, -0.08)):
        down = np.eye(4)
        down[:3, :3], down[:3, 3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (x, y, table + 0.0059)
        touches.append((model.inverse(down, 0.0).q - world.zero[:5], jaw))
    collector = plate.PlateCollector(servos, sim.SimCamera(world), lambda raw: by_text(raw, "plate"), sim.PLATE.rim,
                                     table + sim.PLATE.height, usual, say=lambda _: None)
    for _ in range(3000):
        q = np.radians(random.uniform([-25, -80, -20, 30, -150], [25, 10, 70, 95, 155]))
        view = eye.pose(model.hand(q))
        to = np.array([0.24, 0.0, table]) - view[:3, 3]
        if (not model.within_limits(q) or model.clearance(q) < 0 or model.tool(q, 0.0)[2, 3] < 0.05
                or to @ view[:3, 2] < math.cos(math.radians(30)) * np.linalg.norm(to)):
            continue
        world.place(np.append(q, 0.2))
        for _ in range(2):
            world.data.time += 1.0
            collector.poll()
        if len(collector.shots) == plate.SHOTS:
            break
    found = plate.calibrate_on_plate(collector.shots, touches, sim.PLATE.rim, sim.PLATE.height, usual)
    look = np.radians([0, -59, 30, 90, -90])
    true, ours = world.eye.pose(model.hand(look + world.zero[:5])), found.eye.pose(model.hand(look + found.zero))
    for at in ((0.2, -0.1, table), (0.28, 0.0, table), (0.2, 0.1, table)):
        pixel = world.eye.lens.pixels(((np.array(at) - true[:3, 3]) @ true[:3, :3])[None])
        ray = ours[:3, :3] @ found.eye.lens.rays(pixel)[0]
        hit = ours[:3, 3] + ray * (found.table_z - ours[2, 3]) / ray[2]
        assert np.linalg.norm(hit - at) < 0.012  # with the joints' zeros in it, which the arm's motions cancel
    assert found.good and abs(found.table_z - table) < 0.008

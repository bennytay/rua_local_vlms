"""`rua so101 ...`: set the arm up, check it, and let a model play it.

Everything that moves the arm asks first, ends by laying it down where it lay, and on any trouble holds it
still until someone supports it: with its motors off the arm falls.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import math
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ...config import So101Config, StudyConfig
from . import model
from .arm import Arm, Limits
from .calibrate import MIN_SHOTS, SQUARE_MM, Calibration, Collector, calibrate, find_board, print_board
from .look import Area, best_look
from .servos import JointMap, Servos, find_calibration, find_port

log = logging.getLogger(__name__)
SHOTS = 24
WAY = """Keep clear of the arm, and take everything out from under it as it lies folded. Keep a hand near its
power plug: pulling that is the emergency stop, and the arm then falls. Ctrl-C stops it and holds it still."""


def _area(cfg: So101Config, table_z: float) -> Area:
    return Area(tuple(cfg.work_x), tuple(cfg.work_y), table_z)


def connect(cfg: So101Config) -> Servos:
    return Servos(cfg.port or find_port(), JointMap.load(cfg.joint_calibration or find_calibration()))


def _camera(cfg: So101Config):
    from .camera import UsbCamera

    return UsbCamera(cfg.camera)


def with_look(cal: Calibration, cfg: So101Config) -> Calibration:
    """The same with a pose to look from, found once (a few seconds) and saved."""
    if cal.look:
        return cal
    joints, shown = best_look(cal.eye, _area(cfg, cal.table_z))
    cal = replace(cal, look=[float(v) for v in joints], shown=shown)
    cal.save(cfg.calibration)
    return cal


def make_arm(servos, cfg: So101Config, cal: Calibration) -> Arm:
    return Arm(servos, Limits(speed=cfg.speed, table_z=cal.table_z), cal.eye.in_hand[:3, 3], cal.zero)


@contextlib.contextmanager
def moving(arm: Arm, *, ask: bool = True) -> Iterator[None]:
    """The arm may move inside; afterwards it lies where it lay, its motors off."""
    if ask:
        input(f"{WAY}\nPress Enter to let the arm move. ")
    try:
        yield
        if arm.powered:
            arm.park()
    except BaseException as exc:
        if arm.powered:
            with contextlib.suppress(Exception):
                arm.hold()
            print(f"\nThe arm stopped and holds still: {exc or type(exc).__name__}")
            if ask:
                input("Support the arm with your hand, then press Enter to switch its motors off. ")
                arm.power_off()
        raise


# --- commands --------------------------------------------------------------------------------------

def cameras(cfg: So101Config) -> None:
    folder = Path(cfg.calibration).parent
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(5):
        capture = cv2.VideoCapture(index)
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        for _ in range(20 if ok else 0):  # the first pictures are dark
            ok, frame = capture.read()
        capture.release()
        if ok:
            cv2.imwrite(str(folder / f"camera_{index}.jpg"), frame)
            print(f"camera {index}: {folder / f'camera_{index}.jpg'}")
    print("Set so101.camera to the number of the picture taken from the gripper.")


def make_board(cfg: So101Config) -> None:
    path = Path(cfg.calibration).parent / "board.pdf"
    print_board(path)
    print(f"{path}: print it on A4 at 100 %, measure a black square (it should be {SQUARE_MM:.0f} mm), and tape the "
          "sheet flat to the table about 25 cm in front of the arm.")


def run_calibration(cfg: So101Config, square_mm: float) -> None:
    servos, camera = connect(cfg), None
    try:
        camera = _camera(cfg)
        input("Support the arm: its motors are switched off now. Press Enter. ")
        servos.power(False)
        print(f"Hold the hand over the sheet so that the camera sees most of it, and keep still for a second. Then "
              f"move somewhere else: higher, lower, left, right, tipped, and with the wrist turned every way. "
              f"{SHOTS} pictures. Ctrl-C ends early once there are {MIN_SHOTS}.")
        collector = Collector(servos, camera, square_mm / 1000)
        try:
            while len(collector.shots) < SHOTS:
                collector.poll()
                time.sleep(0.02)
        except KeyboardInterrupt:
            if len(collector.shots) < MIN_SHOTS:
                raise
    finally:
        servos.close()
        if camera is not None:
            camera.close()
    found = calibrate(collector.shots)
    found.save(cfg.calibration)
    print(f"Something the camera sees on the table is placed within {found.off_mm:.1f} mm (typically; "
          f"{found.off_mm_95:.1f} mm for 19 in 20). Table {1000 * found.table_z:+.0f} mm from the arm's base. "
          f"Joint zeros off by {', '.join(f'{v:+.1f}' for v in np.degrees(found.zero[1:4]))} degrees.")
    if not found.good:
        print("That is more than the bowl allows. Check that the sheet is flat, the square's size right and the "
              "camera's screws tight, and do it again with more varied poses.")
    found = with_look(found, cfg)
    print(f"From where it looks, the camera sees {found.shown:.0%} of the work area. Saved to {cfg.calibration}.")


def check(cfg: So101Config, square_mm: float) -> None:
    """Moves: to the start pose, to look, and to three corners of the sheet that it points at."""
    cal = with_look(Calibration.load(cfg.calibration), cfg)
    servos, camera = connect(cfg), None
    try:
        camera = _camera(cfg)
        point_at_board(make_arm(servos, cfg, cal), camera, cal, cfg, square_mm / 1000)
    finally:
        servos.close()
        if camera is not None:
            camera.close()


def point_at_board(arm: Arm, camera, cal: Calibration, cfg: So101Config, square: float, *, ask: bool = True) -> list[np.ndarray]:
    """The three points on the table it pointed at."""
    from .server import So101Server

    server = So101Server(arm, camera, cal, _area(cfg, cal.table_z), model_table_z=cal.table_z)
    pointed = []
    with moving(arm, ask=ask):
        server.op_open("", 0)
        arm.follow(arm.swing(np.append(cal.look, 0.0)))
        arm.servos.sleep(0.5)
        camera_at, raw = cal.eye.pose(arm.hand()), camera.read()
        picture = Path(cfg.calibration).parent / "look.jpg"
        cv2.imwrite(str(picture), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
        print(f"What it sees from its look pose: {picture}")
        found = find_board(raw, square)
        if found is None:
            print("The sheet isn't in sight, so there is nothing to point at.")
            return pointed
        pixels, corners = found
        for k in {int(np.argmin(corners.sum(axis=1))), int(np.argmax(corners.sum(axis=1))), int(np.argmax(corners[:, 0] - corners[:, 1]))}:
            ray = camera_at[:3, :3] @ cal.eye.lens.rays(pixels[k:k + 1])[0]
            at = camera_at[:3, 3] + ray * (cal.table_z - camera_at[2, 3]) / ray[2]
            pose = server.home_pose()
            pose[:3, 3] = at + [0, 0, 0.05]
            arm.goto(pose, 0.0)
            pose[2, 3] = cal.table_z + model.TIP_BELOW + 0.005
            arm.goto(pose, 0.0)
            pointed.append(at)
            if ask:
                input("The closed fingertips should be just above a corner where black squares meet. How far off is it? "
                      "(More than 5 mm: calibrate again.) Enter for the next. ")
            pose[2, 3] += 0.05
            arm.goto(pose, 0.0)
        server.op_home()
    return pointed


def play_once(cfg: StudyConfig, servos, camera, generator, instruction: str, *, ask: bool = False):
    """One attempt by a model (rua_vlm.generate.make_generator). Returns the episode."""
    from ...generate import Sampling
    from ...render import PromptRenderer
    from ..gateway import RecordingGateway
    from ..gripper_only import LIBERO_TABLE_Z
    from .server import So101Server
    from .session import GIVE_UP_AFTER, play

    so101 = cfg.so101
    cal = with_look(Calibration.load(so101.calibration), so101)
    sampling = Sampling(temperature=cfg.play.temperature, top_p=cfg.play.top_p, max_new_tokens=cfg.play.max_new_tokens,
                        seed=1000 * cfg.seed)  # each turn adds its number
    gateway = RecordingGateway(generator, PromptRenderer(cfg.model.teacher), sampling, GIVE_UP_AFTER)
    arm = make_arm(servos, so101, cal)
    server = So101Server(arm, camera, cal, _area(so101, cal.table_z), model_table_z=LIBERO_TABLE_Z, shift_x=so101.shift_x)
    folder = Path(so101.output) / time.strftime("%Y%m%d-%H%M%S")
    with moving(arm, ask=ask):
        episode = play(server, gateway, cfg.play, so101, instruction, folder)
        print(json.dumps({"solved": episode.success, "end": episode.meta["end"], "turns": len(episode.turns),
                          "steps": episode.meta["steps"], "seconds": episode.meta["seconds"], "records": str(folder)}), flush=True)
    return episode


def calibrate_simulated(cfg: So101Config, off: dict) -> Calibration:
    """`run_calibration` on the simulated arm, someone's hand moving it about at random."""
    from . import sim

    world = sim.World(board=(0.24, 0.0, math.pi / 2), **off)
    servos, random = sim.SimServos(world), np.random.default_rng(0)
    collector = Collector(servos, sim.SimCamera(world), SQUARE_MM / 1000, say=log.info)
    for _ in range(1000):
        q = np.radians(random.uniform([-25, -80, -20, 30, -150], [25, 10, 70, 95, 155]))
        view = world.eye.pose(model.hand(q))
        to = np.array([0.24, 0.0, 0.0]) - view[:3, 3]
        if (not model.within_limits(q) or model.clearance(q) < 0 or model.tool(q, 0.0)[2, 3] < 0.03
                or to @ view[:3, 2] < math.cos(math.radians(35)) * np.linalg.norm(to)):
            continue
        world.place(np.append(q, 0.2))
        for _ in range(2):
            world.data.time += 1.0
            collector.poll()
        if len(collector.shots) == SHOTS:
            break
    found = calibrate(collector.shots)
    found.save(cfg.calibration)
    return found


def random_layouts(seed: int) -> Iterator[tuple[tuple[float, float], tuple[float, float]]]:
    """Places for the bowl and the plate that the arm reaches and that leave room between them, always the same."""
    random = np.random.default_rng(seed)
    while True:
        bowl, plate = random.uniform([0.19, -0.12], [0.29, 0.12], (2, 2))
        if all(0.19 < math.hypot(*at) < 0.29 for at in (bowl, plate)) and math.dist(bowl, plate) > 0.15:
            yield tuple(bowl), tuple(plate)


def play_simulated(cfg: StudyConfig, model_spec: str, instruction: str, attempts: int = 1) -> None:
    """The first attempt has the bowl on the right and the plate on the left, the others have them anywhere."""
    from ...generate import make_generator
    from . import sim

    off = {"mount_off_deg": 3.0, "mount_off_m": 0.004, "zero_off_deg": 1.5, "slack_deg": 0.15}
    so101 = replace(cfg.so101, calibration="data/so101/simulated.json")
    calibrate_simulated(so101, off)
    colour = sim.RED_BOWL if "red" in instruction else sim.BOWL
    generator, solved = make_generator(model_spec), 0
    layouts = itertools.chain([((0.25, -0.09), (0.23, 0.08))], random_layouts(0))
    for k, (bowl, plate) in enumerate(itertools.islice(layouts, attempts)):
        print(f"Attempt {k + 1} of {attempts}: bowl at ({bowl[0]:.3f}, {bowl[1]:.3f}), plate at ({plate[0]:.3f}, {plate[1]:.3f})", flush=True)
        world = sim.World({"bowl": (colour, *bowl), "plate": (sim.PLATE, *plate)}, **off)
        camera = sim.SimCamera(world)
        episode = play_once(replace(cfg, so101=so101, seed=cfg.seed + k), sim.SimServos(world), camera, generator, instruction)
        camera.close()
        solved += episode.success
        apart = math.dist(world.where("bowl")[:2], world.where("plate")[:2])
        print(f"The bowl stands {100 * apart:.1f} cm from the plate's middle. Solved so far: {solved} of {k + 1}", flush=True)


def play_real(cfg: StudyConfig, model_spec: str, instruction: str) -> None:
    from ...generate import make_generator

    servos, camera = connect(cfg.so101), None
    try:
        camera = _camera(cfg.so101)
        play_once(cfg, servos, camera, make_generator(model_spec), instruction, ask=True)
    finally:
        servos.close()
        if camera is not None:
            camera.close()

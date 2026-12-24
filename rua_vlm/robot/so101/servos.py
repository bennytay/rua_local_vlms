"""The arm's six Feetech STS3215 servos on their USB adapter: read the joints, set their goals.

Angles come from LeRobot's calibration of the arm (`lerobot-calibrate --robot.type=so101_follower ...`): its
zero, the middle of each joint's range, is the zero of `model`. Nothing is written to the servos'
permanent memory.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
IDS = (1, 2, 3, 4, 5, 6)
BAUD = 1_000_000
TICK = 2 * math.pi / 4095  # LeRobot's degrees per tick, in radians
JAW_CLOSED, JAW_OPEN = math.radians(-10.0), math.radians(100.0)  # the ends of the jaw's travel in the model

# register: address, bytes (STS3215's table)
MIN_LIMIT, MAX_LIMIT, HOMING = (9, 2), (11, 2), (31, 2)
TORQUE_ON, ACCELERATION, GOAL, TORQUE_LIMIT, PRESENT = (40, 1), (41, 1), (42, 2), (48, 2), (56, 2)
OVERLOAD, LOCK = (36, 1), (55, 1)
STATE_BYTES = 8  # position, speed, load (2 each), voltage, temperature, from PRESENT on


class ServoError(RuntimeError):
    pass


@dataclass(frozen=True)
class Reading:
    joints: np.ndarray  # rad, in MOTORS order
    volts: float = 12.0
    hottest: float = 25.0  # deg C


@dataclass(frozen=True)
class JointMap:
    """Between servo ticks and the model's angles, from LeRobot's calibration file."""

    middle: np.ndarray
    low: np.ndarray
    high: np.ndarray
    homing: np.ndarray
    zero: np.ndarray = field(default_factory=lambda: np.zeros(6))  # rad, added to what the file makes of the ticks

    @classmethod
    def load(cls, path: str | Path, roll_zero_deg: float = 0.0) -> JointMap:
        data = json.loads(Path(path).read_text())
        missing = [m for m in MOTORS if m not in data]
        if missing:
            raise ServoError(f"{path} is not an SO-101 calibration: no {', '.join(missing)}")
        low, high, homing = (np.array([float(data[m][key]) for m in MOTORS]) for key in ("range_min", "range_max", "homing_offset"))
        return cls((low + high) / 2, low, high, homing, np.radians([0, 0, 0, 0, roll_zero_deg, 0]))

    def angles(self, ticks: np.ndarray) -> np.ndarray:
        out = (ticks - self.middle) * TICK + self.zero
        out[5] = JAW_CLOSED + (ticks[5] - self.low[5]) / (self.high[5] - self.low[5]) * (JAW_OPEN - JAW_CLOSED)
        return out

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        """The least and greatest angles."""
        return self.angles(self.low), self.angles(self.high)

    def ticks(self, angles: np.ndarray) -> np.ndarray:
        out = (np.asarray(angles, float) - self.zero) / TICK + self.middle
        out[5] = self.low[5] + (angles[5] - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED) * (self.high[5] - self.low[5])
        return np.clip(np.rint(out), self.low, self.high).astype(int)


def signed(value: int, bit: int) -> int:
    """The servos write negative numbers as a sign bit and a size."""
    return -(value & ~(1 << bit)) if value >> bit & 1 else value


def find_calibration() -> Path:
    """The one follower calibration LeRobot saved on this computer."""
    hf = Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser()
    root = Path(os.environ.get("HF_LEROBOT_CALIBRATION") or hf / "lerobot" / "calibration").expanduser() / "robots"
    found = sorted(p for folder in ("so_follower", "so101_follower") for p in (root / folder).glob("*.json"))
    if len(found) != 1:
        what = "no SO-101 follower calibration" if not found else "several: " + ", ".join(map(str, found))
        raise ServoError(f"{what} under {root}. Set so101.joint_calibration to the arm's file"
                         + ("" if found else ", or make one with `lerobot-calibrate --robot.type=so101_follower "
                                             "--robot.port=<port> --robot.id=<name>`"))
    return found[0]


def find_port() -> str:
    from serial.tools import list_ports

    ports = [p.device for p in list_ports.comports() if any(w in p.device for w in ("usbmodem", "usbserial", "ttyACM", "ttyUSB"))]
    if len(ports) != 1:
        raise ServoError(("no arm found on USB" if not ports else f"several USB serial ports: {', '.join(ports)}")
                         + ". Plug in the follower arm and its power, or set so101.port (`lerobot-find-port` tells which)")
    return ports[0]


class Servos:
    """What `arm.Arm` drives. `sim.SimServos` is the other one."""

    def __init__(self, port: str, joints: JointMap, grip_force: float = 0.4):
        import scservo_sdk as sdk

        self.sdk, self.map, self.grip_force = sdk, joints, min(grip_force, 0.5)
        self.port = sdk.PortHandler(port)
        # the package waits too briefly for USB adapters that answer late; LeRobot patches the same method
        self.port.setPacketTimeout = self._set_timeout
        self.packet = sdk.PacketHandler(0)
        try:
            opened = self.port.openPort() and self.port.setBaudRate(BAUD)
        except Exception as exc:  # noqa: BLE001 - serial raises many kinds
            raise ServoError(f"{port} does not open: {exc}") from exc
        if not opened:
            raise ServoError(f"{port} does not open")
        self._goal = sdk.GroupSyncWrite(self.port, self.packet, *GOAL)
        self._state = sdk.GroupSyncRead(self.port, self.packet, PRESENT[0], STATE_BYTES)
        for i in IDS:
            self._state.addParam(i)
        self._check_calibration()

    def _set_timeout(self, length: int) -> None:
        self.port.packet_start_time = self.port.getCurrentTime()
        self.port.packet_timeout = self.port.tx_time_per_byte * (length + 3) + 50

    def _get(self, motor: int, register: tuple[int, int]) -> int:
        read = self.packet.read1ByteTxRx if register[1] == 1 else self.packet.read2ByteTxRx
        for _ in range(3):
            value, result, _error = read(self.port, motor, register[0])
            if result == self.sdk.COMM_SUCCESS:
                return value
        raise ServoError(f"servo {motor} ({MOTORS[motor - 1]}) does not answer: check its cable and the arm's power")

    def _set(self, motor: int, register: tuple[int, int], value: int) -> None:
        write = self.packet.write1ByteTxRx if register[1] == 1 else self.packet.write2ByteTxRx
        for _ in range(3):
            result, _error = write(self.port, motor, register[0], value)
            if result == self.sdk.COMM_SUCCESS:
                return
        raise ServoError(f"servo {motor} ({MOTORS[motor - 1]}) does not take commands: check its cable and the arm's power")

    def _check_calibration(self) -> None:
        for k, i in enumerate(IDS):
            stored = (signed(self._get(i, HOMING), 11), self._get(i, MIN_LIMIT), self._get(i, MAX_LIMIT))
            wanted = (int(self.map.homing[k]), int(self.map.low[k]), int(self.map.high[k]))
            if stored != wanted:
                raise ServoError(f"servo {i} ({MOTORS[k]}) holds calibration {stored}, the file says {wanted}: this file "
                                 "is for another arm (the leader?) or an older calibration. Run lerobot-calibrate again")

    def read(self) -> Reading:
        for _ in range(5):  # packets get garbled now and then while the arm moves
            if self._state.txRxPacket() != self.sdk.COMM_SUCCESS:
                continue
            data = [self._state.data_dict[i] for i in IDS]  # getData() finds only the first field
            if all(len(d) == STATE_BYTES for d in data):
                ticks = np.array([signed(d[0] | d[1] << 8, 15) for d in data], float)
                return Reading(self.map.angles(ticks), min(d[6] for d in data) / 10, max(d[7] for d in data))
        raise ServoError("the servos stopped answering: check the USB cable and the arm's power")

    def write(self, joints: np.ndarray) -> None:
        self._goal.clearParam()
        for i, tick in zip(IDS, self.map.ticks(joints)):
            self._goal.addParam(i, [int(tick) & 0xFF, int(tick) >> 8 & 0xFF])
        if self._goal.txPacket() != self.sdk.COMM_SUCCESS:
            raise ServoError("the servos' USB adapter does not take commands: check its cable")

    def power(self, on: bool) -> None:
        """Switch the motors. On: they hold where they are, as the goal is set there first."""
        if on:
            self._set(6, TORQUE_LIMIT, int(1000 * self.grip_force))
            # After 2 s above this share of its force the servo falls back to a fifth of it and what it holds slips;
            # LeRobot sets it to a quarter. With the lock on, the servo forgets this when its power goes. It gets
            # warm meanwhile: `Arm.check_health` watches that.
            self._set(6, LOCK, 1)
            self._set(6, OVERLOAD, int(100 * self.grip_force) + 10)
            for i in IDS:
                self._set(i, ACCELERATION, 254)
            self.write(self.read().joints)
        for i in IDS:
            self._set(i, TORQUE_ON, int(on))

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))

    now = staticmethod(time.monotonic)

    def close(self) -> None:
        self.port.closePort()

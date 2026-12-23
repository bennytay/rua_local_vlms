"""A stand-in for the SAM 3 service, for tests and dry runs without its weights or a GPU.

    python -m rua_vlm.robot.fake_sam3 --port 18300

It speaks the harness service's protocol (services/sam3_server.py) but segments by colour: "<colour>
bowl" and "plate" by their pixels, a click by the patch of similar colour around it. Good enough to
play a scripted pick-and-place in LIBERO; never use it for results.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .sam3_http import Server

MIN_AREA = 150
HUES = {"red": (0, 10), "yellow": (22, 34), "green": (45, 80), "blue": (105, 130)}  # OpenCV hue, 0-179


def by_text(rgb: np.ndarray, text: str) -> list[np.ndarray]:
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    text = text.lower()
    colour = next((c for c in HUES if c in text), None)
    if colour:
        low, high = HUES[colour]
        pixels = (hue >= low) & (hue <= high) & (saturation > 150) & (value > 40)
    elif text == "bowl":  # a recoloured one: the black one is as dark as the robot
        pixels = (saturation > 150) & (value > 40) & np.any([(hue >= a) & (hue <= b) for a, b in HUES.values()], axis=0)
    elif "black" in text or "bowl" in text:
        pixels = value < 75
    elif "plate" in text:
        pixels = (saturation < 40) & (value > 170)
    else:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8))
    order = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [labels == i for i in order if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]


def by_point(rgb: np.ndarray, x: float, y: float) -> list[np.ndarray]:
    for name in ("bowl", "plate"):  # the patch can spread from one of these over the table
        for mask in by_text(rgb, name):
            if mask[int(y), int(x)]:
                return [mask]
    mask = np.zeros((rgb.shape[0] + 2, rgb.shape[1] + 2), np.uint8)
    cv2.floodFill(rgb.copy(), mask, (int(x), int(y)), 0, (12,) * 3, (12,) * 3, cv2.FLOODFILL_MASK_ONLY)
    return [mask[1:-1, 1:-1] > 0]


class Engine:
    def encode(self, rgb: np.ndarray) -> np.ndarray:
        return rgb

    def by_text(self, rgb: np.ndarray, text: str, *_limits) -> list[tuple[np.ndarray, float]]:
        return _scored(by_text(rgb, text))

    def by_prompt(self, rgb: np.ndarray, points, labels, box, _multimask) -> list[tuple[np.ndarray, float]]:
        x, y = points[0] if points else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return _scored(by_point(rgb, x, y))


def _scored(masks: list[np.ndarray]) -> list[tuple[np.ndarray, float]]:
    return [(m, round(0.95 - 0.05 * i, 2)) for i, m in enumerate(masks)]


def make_server(port: int = 0) -> Server:
    """Listens on `port`, or on a free one (`server_address[1]`)."""
    return Server(Engine, port)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18300)
    make_server(ap.parse_args().port).serve_forever()

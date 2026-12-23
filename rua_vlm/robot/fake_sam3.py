"""A stand-in for the SAM 3 service, for tests and dry runs without its weights or a GPU.

    python -m rua_vlm.robot.fake_sam3 --port 18300

It speaks the harness service's protocol (services/sam3_server.py) but segments by colour: "<colour>
bowl" and "plate" by their pixels, a click by the patch of similar colour around it. Good enough to
play a scripted pick-and-place in LIBERO; never use it for results.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image

from . import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.vision.sam3_client import image_id  # isort: skip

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
    mask = np.zeros((rgb.shape[0] + 2, rgb.shape[1] + 2), np.uint8)
    cv2.floodFill(rgb.copy(), mask, (int(x), int(y)), 0, (12,) * 3, (12,) * 3, cv2.FLOODFILL_MASK_ONLY)
    return [mask[1:-1, 1:-1] > 0]


def mask_json(mask: np.ndarray, score: float) -> dict:
    ys, xs = np.nonzero(mask)
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return {"score": score, "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area": int(mask.sum()), "png_b64": base64.b64encode(buf.getvalue()).decode()}


class Handler(BaseHTTPRequestHandler):
    images: dict[str, np.ndarray] = {}

    def do_GET(self) -> None:  # noqa: N802
        self._send(200, {"ok": True, "fake": True})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/image":
            rgb = np.frombuffer(base64.b64decode(body["rgb_b64"]), np.uint8).reshape(*body["shape"], 3)
            self.images[image_id(rgb)] = rgb
            return self._send(200, {"image_id": image_id(rgb)})
        rgb = self.images.get(body["image_id"])
        if rgb is None:
            return self._send(404, {"error": "unknown image"})
        if "text" in body:
            masks = by_text(rgb, body["text"])
        elif "points" in body:
            masks = by_point(rgb, *body["points"][0])
        else:
            x0, y0, x1, y1 = body["box"]
            masks = by_point(rgb, (x0 + x1) / 2, (y0 + y1) / 2)
        found = [mask_json(m, round(0.95 - 0.05 * i, 2)) for i, m in enumerate(masks[:body.get("max_masks", 8)])]
        return self._send(200, {"masks": found})

    def _send(self, status: int, data: dict) -> None:
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args) -> None:
        pass


def make_server(port: int = 0) -> ThreadingHTTPServer:
    """Listens on `port`, or on a free one (`server_address[1]`)."""
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18300)
    make_server(ap.parse_args().port).serve_forever()

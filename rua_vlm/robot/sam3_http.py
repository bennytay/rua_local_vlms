"""The harness's SAM 3 protocol (its services/sam3_server.py) for our own engines: the Mac's and the stand-in.

    POST /image    {"rgb_b64", "shape": [h, w]}, or "png_b64" or "jpeg_b64"  -> {"image_id"}
    POST /segment  {"image_id", "text"}, or "points" and "labels" and/or "box" -> {"masks": [...]}
    GET  /health   -> {"ok": true}

An engine has `encode(rgb)`, whose result is kept for later questions about that picture, and
`by_text(picture, text, max_masks, min_score)` and `by_prompt(picture, points, labels, box, multimask)`,
which return (mask, score) pairs, best first. It is built, and only ever called, on one thread: MLX's
arrays belong to the thread that made them, and the GPU does one thing at a time anyway.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from . import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.vision.sam3_client import image_id  # isort: skip

log = logging.getLogger(__name__)
MAX_SIDE = 4096


class Refused(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, make_engine: Callable, port: int = 0, keep: int = 32):
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="sam3")
        self.engine = self.worker.submit(make_engine).result()
        self.keep, self.pictures = keep, OrderedDict()  # id -> (height, width, encoded); the worker's
        super().__init__(("127.0.0.1", port), Handler)

    def image(self, body: dict) -> dict:
        rgb = _picture(body)
        key = image_id(rgb)
        if key not in self.pictures:
            self.pictures[key] = (*rgb.shape[:2], self.engine.encode(rgb))
            while len(self.pictures) > self.keep:
                self.pictures.popitem(last=False)
        return {"image_id": key, "h": rgb.shape[0], "w": rgb.shape[1]}

    def segment(self, body: dict) -> dict:
        key = body.get("image_id")
        if key not in self.pictures:
            raise Refused("unknown image", 404)  # these words make the client send it again
        self.pictures.move_to_end(key)
        h, w, picture = self.pictures[key]
        most, least = int(body.get("max_masks", 8)), float(body.get("min_score", 0.0))
        text, points, box = body.get("text"), body.get("points"), body.get("box")
        if text is not None:
            if points is not None or box is not None:
                raise Refused("give either text, or points and/or box - not both")
            if not text.strip():
                raise Refused("text must not be empty")
            found = self.engine.by_text(picture, text.strip(), most, least)
        else:
            labels = _check_points(points, body.get("labels"), box, h, w)
            many = body.get("multimask")
            if many is None:  # a lone click may mean a thing or a part of it: SAM's three guesses
                many = box is None and len(points) == 1
            found = self.engine.by_prompt(picture, points, labels, box and _clip(box, h, w), many)
        found = [(m, s) for m, s in found if s >= least][:most]
        return {"masks": [mask_json(m, s) for m, s in found if m.any()], "h": h, "w": w}


def _picture(body: dict) -> np.ndarray:
    if "rgb_b64" in body:
        h, w = body["shape"][:2]
        rgb = np.frombuffer(base64.b64decode(body["rgb_b64"]), np.uint8).reshape(h, w, 3)
    else:
        data = base64.b64decode(body.get("png_b64") or body["jpeg_b64"])
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    if not all(8 <= side <= MAX_SIDE for side in rgb.shape[:2]):
        raise Refused(f"picture sides must be 8 to {MAX_SIDE} pixels")
    return rgb


def _check_points(points, labels, box, h: int, w: int) -> list[int] | None:
    if points is None and box is None:
        raise Refused("give a prompt: text, points (with labels), or box")
    if box is not None and (len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]):
        raise Refused("box must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
    if box is not None and (box[2] < 0 or box[3] < 0 or box[0] >= w or box[1] >= h):
        raise Refused(f"box {box} does not overlap the {w}x{h} picture")
    if points is None:
        return None
    labels = labels or [1] * len(points)
    if not points or len(labels) != len(points) or any(v not in (0, 1) for v in labels):
        raise Refused("labels must be a list of 1 (on the object) or 0 (not on it), one per point")
    if box is None and 1 not in labels:
        raise Refused("at least one point must be positive (label 1) when there is no box")
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h):
            raise Refused(f"point ({x:g}, {y:g}) is outside the {w}x{h} picture; points are (x=column, y=row)")
    return labels


def _clip(box, h: int, w: int) -> list[float]:
    x0, y0, x1, y1 = box
    return [max(0.0, x0), max(0.0, y0), min(w - 1.0, x1), min(h - 1.0, y1)]


def mask_json(mask: np.ndarray, score: float) -> dict:
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")  # bool: a 1-bit PNG
    return {"score": round(float(score), 4), "box": [int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])],
            "area": int(mask.sum()), "png_b64": base64.b64encode(buf.getvalue()).decode()}


class Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"  # the client keeps its connection
    disable_nagle_algorithm = True

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": True, "engine": type(self.server.engine).__module__})
        else:
            self._send(404, {"error": f"no such endpoint: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        answer = {"/image": self.server.image, "/segment": self.server.segment}.get(self.path)
        if answer is None:
            return self._send(404, {"error": f"no such endpoint: {self.path}"})
        start, what = time.perf_counter(), ""
        try:
            body = json.loads(raw)
            what = body.get("text") or body.get("points") or body.get("box") or ""
            status, data = 200, self.server.worker.submit(answer, body).result()
        except Refused as exc:
            status, data = exc.status, {"error": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("bad request", exc_info=True)
            status, data = 400, {"error": f"bad request: {type(exc).__name__}: {exc}"}
        except Exception as exc:  # noqa: BLE001 - one failed picture must not end the service
            log.exception("request failed")
            status, data = 500, {"error": f"{type(exc).__name__}: {exc}"}
        scores = [m["score"] for m in data.get("masks", [])]
        log.info("%s %s %.1f s %s %s", status, self.path, time.perf_counter() - start, what, data.get("error") or scores)
        self._send(status, data)

    def _send(self, status: int, data: dict) -> None:
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args) -> None:
        pass

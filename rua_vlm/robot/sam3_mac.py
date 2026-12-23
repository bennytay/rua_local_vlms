"""SAM 3 on the Mac's GPU, for the harness (whose own service needs an NVIDIA one).

    python -m rua_vlm.robot.sam3_mac                     # port 18300, as configs/so101.yaml expects

The first start downloads facebook/sam3: ask for access on its Hugging Face page and run `hf auth login`.
A picture takes about 3 s on an M2 Air when first seen, then 1 to 1.5 s for each thing looked for.

mlx-vlm's SAM 3 finds things by name. Its parts for clicks and boxes are put together here, because in 0.8.6
its own `track_step` leaves out the fine detail, scales clicks wrongly and gives scores that aren't
probabilities. tests/test_mac.py checks both ways against transformers' SAM 3.
"""

from __future__ import annotations

import argparse
import logging
import math

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
from mlx_vlm.utils import get_model_path, load_model

from .sam3_http import Server

log = logging.getLogger(__name__)
Found = list[tuple[np.ndarray, float]]


class Picture:
    """What the slow part of SAM 3 made of a picture (10 MB), and the finer features while it is the latest."""

    def __init__(self, h: int, w: int, trunk: mx.array):
        self.h, self.w, self.trunk = h, w, trunk
        self.levels: dict[str, list[mx.array]] = {}


class Engine:
    def __init__(self, model, processor, dtype=mx.bfloat16):
        self.model, self.processor = model, processor
        self.size = processor.image_size
        self.texts: dict[str, tuple] = {}
        self.latest: Picture | None = None
        detector, tracker = model.detector_model, model.tracker_model
        # Half precision gives the same scores in half the memory. Clicks keep full precision: they are
        # few and small, and in bf16 a click would be rounded to the nearest 4 pixels.
        detector.set_dtype(dtype)
        # only what is used is ever read from disk: not SAM 3's video memory
        mx.eval(detector.parameters(), model.tracker_neck.parameters(), tracker.prompt_encoder.parameters(),
                tracker.mask_decoder.parameters(), tracker.shared_image_embedding.parameters(), tracker.no_memory_embedding)

    @classmethod
    def load(cls, weights: str = "facebook/sam3") -> Engine:
        path = get_model_path(weights)  # leaves out sam3.pt, the same weights again
        engine = cls(load_model(path, lazy=True), Sam3Processor.from_pretrained(str(path)))
        mx.set_cache_limit(1 << 30)  # MLX would hold on to freed memory the 2B needs
        blank = engine.encode(np.full((480, 640, 3), 128, np.uint8))  # the first pass is slow: get it over with
        engine.by_text(blank, "bowl", 1, 0.0)
        engine.by_prompt(blank, [[320, 240]], [1], None, True)
        return engine

    def encode(self, rgb: np.ndarray) -> Picture:
        pixels = mx.array(self.processor.preprocess_image(rgb)["pixel_values"])
        trunk = self.model.detector_model.vision_encoder.backbone(pixels)
        mx.eval(trunk)
        return Picture(*rgb.shape[:2], trunk)

    def _levels(self, picture: Picture, kind: str) -> list[mx.array]:
        """The picture's features at 4, 2 and 1 times the trunk's resolution."""
        if self.latest is not picture:
            if self.latest is not None:
                self.latest.levels.clear()  # 100 MB
            self.latest = picture
        if kind not in picture.levels:
            neck = self.model.detector_model.vision_encoder.neck if kind == "text" else self.model.tracker_neck
            picture.levels[kind] = neck(picture.trunk)[:3]
            mx.eval(picture.levels[kind])
        return picture.levels[kind]

    # by name

    def _text(self, text: str) -> tuple:
        if text not in self.texts:
            tokens = self.processor.preprocess_text(text)
            self.texts[text] = self.model.get_input_embeddings(mx.array(tokens["input_ids"]),
                                                               mx.array(tokens["attention_mask"]))
        return self.texts[text]

    def by_text(self, picture: Picture, text: str, max_masks: int, min_score: float) -> Found:
        detector = self.model.detector_model
        levels = self._levels(picture, "text")
        words, words_mask = self._text(text)
        _, h, w, d = levels[-1].shape
        place = detector._pos_enc(levels[-1]).reshape(1, h * w, d)
        encoded = detector.detr_encoder(levels[-1].reshape(1, h * w, d), place, words, words_mask)
        states, _, presence = detector.detr_decoder(vision_features=encoded, inputs_embeds=words, vision_pos_encoding=place,
                                                    text_mask=words_mask, spatial_shape=(h, w))
        scores = detector.dot_product_scoring(states, words, words_mask)[-1].reshape(-1)
        scores = mx.sigmoid(scores.astype(mx.float32)) * mx.sigmoid(presence[-1].astype(mx.float32)).reshape(-1)
        masks = detector.mask_decoder(states[-1], list(levels), encoder_hidden_states=encoded, prompt_features=words,
                                      prompt_mask=words_mask)["pred_masks"][0]
        scores = np.array(scores)
        best = [int(i) for i in np.argsort(-scores, kind="stable")[:max_masks] if scores[i] >= min_score]
        if not best:
            return []
        logits = np.array(masks[mx.array(best)].astype(mx.float32))
        return [(_full_size(m, picture), float(scores[i])) for m, i in zip(logits, best)]

    # by clicks and boxes

    def by_prompt(self, picture: Picture, points, labels, box, multimask: bool) -> Found:
        tracker = self.model.tracker_model
        # a box is its two corners, labelled 2 and 3; every prompt ends with an empty point (-1)
        at = [*(points or []), *([box[:2], box[2:]] if box else [])]
        kinds = [*(labels or []), *([2, 3] if box else [])]
        xy = np.array(at, np.float32) * [self.size / picture.w, self.size / picture.h] + 0.5
        prompt = tracker.prompt_encoder
        marks = prompt.shared_embedding.forward_with_coords(mx.array((xy / self.size).astype(np.float32))[None])
        marks = marks + prompt.point_embed(mx.array(kinds))[None]
        marks = mx.concatenate([marks, prompt.not_a_point_embed.weight[None]], axis=1)

        fine, middle, coarse = self._levels(picture, "clicks")
        _, h, w, d = coarse.shape
        ys, xs = np.mgrid[0:h, 0:w]
        grid = np.stack([(xs + 0.5) / w, (ys + 0.5) / h], axis=-1).reshape(1, h * w, 2).astype(np.float32)
        angles = 2 * math.pi * ((2 * mx.array(grid) - 1) @ tracker.shared_image_embedding.positional_embedding)
        place = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        image = coarse.reshape(1, h * w, d) + tracker.no_memory_embedding + prompt.no_mask_embed.weight[None]
        logits, scores = _decode(tracker.mask_decoder, image, place, marks, fine, middle, (h, w))
        logits, scores = np.array(logits), np.array(scores)
        if multimask:
            chosen = 1 + np.argsort(-scores[1:], kind="stable")
        else:
            chosen = [_single(tracker.mask_decoder, logits, scores)]
        return [(_full_size(logits[i], picture), float(scores[i])) for i in chosen]


def _decode(decoder, image, place, marks, fine, middle, size) -> tuple[mx.array, mx.array]:
    """SAM's mask decoder: four masks (the single answer, then three guesses) and how good it thinks each is."""
    count = decoder.num_mask_tokens
    tokens = mx.concatenate([decoder.obj_score_token.weight, decoder.iou_token.weight, decoder.mask_tokens.weight])
    states, image = decoder.transformer(image, place, mx.concatenate([tokens[None], marks], axis=1))
    image = image.reshape(1, *size, -1)
    image = nn.gelu(decoder.upscale_layer_norm(decoder.upscale_conv1(image) + decoder.conv_s1(middle)))
    image = nn.gelu(decoder.upscale_conv2(image) + decoder.conv_s0(fine))
    heads = mx.stack([decoder.output_hypernetworks_mlps[i](states[:, 2 + i]) for i in range(count)], axis=1)
    _, h, w, d = image.shape
    masks = (heads @ image.reshape(1, h * w, d).transpose(0, 2, 1)).reshape(count, h, w)
    return masks, mx.sigmoid(decoder.iou_prediction_head(states[:, 1]))[0]


def _single(decoder, logits: np.ndarray, scores: np.ndarray) -> int:
    """Which mask to give as the one answer: the first, unless its edge is unsure, then the best guess."""
    if decoder.dynamic_multimask_via_stability:
        delta = decoder.dynamic_multimask_stability_delta
        most = (logits[0] > -delta).sum()
        if most and (logits[0] > delta).sum() / most < decoder.dynamic_multimask_stability_thresh:
            return 1 + int(np.argmax(scores[1:]))
    return 0


def _full_size(logits: np.ndarray, picture: Picture) -> np.ndarray:
    return cv2.resize(logits, (picture.w, picture.h), interpolation=cv2.INTER_LINEAR) > 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--weights", default="facebook/sam3", help="a folder or a Hugging Face name")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for chatty in ("httpx", "httpx2"):
        logging.getLogger(chatty).setLevel(logging.WARNING)
    server = Server(lambda: Engine.load(args.weights), args.port)
    log.info("SAM 3 is ready on http://127.0.0.1:%d, using %.1f GB", args.port, mx.get_active_memory() / 1e9)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()

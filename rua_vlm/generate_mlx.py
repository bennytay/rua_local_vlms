"""The 2B on the Mac (mlx-vlm), keeping what it has read between the steps of a run.

A step's prompt is the last one plus a reply and a new picture, so only the new part is read: on an M2 Air a
step takes 4 s instead of 22 to 30. Qwen3.5 mixes two kinds of layer. The attention layers' memory can be
cut back to any earlier word; the recurrent layers' cannot. So their memory is copied at a few places
("marks"), and a prompt that differs from the last one is read on from the last mark before the difference.

The harness drops old pictures when a run has too many (20 down to 14). That step reads nearly everything
again, once: 34 s on the Air.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .generate import Generation, Sampling

log = logging.getLogger(__name__)
CHUNK = 2048  # tokens read at once; more needs more memory


@dataclass
class Mark:
    tokens: int
    pictures: int
    layers: list  # an attention layer's length, or a copy of a recurrent layer's memory


class MLXGenerator:
    """Runs on a thread of its own: MLX's arrays belong to the thread that made them."""

    def __init__(self, model_path: str):
        from mlx_vlm import load

        self._start(lambda: load(model_path))

    def _start(self, load) -> None:
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="mlx")
        self._stopped = False
        self._worker.submit(self._load, load).result()

    def _load(self, load) -> None:
        import mlx.core as mx

        self.model, self.processor = load()
        mx.eval(self.model.parameters())
        mx.set_cache_limit(1 << 30)  # MLX would hold on to freed memory SAM 3 needs
        self.tokenizer = self.processor.tokenizer
        self._forget()

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        return self._run(self._generate, text, images, sampling)

    def preread(self, text: str) -> int:
        """Read the text every prompt starts with ahead of time. Returns its length in tokens."""
        return self._run(self._preread, text)

    def _run(self, fn, *args):
        self._stopped = False
        try:
            return self._worker.submit(self._or_forget, fn, *args).result()
        except KeyboardInterrupt:
            self._stopped = True  # else Python would wait for the rest of the reply before it exits
            raise

    def _or_forget(self, fn, *args):
        try:
            return fn(*args)
        except BaseException:
            self._forget()  # it may have stopped half-way through a prompt
            raise

    # what has been read

    def _forget(self) -> None:
        from mlx_vlm.models.cache import make_prompt_cache

        self._memory = make_prompt_cache(self.model.language_model)
        self._ids: list[int] = []
        self._pictures: list[str] = []
        self._marks: list[Mark] = []

    def _mark(self) -> None:
        from mlx_vlm.models.cache import ArraysCache

        layers = [list(c.cache) if isinstance(c, ArraysCache) else c.offset for c in self._memory]
        self._marks.append(Mark(len(self._ids), len(self._pictures), layers))
        # Always the first two: the fixed instructions, and the first prompt, whose pictures are never dropped
        self._marks[2:] = self._marks[2:][-3:]

    def _keep(self, ids: list[int], pictures: list[str]) -> int:
        """Go back to where `ids` still agrees with what was read. Returns how many tokens that is."""
        from mlx_vlm.models.cache import ArraysCache

        same = _agree(self._ids, ids)
        seen = _agree(self._pictures, pictures)
        if seen < len(self._pictures):  # every picture's tokens look alike, so a changed one hides in `ids`
            start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
            starts = [i for i, t in enumerate(ids) if t == start]
            if seen < len(starts):
                same = min(same, starts[seen])
        if same == len(self._ids) and same < len(ids):
            return same
        while self._marks:
            mark = self._marks[-1]
            if mark.tokens <= same and mark.tokens < len(ids):
                for cache, then in zip(self._memory, mark.layers):
                    if isinstance(cache, ArraysCache):
                        cache.cache = list(then)
                    else:
                        cache.trim(cache.offset - then)
                self._ids, self._pictures = self._ids[:mark.tokens], self._pictures[:mark.pictures]
                return mark.tokens
            self._marks.pop()
        self._forget()
        return 0

    # reading and writing

    def _feed(self, ids: list[int], start: int, embeddings, positions):
        """Read ids[start:]; returns the scores of the word after them."""
        import mlx.core as mx

        while start < len(ids):
            end = min(start + CHUNK, len(ids))
            if end == len(ids) and end - start > 1:
                end -= 1  # the last token goes alone: scores for a whole chunk would take 1 GB
            last = end == len(ids)
            out = self.model.language_model(mx.array([ids[start:end]]), inputs_embeds=embeddings[:, :end - start],
                                            cache=self._memory, position_ids=positions[..., start:end], skip_logits=not last)
            embeddings = embeddings[:, end - start:]
            mx.eval([c.state for c in self._memory])
            start = end
        return out.logits[:, -1]

    def _embed(self, ids: list[int]):
        import mlx.core as mx

        return self.model.language_model.model.embed_tokens(mx.array([ids]))

    def _preread(self, text: str) -> int:
        import mlx.core as mx

        self._forget()
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:-4]  # what follows may change how the end is split
        if ids:
            self._feed(ids, 0, self._embed(ids), mx.broadcast_to(mx.arange(len(ids)), (3, 1, len(ids))))
            self._ids = ids
            self._mark()
        return len(ids)

    def _read(self, text: str, images: list[bytes]):
        """Returns (scores of the first word of the reply, its position, tokens in the prompt, tokens read)."""
        import mlx.core as mx
        import numpy as np
        from PIL import Image

        pictures = [hashlib.sha256(b).hexdigest() for b in images]
        inputs = self.processor(text=[text], images=[Image.open(io.BytesIO(b)).convert("RGB") for b in images] or None,
                                return_tensors="np")
        ids = np.asarray(inputs["input_ids"])[0].tolist()
        start, grid = self._keep(ids, pictures), None
        embeddings, seen = self._embed(ids[start:]), len(self._pictures)
        if images:
            grid = np.asarray(inputs["image_grid_thw"])
        if seen < len(images):  # the vision model sees new pictures only
            patches = np.cumsum([0, *grid.prod(axis=1)])
            vision = self.model.vision_tower
            pixels = mx.array(np.asarray(inputs["pixel_values"])[patches[seen]:]).astype(vision.patch_embed.proj.weight.dtype)
            features, _ = vision(pixels, mx.array(grid[seen:]))
            at = np.flatnonzero(np.array(ids[start:]) == self.model.config.image_token_index)
            if len(at) != features.shape[0]:
                raise RuntimeError(f"{len(at)} places in the prompt for {features.shape[0]} parts of pictures")
            embeddings[0, mx.array(at)] = features.astype(embeddings.dtype)
        positions, _ = self.model.language_model.get_rope_index(mx.array([ids]), None if grid is None else mx.array(grid),
                                                                None, None)
        scores = self._feed(ids, start, embeddings, positions)
        self._ids, self._pictures = ids, pictures
        self._mark()
        return scores, int(positions.max().item()) + 1, len(ids), len(ids) - start

    def _generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        import mlx.core as mx
        from mlx_vlm.sample_utils import make_sampler

        started = time.perf_counter()
        if sampling.seed is not None:
            mx.random.seed(sampling.seed)
        sampler = make_sampler(temp=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k)
        stops = {self.tokenizer.convert_tokens_to_ids(s) for s in sampling.stop}

        def choose(scores):
            word = sampler(scores - mx.logsumexp(scores, axis=-1, keepdims=True))
            mx.async_eval(word)
            return word

        scores, position, prompt_tokens, new_tokens = self._read(text, images)
        word, reply, read_s = choose(scores), [], None
        while len(reply) < sampling.max_new_tokens and not self._stopped:
            out = self.model.language_model(word[:, None], cache=self._memory,
                                            position_ids=mx.full((3, 1, 1), position + len(reply)))
            following = choose(out.logits[:, -1])
            reply.append(word.item())
            read_s = read_s or time.perf_counter() - started
            if reply[-1] in stops:
                break
            word = following
        # The next prompt goes on from the reply, which has been read as it was written
        mx.eval([c.state for c in self._memory])
        self._ids = self._ids + reply
        mx.clear_cache()
        ended = bool(reply) and reply[-1] in stops
        seconds = time.perf_counter() - started
        log.info("read %d new of %d tokens in %.1f s, wrote %d in %.1f s", new_tokens, prompt_tokens, read_s or 0,
                 len(reply), seconds - (read_s or 0))
        return Generation(text=self.tokenizer.decode(reply[:-1] if ended else reply, skip_special_tokens=False),
                          prompt_tokens=prompt_tokens, completion_tokens=len(reply), latency_s=seconds, ttft_s=read_s,
                          finish_reason="stop" if ended else "length")


def _agree(a: list, b: list) -> int:
    """How many items two lists have in common before they differ."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

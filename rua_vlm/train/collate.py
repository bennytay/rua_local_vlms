"""Turn `Sample`s into model inputs with a loss mask on the replies only.

The processor turns the prompt into tokens (it expands each image placeholder), then the reply's own
tokens are appended. That is how the server saw them too: prompt first, reply sampled after it.
Replies inside the prompt (`Sample.earlier`) are found by their place in the text.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

from ..data.samples import Sample
from ..render import IMAGE_PAD

log = logging.getLogger(__name__)
IGNORE = -100


@dataclass
class Encoded:
    key: str
    input_ids: list[int]
    labels: list[int]
    vision: dict  # processor outputs other than ids/mask (pixel_values, image_grid_thw, ...)
    teacher: dict | None = None  # Semi-OPD: teacher arrays aligned with the target tokens
    # Per-token modality (0 text, 1 image, 2 video). Qwen3.5 needs it for multimodal RoPE whenever
    # images are passed, so it is padded alongside input_ids rather than treated as a vision tensor.
    mm_token_type_ids: list[int] | None = None


class SampleEncoder:
    def __init__(self, processor, *, max_seq_len: int):
        self.processor = processor
        self.max_seq_len = max_seq_len
        self.skipped = 0
        self.misaligned = 0

    def encode(self, sample: Sample) -> Encoded | None:
        from PIL import Image

        pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in sample.images]
        kwargs = {"images": pil} if pil else {}
        prompt = self.processor(text=[sample.prompt], return_tensors="pt", **kwargs)
        prompt_ids = prompt["input_ids"][0].tolist()
        target = self.processor.tokenizer(sample.target, add_special_tokens=False)["input_ids"]
        n = len(prompt_ids) + len(target)
        if n > self.max_seq_len:
            self.skipped += 1
            log.debug("skip %s: %d tokens > %d", sample.key, n, self.max_seq_len)
            return None
        labels = self._earlier_labels(sample, prompt_ids)
        if labels is None:
            self.misaligned += 1
            log.debug("skip %s: an earlier reply has other tokens inside the prompt", sample.key)
            return None
        labels += target
        if sample.teacher is not None and list(sample.teacher["target_ids"]) != [t for t in labels if t != IGNORE]:
            # Teacher and student tokenised a reply differently: no aligned signal.
            self.misaligned += 1
            log.debug("skip %s: teacher/student target tokens differ", sample.key)
            return None
        vision = {k: v for k, v in prompt.items() if k not in ("input_ids", "attention_mask", "token_type_ids",
                                                               "mm_token_type_ids")}
        mm = prompt.get("mm_token_type_ids")
        mm = mm[0].tolist() + [0] * len(target) if mm is not None else None
        return Encoded(sample.key, prompt_ids + target, labels, vision, sample.teacher, mm)

    def _earlier_labels(self, sample: Sample, prompt_ids: list[int]) -> list[int] | None:
        """The prompt's labels: IGNORE except on the earlier replies. None if a reply's tokens inside the
        prompt are not the ones it has on its own."""
        labels = [IGNORE] * len(prompt_ids)
        if not sample.earlier:
            return labels
        tokenizer = self.processor.tokenizer
        text = tokenizer(sample.prompt, add_special_tokens=False, return_offsets_mapping=True)
        image = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        # Where each token of the text is in prompt_ids, in which every image placeholder is repeated.
        place, at = [], 0
        for token in text["input_ids"]:
            place.append(at)
            at += 1
            while token == image and at < len(prompt_ids) and prompt_ids[at] == image:
                at += 1
        if at != len(prompt_ids):
            return None
        for start, end in sample.earlier:
            inside = [i for i, (a, b) in enumerate(text["offset_mapping"]) if a < end and b > start]
            reply = tokenizer(sample.prompt[start:end], add_special_tokens=False)["input_ids"]
            if [text["input_ids"][i] for i in inside] != reply:
                return None
            for i, token in zip(inside, reply):
                labels[place[i]] = token
        return labels


def collate(batch: list[Encoded], pad_id: int):
    """Left-pad a batch. Vision tensors are concatenated in batch order (Qwen-VL)."""
    import torch

    width = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, e in enumerate(batch):
        n = len(e.input_ids)
        ids[i, width - n:] = torch.tensor(e.input_ids)
        labels[i, width - n:] = torch.tensor(e.labels)
        mask[i, width - n:] = 1
    out = {"input_ids": ids, "attention_mask": mask}
    if any(e.mm_token_type_ids is not None for e in batch):
        mm = torch.zeros((len(batch), width), dtype=torch.long)  # padding counts as text
        for i, e in enumerate(batch):
            if e.mm_token_type_ids is not None:
                mm[i, width - len(e.mm_token_type_ids):] = torch.tensor(e.mm_token_type_ids)
        out["mm_token_type_ids"] = mm
    keys = set().union(*(e.vision.keys() for e in batch))
    for k in sorted(keys):
        out[k] = torch.cat([e.vision[k] for e in batch if k in e.vision], dim=0)
    target_lens = [sum(t != IGNORE for t in e.labels) for e in batch]
    meta = {"keys": [e.key for e in batch], "target_lens": target_lens, "labels": labels}
    if all(e.teacher is not None for e in batch):
        for k in ("topk_ids", "topk_logps", "token_logps"):
            meta[k] = torch.cat([torch.as_tensor(e.teacher[k]) for e in batch], dim=0)
    return out, meta


def predict_targets(model, inputs: dict, labels):
    """(the logits that predict each target token [T, vocab], those tokens [T]), in batch order.

    The logits at a position predict the next token. Only positions that predict a target in some sample
    are computed, because a [batch, sequence, 248K-vocab] tensor would not fit.
    """
    wanted = labels[:, 1:] != IGNORE
    columns = wanted.any(0).nonzero()[:, 0]
    logits = model(**inputs, logits_to_keep=columns.to(inputs["input_ids"].device)).logits
    return logits[wanted[:, columns].to(logits.device)], labels[:, 1:][wanted].to(logits.device)

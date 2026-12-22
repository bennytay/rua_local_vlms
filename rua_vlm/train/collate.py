"""Turn `Sample`s into model inputs with a loss mask on the reply only.

The processor turns the prompt into tokens (it expands each image placeholder), then the reply's own
tokens are appended. That is how the server saw them too: prompt first, reply sampled after it.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

from ..data.samples import Sample

log = logging.getLogger(__name__)
IGNORE = -100


@dataclass
class Encoded:
    key: str
    input_ids: list[int]
    labels: list[int]
    target_start: int  # index of the first target token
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
        if sample.teacher is not None and list(sample.teacher["target_ids"]) != target:
            # Teacher and student tokenised the reply differently: no aligned signal.
            self.misaligned += 1
            log.debug("skip %s: teacher/student target tokens differ", sample.key)
            return None
        vision = {k: v for k, v in prompt.items() if k not in ("input_ids", "attention_mask", "token_type_ids",
                                                               "mm_token_type_ids")}
        mm = prompt.get("mm_token_type_ids")
        mm = mm[0].tolist() + [0] * len(target) if mm is not None else None
        return Encoded(sample.key, prompt_ids + target, [IGNORE] * len(prompt_ids) + target, len(prompt_ids),
                       vision, sample.teacher, mm)


def collate(batch: list[Encoded], pad_id: int):
    """Left-pad a batch so every target ends at the last position.

    With targets right-aligned, the model only has to produce logits for the last
    `max target length + 1` positions (`logits_to_keep`), which avoids materialising a
    [batch, seq, 248K-vocab] tensor. Vision tensors are concatenated in batch order (Qwen-VL).
    """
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
    target_lens = [len(e.input_ids) - e.target_start for e in batch]
    meta = {"keys": [e.key for e in batch], "target_lens": target_lens, "labels": labels}
    if all(e.teacher is not None for e in batch):
        for k in ("topk_ids", "topk_logps", "token_logps"):
            meta[k] = torch.cat([torch.as_tensor(e.teacher[k]) for e in batch], dim=0)
    return out, meta


def target_positions(logits_kept, target_lens: list[int]):
    """Rows of `logits_kept` [B, K, V] that predict each target token, flattened in batch order.

    The target of sample i is its last T_i tokens. Logits at position p predict token p+1, so in a
    window of the last K positions the predicting rows are K-T_i-1 .. K-2.
    """
    import torch

    k = logits_kept.shape[1]
    rows = [logits_kept[i, k - t - 1: k - 1] for i, t in enumerate(target_lens)]
    return torch.cat(rows, dim=0)


def target_ids(labels, target_lens: list[int]):
    import torch

    return torch.cat([labels[i, labels.shape[1] - t:] for i, t in enumerate(target_lens)], dim=0)

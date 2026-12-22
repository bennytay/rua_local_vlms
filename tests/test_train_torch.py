import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from rua_vlm.config import ContextConfig  # noqa: E402
from rua_vlm.context import ContextBuilder  # noqa: E402
from rua_vlm.data.samples import rollout_samples, sft_samples  # noqa: E402
from rua_vlm.episodes import Episode  # noqa: E402
from rua_vlm.render import PromptRenderer  # noqa: E402
from rua_vlm.tools import compact_tools  # noqa: E402
from rua_vlm.train.collate import IGNORE, SampleEncoder, collate, target_ids, target_positions  # noqa: E402
from rua_vlm.train.losses import forward_kl_topk, reverse_kl_sampled, topk_overlap  # noqa: E402
from rua_vlm.train.teacher import HFScorer, SGLangScorer, qwen_image_tokens  # noqa: E402
from rua_vlm.train.trainer import LoopConfig, Trainer, cosine_lr, sft_loss  # noqa: E402
from tests.test_context import _body  # noqa: E402


class ToyLM(torch.nn.Module):
    """Stands in for the VLM: same call signature, tiny weights."""

    def __init__(self, vocab=700, dim=32):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.rnn = torch.nn.GRU(dim, dim, batch_first=True)
        self.out = torch.nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0, **vision):
        h, _ = self.rnn(self.emb(input_ids))
        logits = self.out(h)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, path, **_):
        torch.save(self.state_dict(), f"{path}/toy.pt")


def _episode(raw=False):
    body = _body(3)
    if raw:
        for m in body:
            if m["role"] == "assistant":
                m["raw"] = m["reasoning_content"] + "\n</think>\n\nok"
    return Episode("e", body, [bytes(8)] * 8, {"instruction": "pick up the bowl", "success": False})


@pytest.fixture
def encoder(fake_processor, tiny_model_path):
    return SampleEncoder(fake_processor, PromptRenderer(tiny_model_path), compact_tools(), max_seq_len=4096)


def _png():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


def test_losses():
    logits = torch.randn(5, 50)
    top = torch.log_softmax(logits, -1).topk(8, dim=-1)
    mask = torch.ones(5)
    loss, stats = forward_kl_topk(logits, top.indices, top.values, mask, renormalize=False)
    assert loss.abs() < 1e-5 and stats["clipped_frac"] == 0
    loss2, _ = forward_kl_topk(torch.zeros(5, 50), top.indices, top.values, mask)
    assert loss2 > 0
    big, stats = forward_kl_topk(-100 * torch.nn.functional.one_hot(top.indices[:, 0], 50).float(), top.indices,
                                 top.values, mask, clip=1.0)
    assert big <= 1.0 + 1e-6 and stats["clipped_frac"] > 0
    assert topk_overlap(logits, top.indices, mask) == pytest.approx(1.0)
    sampled = logits.argmax(-1)
    s_lp = torch.log_softmax(logits, -1).gather(-1, sampled[:, None])[:, 0]
    rl, st = reverse_kl_sampled(logits, sampled, s_lp, mask)
    assert abs(st["reverse_kl"]) < 1e-5


def test_encoder_masks_only_target(encoder):
    ep = _episode()
    ep.images = [_png()] * 8
    s = sft_samples(ep, ContextBuilder(ContextConfig()))[-1]
    enc = encoder.encode(s)
    n_target = len(enc.input_ids) - enc.target_start
    assert enc.labels[: enc.target_start] == [IGNORE] * enc.target_start
    assert n_target > 3 and "pixel_values" in enc.vision
    tok = encoder.processor.tokenizer
    assert tok.decode(enc.input_ids[enc.target_start:]).endswith("<|im_end|>")


def test_left_padding_and_target_rows(encoder):
    ep = _episode()
    ep.images = [_png()] * 8
    encs = [encoder.encode(s) for s in sft_samples(ep, ContextBuilder(ContextConfig()))[:3]]
    inputs, meta = collate(encs, pad_id=0)
    width = inputs["input_ids"].shape[1]
    for i, e in enumerate(encs):
        assert inputs["input_ids"][i, width - len(e.input_ids):].tolist() == e.input_ids
    k = max(meta["target_lens"]) + 1
    fake_logits = torch.zeros(len(encs), k, 5)
    rows = target_positions(fake_logits, meta["target_lens"])
    ids = target_ids(meta["labels"], meta["target_lens"])
    assert rows.shape[0] == ids.shape[0] == sum(meta["target_lens"])
    assert (ids != IGNORE).all()


def test_trainer_reduces_sft_loss(encoder, tmp_path):
    torch.manual_seed(0)
    ep = _episode()
    ep.images = [_png()] * 8
    encs = [encoder.encode(s) for s in sft_samples(ep, ContextBuilder(ContextConfig()))]
    batch = collate(encs, pad_id=0)
    model = ToyLM()
    with torch.no_grad():
        before, _ = sft_loss(model, batch[0], batch[1])
    trainer = Trainer(model, encoder.processor.tokenizer, sft_loss,
                      LoopConfig(lr=3e-2, grad_accum=1, total_steps=40, warmup_ratio=0.0, log_every=10), tmp_path)
    trainer.fit([batch] * 40)
    with torch.no_grad():
        after, _ = sft_loss(model, batch[0], batch[1])
    assert after < before * 0.7
    assert (tmp_path / "final" / "toy.pt").exists() and (tmp_path / "train_log.jsonl").read_text()


def test_trainer_resumes_from_last_checkpoint(encoder, tmp_path):
    torch.manual_seed(0)
    ep = _episode()
    ep.images = [_png()] * 8
    batch = collate([encoder.encode(s) for s in sft_samples(ep, ContextBuilder(ContextConfig()))], pad_id=0)
    cfg = LoopConfig(lr=3e-2, grad_accum=1, total_steps=20, warmup_ratio=0.0, log_every=5)
    first = Trainer(ToyLM(), encoder.processor.tokenizer, sft_loss, cfg, tmp_path)

    def preempted():
        for i in range(20):
            if i == 8:
                first.save_last()
                raise KeyboardInterrupt
            yield batch

    with pytest.raises(KeyboardInterrupt):
        first.fit(preempted())
    weights = {n: p.detach().clone() for n, p in first.model.named_parameters()}
    second = Trainer(ToyLM(), encoder.processor.tokenizer, sft_loss, cfg, tmp_path)
    assert second.resumed and second.step == 8 and second.samples_seen == first.samples_seen
    assert all(torch.equal(p, weights[n]) for n, p in second.model.named_parameters())
    second.fit([batch] * 20)
    assert second.step == 20 and second.done and not (tmp_path / "last").exists()
    third = Trainer(ToyLM(), encoder.processor.tokenizer, sft_loss, cfg, tmp_path)
    third.fit([batch] * 20)  # already finished: no more steps
    assert third.step == 0


def test_cosine_lr():
    assert cosine_lr(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert cosine_lr(10, 100, 10, 1.0) == pytest.approx(1.0)
    assert cosine_lr(100, 100, 10, 1.0) == pytest.approx(0.0)


def test_hf_scorer_aligns_with_student_targets(fake_processor, tiny_model_path, encoder):
    ep = _episode(raw=True)
    ep.images = [_png()] * 8
    sample = rollout_samples(ep, ContextBuilder(ContextConfig()))[-1]
    head, target = encoder.texts(sample)
    scorer = HFScorer(ToyLM(), fake_processor, top_k=4)
    from rua_vlm.render import image_list

    scored = scorer.score(head, target, image_list(sample.prompt, sample.images))
    sample.teacher = scored.as_dict()
    enc = encoder.encode(sample)
    assert enc is not None and enc.teacher is not None
    assert scored.topk_ids.shape == (len(enc.input_ids) - enc.target_start, 4)


def test_qwen_image_tokens():
    assert qwen_image_tokens(256, 256) == 64
    assert qwen_image_tokens(128, 128) == 64  # upscaled to the 65,536-pixel minimum
    assert qwen_image_tokens(512, 512) == 256


def test_sglang_scorer_alignment(tiny_model_path):
    import httpx

    renderer = PromptRenderer(tiny_model_path)
    prompt, target = "<|im_start|>assistant\n<think>", "move it\n</think>\n\nok<|im_end|>"
    scorer = SGLangScorer("http://teacher", renderer, top_k=2, margin=4)
    ids, _ = scorer._tokenize(prompt, target)

    def handler(request):
        body = __import__("json").loads(request.content)
        n_total = len(renderer.tokenizer(body["text"], add_special_tokens=False)["input_ids"])
        start = body["logprob_start_len"]
        all_ids = renderer.tokenizer(body["text"], add_special_tokens=False)["input_ids"]
        token_lp = [[-0.5, t, None] for t in all_ids[start:]]
        top = [[[-0.1, t, None], [-2.0, 1, None]] for t in all_ids[start:]]
        assert len(token_lp) == n_total - start
        return httpx.Response(200, json={"text": "", "meta_info": {"input_token_logprobs": token_lp,
                                                                     "input_top_logprobs": top}})

    scorer.client = httpx.Client(transport=httpx.MockTransport(handler))
    scored = scorer.score(prompt, target, [])
    assert scored.target_ids.tolist() == ids
    assert scored.topk_ids[:, 0].tolist() == ids and math.isclose(float(scored.token_logps[0]), -0.5)


def test_concurrent_scoring_matches_serial(tiny_model_path, tmp_path):
    import threading
    import time

    from rua_vlm.data.samples import read_samples
    from rua_vlm.episodes import EpisodeWriter
    from rua_vlm.train.teacher import Scored, TeacherContext, score_rollouts

    eps = tmp_path / "eps"
    with EpisodeWriter(eps, shard_size=4) as w:
        for i in range(6):
            e = _episode(raw=True)
            e.id = f"e{i}"
            w.write(e)
    seen, active, peak = [], [0], [0]
    lock = threading.Lock()

    class FakeScorer:
        def score(self, prompt, target, images):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                seen.append(prompt)
            time.sleep(0.01)
            with lock:
                active[0] -= 1
            n = len(target)
            return Scored(np.arange(n), np.zeros((n, 2), dtype=np.int64), np.zeros((n, 2), np.float32),
                          np.zeros(n, np.float32))

    import numpy as np

    teacher = TeacherContext([], "{task}", compact_tools())
    renderer = PromptRenderer(tiny_model_path)
    kwargs = dict(scorer=FakeScorer(), teacher_renderer=renderer, teacher=teacher,
                  student_builder=ContextBuilder(ContextConfig()), turns_per_episode=2, seed=3)
    serial = score_rollouts(str(eps), str(tmp_path / "a"), concurrency=1, **kwargs)
    assert peak[0] == 1
    parallel = score_rollouts(str(eps), str(tmp_path / "b"), concurrency=4, **kwargs)
    assert peak[0] > 1 and serial["turns"] == parallel["turns"] == 12
    keys = lambda d: sorted((s.episode_id, s.turn) for s in read_samples(str(d)))  # noqa: E731
    assert keys(tmp_path / "a") == keys(tmp_path / "b")


def test_length_bucketing_cuts_padding():
    import random

    from rua_vlm.train.data import EncodedStream

    stream = EncodedStream.__new__(EncodedStream)
    stream.batch_size, stream.bucket_batches = 8, 16
    rng = random.Random(0)
    items = [SimpleNamespace(input_ids=[0] * rng.randint(200, 4000)) for _ in range(128)]

    def padded(seq):
        return sum(8 * max(len(e.input_ids) for e in seq[i:i + 8]) for i in range(0, len(seq), 8))

    out = list(stream._drain(items, random.Random(1)))
    assert sorted(map(id, out)) == sorted(map(id, items))
    real = sum(len(e.input_ids) for e in items)
    assert padded(out) - real < 0.25 * (padded(items) - real)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_loader_stops_when_too_many_samples_are_skipped(fake_processor, tiny_model_path, tmp_path, num_workers):
    from rua_vlm.data.samples import write_samples
    from rua_vlm.train.data import make_loader

    ep = _episode()
    ep.images = [_png()] * 8
    turns = sft_samples(ep, ContextBuilder(ContextConfig()))
    encoder = SampleEncoder(fake_processor, PromptRenderer(tiny_model_path), compact_tools())
    lengths = sorted(len(encoder.encode(s).input_ids) for s in turns)
    encoder.max_seq_len = lengths[0]  # only the shortest turn fits
    n = 240 // len(turns) * len(turns)
    write_samples(turns * (n // len(turns)), str(tmp_path), shard_size=n // 4)
    kwargs = dict(batch_size=4, pad_id=0, num_workers=num_workers)

    with pytest.raises(RuntimeError, match="over-length.*max_skipped_fraction=0.05"):
        list(make_loader(str(tmp_path), encoder, **kwargs))

    # Allowed to skip that many: the pass finishes and the totals include what the workers skipped.
    encoder.skipped = 0
    loader = make_loader(str(tmp_path), encoder, max_skipped_fraction=1.0, **kwargs)
    kept = sum(len(meta["keys"]) for _, meta in loader)
    assert 0 < kept < n
    assert loader.dataset.skip_report().startswith(f"skipped {n - kept} of {n} samples read")

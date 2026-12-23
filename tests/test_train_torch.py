import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rua_vlm.data.samples import Sample, join_turns, read_samples, rollout_samples, sft_samples, write_samples  # noqa: E402
from rua_vlm.episodes import EpisodeWriter  # noqa: E402
from rua_vlm.render import PromptRenderer  # noqa: E402
from rua_vlm.train.collate import IGNORE, SampleEncoder, collate, predict_targets  # noqa: E402
from rua_vlm.train.distill import make_distill_loss  # noqa: E402
from rua_vlm.train.losses import forward_kl_topk, reverse_kl_sampled, topk_overlap  # noqa: E402
from rua_vlm.train.teacher import (  # noqa: E402
    HFScorer,
    Scored,
    SGLangScorer,
    qwen_image_tokens,
    score_rollouts,
    scoring_problem,
)
from rua_vlm.train.trainer import LoopConfig, Trainer, cosine_lr, sft_loss  # noqa: E402
from tests.helpers import episode, turn  # noqa: E402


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
        if isinstance(logits_to_keep, torch.Tensor):
            logits = logits[:, logits_to_keep]
        elif logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, path, **_):
        torch.save(self.state_dict(), f"{path}/toy.pt")


def _samples():
    return list(sft_samples(episode()))


@pytest.fixture
def encoder(fake_processor):
    return SampleEncoder(fake_processor, max_seq_len=4096)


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
    enc = encoder.encode(_samples()[-1])
    learned = [t for t in enc.labels if t != IGNORE]
    assert len(learned) > 3 and enc.input_ids[-len(learned):] == learned == enc.labels[-len(learned):]
    assert encoder.processor.tokenizer.decode(learned) == _samples()[-1].target and "pixel_values" in enc.vision


def _run():
    """A run whose prompts hold everything before them, as the player's do. Its second script failed."""
    turns, prompt = [], "<|im_start|>user\npick up the bowl"
    for i, code in enumerate(("print(1)", "oops", "look()", "done()")):
        prompt += "<|vision_start|><|image_pad|><|vision_end|>ok<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        turns.append(turn(code, tuple(j % 2 for j in range(i + 1)), prompt=prompt, error="NameError" if code == "oops" else None))
        prompt += turns[-1].reply + "<|im_end|>\n<|im_start|>user\n"
    return episode(turns=turns)


def test_a_run_is_one_sample_that_learns_every_clean_reply(encoder, tmp_path):
    e = _run()
    write_samples(sft_samples(e), str(tmp_path))
    (sample,) = read_samples(str(tmp_path))
    assert sample.turn == 3 and len(sample.images) == 4
    enc = encoder.encode(sample)
    learned = encoder.processor.tokenizer.decode([t for t in enc.labels if t != IGNORE])
    assert learned == "".join(e.turns[i].reply + "<|im_end|>" for i in (0, 2, 3))
    assert all(label in (IGNORE, token) for label, token in zip(enc.labels, enc.input_ids))


def test_learning_a_run_at_once_equals_learning_its_turns(encoder):
    e, model = _run(), ToyLM()
    sft_loss(model, *collate([encoder.encode(s) for s in sft_samples(e)], pad_id=0))[0].backward()
    at_once = model.out.weight.grad.clone()
    model.zero_grad()
    tokens = 0
    for i in (0, 2, 3):
        t = e.turns[i]
        inputs, meta = collate([encoder.encode(Sample(e.id, i, t.prompt, e.turn_images(t), t.reply + "<|im_end|>"))], pad_id=0)
        (sft_loss(model, inputs, meta)[0] * meta["target_lens"][0]).backward()
        tokens += meta["target_lens"][0]
    assert torch.allclose(at_once, model.out.weight.grad / tokens, atol=1e-6)


def test_distilling_a_run_at_once_equals_distilling_its_turns(encoder, fake_processor, tmp_path):
    e, model = _run(), ToyLM()
    with EpisodeWriter(tmp_path / "eps") as w:
        w.write(e)
    torch.manual_seed(1)
    scorer, loss = HFScorer(ToyLM(), fake_processor, top_k=4), make_distill_loss("forward_kl_topk", clip=10.0, renormalize=True)
    stats = score_rollouts(str(tmp_path / "eps"), str(tmp_path / "scored"), scorer=scorer)
    (sample,) = read_samples(str(tmp_path / "scored"))
    assert stats["turns"] == 4 and stats["samples"] == 1 and len(sample.earlier) == 3
    inputs, meta = collate([encoder.encode(sample)], pad_id=0)
    loss(model, inputs, meta)[0].backward()
    at_once = model.out.weight.grad.clone()
    model.zero_grad()
    tokens = 0
    for s in rollout_samples(e):
        s.teacher = scorer.score(s.prompt, s.target, s.images).as_dict()
        inputs, meta = collate([encoder.encode(s)], pad_id=0)
        (loss(model, inputs, meta)[0] * meta["target_lens"][0]).backward()
        tokens += meta["target_lens"][0]
    assert tokens == len(sample.teacher["target_ids"])
    assert torch.allclose(at_once, model.out.weight.grad / tokens, atol=1e-6)


def test_a_very_long_scored_run_is_split(monkeypatch):
    monkeypatch.setattr("rua_vlm.data.samples.MAX_SCORED_TOKENS", 5)
    turns = list(rollout_samples(_run()))
    for s in turns:
        s.teacher = {"target_ids": np.arange(2)}
    joined = list(join_turns(turns))
    assert [len(s.teacher["target_ids"]) for s in joined] == [4, 4] and [s.turn for s in joined] == [1, 3]


def test_left_padding_and_target_rows(encoder):
    encs = [encoder.encode(s) for s in _samples()]
    inputs, meta = collate(encs, pad_id=0)
    width = inputs["input_ids"].shape[1]
    for i, e in enumerate(encs):
        assert inputs["input_ids"][i, width - len(e.input_ids):].tolist() == e.input_ids
    rows, ids = predict_targets(ToyLM(), inputs, meta["labels"])
    assert rows.shape[0] == ids.shape[0] == sum(meta["target_lens"])
    assert ids.tolist() == [t for e in encs for t in e.labels if t != IGNORE]


def test_trainer_reduces_sft_loss(encoder, tmp_path):
    torch.manual_seed(0)
    encs = [encoder.encode(s) for s in _samples()]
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
    batch = collate([encoder.encode(s) for s in _samples()], pad_id=0)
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


def test_a_checkpoint_that_cannot_be_written_does_not_stop_training(encoder, tmp_path, monkeypatch, caplog):
    """Probably what ended the full run on 2026-12-23, an hour into SFT."""
    batch = collate([encoder.encode(s) for s in _samples()], pad_id=0)
    cfg = LoopConfig(grad_accum=1, total_steps=5, checkpoint_minutes=1e-9)
    trainer = Trainer(ToyLM(), encoder.processor.tokenizer, sft_loss, cfg, tmp_path)
    real = torch.save

    def full_disk(obj, path, *args, **kwargs):
        if "last" in str(path):
            raise RuntimeError("[enforce fail] file write failed")
        return real(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", full_disk)
    trainer.fit([batch] * 5)
    assert trainer.done and "no resumable checkpoint" in caplog.text and not (tmp_path / "last.tmp").exists()


def test_cosine_lr():
    assert cosine_lr(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert cosine_lr(10, 100, 10, 1.0) == pytest.approx(1.0)
    assert cosine_lr(100, 100, 10, 1.0) == pytest.approx(0.0)


def test_hf_scorer_aligns_with_student_targets(fake_processor, encoder):
    sample = list(rollout_samples(episode()))[-1]
    scored = HFScorer(ToyLM(), fake_processor, top_k=4).score(sample.prompt, sample.target, sample.images)
    sample.teacher = scored.as_dict()
    enc = encoder.encode(sample)
    assert enc is not None and enc.teacher is not None
    assert scored.topk_ids.shape == (sum(t != IGNORE for t in enc.labels), 4)
    sample.teacher["target_ids"] = sample.teacher["target_ids"][1:]
    assert encoder.encode(sample) is None and encoder.misaligned == 1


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


def test_concurrent_scoring_matches_serial(tmp_path):
    with EpisodeWriter(tmp_path / "eps", shard_size=4) as w:
        for i in range(6):
            w.write(episode(f"e{i}"))
    active, peak = [0], [0]
    lock = threading.Lock()

    class FakeScorer:
        def score(self, prompt, target, images):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.01)
            with lock:
                active[0] -= 1
            n = len(target)
            return Scored(np.arange(n), np.zeros((n, 2), dtype=np.int64), np.zeros((n, 2), np.float32),
                          np.zeros(n, np.float32))

    serial = score_rollouts(str(tmp_path / "eps"), str(tmp_path / "a"), scorer=FakeScorer(), concurrency=1)
    assert peak[0] == 1
    parallel = score_rollouts(str(tmp_path / "eps"), str(tmp_path / "b"), scorer=FakeScorer(), concurrency=4)
    assert peak[0] > 1 and serial["turns"] == parallel["turns"] == 12
    a, b = ({s.key: s.target for s in read_samples(str(tmp_path / d))} for d in "ab")
    assert a == b and len(a) == 12


def test_turns_too_long_to_train_on_are_not_scored():
    """In the first GPU trial, a stuck student's late turns passed 32K tokens and stopped the training."""
    from collections import Counter

    e = episode(turns=[turn() for _ in range(5)])
    for i, t in enumerate(e.turns):
        t.prompt_tokens, t.completion_tokens = 1000 * (i + 1), 99
    dropped = Counter()
    kept = list(rollout_samples(e, max_tokens=2100, dropped=dropped))
    assert [s.turn for s in kept] == [0, 1]
    assert dropped == {"too long to train on": 3}
    assert len(list(rollout_samples(e))) == len(e.turns)


def test_scoring_problem_flags_a_dead_teacher():
    assert scoring_problem({"turns": 300, "failed": 2}) is None
    assert "none of 320" in scoring_problem({"turns": 0, "failed": 320})
    # the 2026-12-21 cost test: the teacher ran out of memory after 5 turns
    assert "315 of 320" in scoring_problem({"turns": 5, "failed": 315})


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
    from rua_vlm.train.data import make_loader

    turns = _samples()
    encoder = SampleEncoder(fake_processor, max_seq_len=4096)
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


def test_the_training_check_runs_one_sample(fake_processor, monkeypatch):
    from rua_vlm import checks
    from rua_vlm.config import StudyConfig
    from rua_vlm.train import modeling

    monkeypatch.setattr(modeling, "load_student", lambda *a, **k: (ToyLM(), fake_processor))
    _, detail = checks.check_training(StudyConfig())
    assert detail.startswith("loss ")


def test_the_real_architecture_reads_a_run_left_to_right():
    """Learning a run at once is only right if later text and pictures can't change earlier predictions."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    image, start, end = 90, 91, 92
    cfg = Qwen3_5Config(
        text_config=dict(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, patch_size=4,
                           num_position_embeddings=16),
        image_token_id=image, vision_start_token_id=start, vision_end_token_id=end)
    model = Qwen3_5ForConditionalGeneration(cfg).eval()
    assert {"linear_attention", "full_attention"} <= set(cfg.text_config.layer_types)
    picture = [start, *[image] * 4, end]  # 4 x 4 patches, merged 2 x 2
    ids = [1, 2, 3, *picture, 4, 5, 6, 7, *picture, 8, 9, 10]
    patches = torch.randn(32, 3 * cfg.vision_config.temporal_patch_size * 16)

    def logits(n, pictures, **kwargs):
        x = torch.tensor([ids[:n]])
        with torch.no_grad():
            return model(input_ids=x, attention_mask=torch.ones_like(x), mm_token_type_ids=(x == image).long(),
                         pixel_values=patches[: 16 * pictures], image_grid_thw=torch.tensor([[1, 4, 4]] * pictures),
                         **kwargs).logits[0]

    whole, first = logits(len(ids), 2), logits(13, 1)
    assert torch.allclose(whole[:13], first, atol=1e-5)
    some = torch.tensor([10, 12, 20])
    assert torch.allclose(logits(len(ids), 2, logits_to_keep=some), whole[some], atol=1e-6)

"""Checks to run on a rented machine before anything slow: each guards an assumption later steps rely on.

1. Teacher and student share a vocabulary (Semi-OPD compares their distributions token by token).
2. Both processors turn a camera picture into the same number of tokens (the prompts must line up).
3. The teacher's template ends a prompt with thinking switched off, as Fast-RUA was trained and tested.
4. The student trains on a sample in our format: its loss on a short script is finite and sensible.
5. SAM 3 finds a bowl in a real LIBERO picture, and a scripted episode plays from start to finish.
"""

from __future__ import annotations

from collections.abc import Callable

from .config import StudyConfig
from .render import IMAGE_PAD, PromptRenderer

NO_THINKING = "<think>\n\n</think>\n\n"


def check_vocabulary(cfg: StudyConfig) -> tuple[bool, str]:
    from transformers import AutoTokenizer

    student, teacher = (AutoTokenizer.from_pretrained(m).get_vocab() for m in (cfg.model.student, cfg.model.teacher))
    differing = len(set(student.items()) ^ set(teacher.items()))
    return differing == 0, f"student {len(student)} tokens, teacher {len(teacher)}, {differing} (token, id) pairs differ"


def check_image_tokens(cfg: StudyConfig) -> tuple[bool, str]:
    from PIL import Image

    from .train.modeling import load_processor

    text, picture = f"<|vision_start|>{IMAGE_PAD}<|vision_end|>", Image.new("RGB", (512, 512))
    counts = [load_processor(m)(text=[text], images=[picture], return_tensors="pt")["input_ids"].shape[1] - 2
              for m in (cfg.model.student, cfg.model.teacher)]
    return counts[0] == counts[1], f"a 512x512 picture is {counts[0]} tokens (student), {counts[1]} (teacher)"


def check_template(cfg: StudyConfig) -> tuple[bool, str]:
    text, _ = PromptRenderer(cfg.model.teacher).render([{"role": "user", "content": "hi"}], None)
    return text.endswith(NO_THINKING), f"the prompt ends with {text[-40:]!r}"


def check_training(cfg: StudyConfig) -> tuple[bool, str]:
    import io

    from PIL import Image

    from .data.samples import Sample
    from .train.collate import SampleEncoder, collate
    from .train.modeling import load_student
    from .train.trainer import sft_loss

    picture = io.BytesIO()
    Image.new("RGB", (512, 512), (120, 90, 60)).save(picture, format="JPEG")
    prompt = (f"<|im_start|>user\nLook at the table.<|vision_start|>{IMAGE_PAD}<|vision_end|><|im_end|>\n"
              f"<|im_start|>assistant\n{NO_THINKING}")
    reply = "<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call><|im_end|>"
    model, processor = load_student(cfg.model.student, attn_implementation=cfg.model.attn_implementation)
    encoded = SampleEncoder(processor, max_seq_len=cfg.sft.max_seq_len).encode(
        Sample(episode_id="check", turn=0, prompt=prompt, images=[picture.getvalue()], target=reply))
    inputs, meta = collate([encoded], processor.tokenizer.pad_token_id)
    loss = sft_loss(model, {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}, meta)[0].item()
    return 0 < loss < 10, f"loss {loss:.2f} on {len(encoded.input_ids)} tokens (guessing at random is about 12)"


SCRIPT = """# %% look
found = robot.find('agentview', 'black bowl')
print(len(found), 'bowls')
assert found
# %% move
print(robot.goto(by=(0, 0, 0.03)))
"""


def check_episode(cfg: StudyConfig) -> tuple[bool, str]:
    import tempfile
    from pathlib import Path

    from .rollout import Player
    from .tasks import EpisodeSpec

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "script.py"
        script.write_text(SCRIPT)
        episode = Player(f"script:{script}", cfg.model.teacher, cfg.play)(EpisodeSpec(0, 0))
    errors = [t.error for t in episode.turns if t.error]
    return not errors and episode.meta["steps"] > 0, f"ended with {episode.meta['end']}, script errors: {errors or 'none'}"


def run_checks(cfg: StudyConfig, *, live: bool) -> bool:
    checks: list[tuple[str, Callable]] = [
        ("teacher and student vocabularies match", check_vocabulary),
        ("pictures cost both models the same tokens", check_image_tokens),
        ("the prompt switches thinking off", check_template),
        ("the student's loss on one sample is sensible", check_training),
    ]
    if live:
        checks.append(("a scripted LIBERO episode plays, with SAM 3", check_episode))
    results = []
    for name, check in checks:
        try:
            ok, detail = check(cfg)
        except Exception as exc:  # noqa: BLE001 - report every check, don't stop at the first
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        results.append(ok)
    return all(results)

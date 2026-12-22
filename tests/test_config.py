from pathlib import Path

import pytest

from rua_vlm.config import StudyConfig, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_overrides():
    cfg = load_config(None, ["play.workers=2", "sft.lr=3e-5", "mac.precisions=[4bit]"])
    assert cfg.play.workers == 2 and cfg.sft.lr == pytest.approx(3e-5) and cfg.mac.precisions == ("4bit",)


def test_inherit_and_unknown_keys(tmp_path):
    (tmp_path / "base.yaml").write_text("sft:\n  epochs: 2\n")
    (tmp_path / "child.yaml").write_text("inherit: base.yaml\nsft:\n  lr: 1.0e-4\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg.sft.epochs == 2.0 and cfg.sft.lr == pytest.approx(1e-4)
    (tmp_path / "bad.yaml").write_text("sft:\n  learning_rate: 1\n")
    with pytest.raises(KeyError):
        load_config(tmp_path / "bad.yaml")


def test_the_study_file_agrees_with_the_defaults():
    # study.yaml repeats defaults for readers; a silent difference would be confusing.
    assert load_config(CONFIGS / "study.yaml") == StudyConfig()


def test_the_run_through_never_writes_where_the_real_run_does():
    smoke, study = load_config(CONFIGS / "smoke.yaml"), load_config(CONFIGS / "study.yaml")
    for section, names in {"collect": ["output"], "sft": ["samples", "output"], "eval": ["output"],
                           "distill": ["practice", "scored", "output"]}.items():
        for name in names:
            assert getattr(getattr(smoke, section), name) != getattr(getattr(study, section), name)

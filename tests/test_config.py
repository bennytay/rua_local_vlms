import pytest

from rua_vlm.config import load_config


def test_defaults_and_overrides(tmp_path):
    cfg = load_config(None, ["context.keep_observations=2", "eval.env_seeds=[0]", "sft.lr=3e-5"])
    assert cfg.context.keep_observations == 2
    assert cfg.eval.env_seeds == (0,)
    assert cfg.sft.lr == pytest.approx(3e-5)


def test_inherit_and_unknown_keys(tmp_path):
    (tmp_path / "base.yaml").write_text("sft:\n  epochs: 2\n")
    (tmp_path / "child.yaml").write_text("inherit: base.yaml\nsft:\n  lr: 1.0e-4\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg.sft.epochs == 2.0 and cfg.sft.lr == pytest.approx(1e-4)
    (tmp_path / "bad.yaml").write_text("sft:\n  learning_rate: 1\n")
    with pytest.raises(KeyError):
        load_config(tmp_path / "bad.yaml")


def test_repo_configs_load():
    from pathlib import Path

    for path in Path(__file__).resolve().parents[1].glob("configs/*.yaml"):
        load_config(path)

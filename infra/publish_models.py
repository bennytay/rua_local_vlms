"""Put the trained 2B models on Hugging Face, with the cards in docs/model-cards/.

    python infra/publish_models.py sft=checkpoints/sft semi-opd=checkpoints/semi_opd sft-mlx-8bit=runs/mac/models/8bit

Needs HF_TOKEN with write access. A new page is private until its files are up. Only the files a model needs are
copied: no optimiser or trainer state. The weights are uploaded as they are.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

CARDS = Path(__file__).resolve().parents[1] / "docs" / "model-cards"
WANTED = ("*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json", "chat_template.*",
          "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")
END_OF_TEXT, END_OF_TURN = 248044, "<|im_end|>"


def collect(source: Path, card: Path, out: Path) -> None:
    model = source / "final" if (source / "final").is_dir() else source
    for pattern in WANTED:
        for file in model.glob(pattern):
            (out / file.name).symlink_to(file.resolve())
    if (source / "train_log.jsonl").exists():
        shutil.copy(source / "train_log.jsonl", out)
    # Training saved only <|endoftext|> as the end; replies end with <|im_end|>, so plain `generate` ran on.
    tokens = json.loads((model / "tokenizer.json").read_text())["added_tokens"]
    turn = next(t["id"] for t in tokens if t["content"] == END_OF_TURN)
    path = model / "generation_config.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    (out / path.name).unlink(missing_ok=True)
    (out / path.name).write_text(json.dumps({**settings, "eos_token_id": [turn, END_OF_TEXT]}, indent=2) + "\n")
    shutil.copy(card, out / "README.md")
    shutil.copy(hf_hub_download("Qwen/Qwen3.5-2B", "LICENSE"), out / "LICENSE")


def main(pairs: list[str]) -> None:
    api = HfApi()
    account = api.whoami()["name"]
    for name, _, source in (p.partition("=") for p in pairs):
        repo = f"rua-qwen3.5-2b-{name}"
        with tempfile.TemporaryDirectory() as tmp:
            collect(Path(source), CARDS / f"{repo}.md", Path(tmp))
            print(repo, sorted(p.name for p in Path(tmp).iterdir()), flush=True)
            if not api.repo_exists(f"{account}/{repo}"):
                api.create_repo(f"{account}/{repo}", private=True)
            api.upload_folder(repo_id=f"{account}/{repo}", folder_path=tmp, commit_message="Model, card and licence")
        api.update_repo_settings(f"{account}/{repo}", private=False)
        print(f"https://huggingface.co/{account}/{repo}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else sys.exit(__doc__)

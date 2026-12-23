"""Keep the study's results in a private Hugging Face dataset, so that no pod holds the only copy.

    python infra/runpod/sync.py check   # can the token read SAM 3 and write the results repo?
    python infra/runpod/sync.py up      # results -> repo; unchanged files are not sent again
    python infra/runpod/sync.py down    # repo -> the same paths here
    python infra/runpod/sync.py weights # both models (or those in WEIGHTS) -> the Hugging Face cache

The repo is HF_REPO, or <the token's account>/rua-local-vlms-runs. A step's resumable training state
(checkpoints/*/last) is not saved: it is several times the size of the model.
"""

import os
import sys

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, snapshot_download

KEEP = {"data": ["teacher_runs/**", "practice_runs/**", "scored_samples/**"], "runs": ["**"], "logs": ["*.log"],
        "checkpoints": ["*/final/**", "*/train_log.jsonl"]}


def main(action: str) -> None:
    api = HfApi()
    repo = os.environ.get("HF_REPO") or f"{api.whoami()['name']}/rua-local-vlms-runs"
    if action == "check":
        try:
            get_hf_file_metadata(hf_hub_url("facebook/sam3", "sam3.pt"), token=api.token or True)
        except Exception as exc:  # noqa: BLE001 - any reason means the same to the reader
            raise SystemExit(f"HF_TOKEN can't read facebook/sam3 ({type(exc).__name__}). Use a token from the "
                             "account that was given access, with permission to read gated repos.") from exc
        try:
            api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=b"ok\n", path_in_repo="write_check.txt")
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"HF_TOKEN can't write {repo} ({type(exc).__name__}). It needs write permission.") from exc
        if not api.repo_info(repo, repo_type="dataset").private:
            raise SystemExit(f"{repo} is public; make it private or set HF_REPO")
    elif action == "up":
        for folder, patterns in KEEP.items():
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder, path_in_repo=folder,
                              allow_patterns=patterns)
    elif action == "down":
        snapshot_download(repo, repo_type="dataset", local_dir=".", allow_patterns=[f"{d}/{p}" for d, ps in KEEP.items() for p in ps])
    elif action == "weights":
        for model in os.environ.get("WEIGHTS", "Qwen/Qwen3.5-2B Haodong082399/Fast-RUA-27B-RL").split():
            snapshot_download(model)
    else:
        raise SystemExit(__doc__)
    print(f"results repo: {action} ok")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")

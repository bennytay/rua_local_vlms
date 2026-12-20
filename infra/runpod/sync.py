"""Move run folders between pods through one private Hugging Face dataset repo.

    python infra/runpod/sync.py up   <repo> <local dir>    # uploads to the same relative path
    python infra/runpod/sync.py down <repo> <local dir>
"""

import sys

from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    action, repo, path = sys.argv[1:4]
    path = path.rstrip("/")
    if action == "up":
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=path, path_in_repo=path)
    else:
        snapshot_download(repo, repo_type="dataset", local_dir=".", allow_patterns=[f"{path}/**"])
    print(action, path)


if __name__ == "__main__":
    main()

"""Move run folders between pods through one private Hugging Face dataset repo (STORAGE=hf).

    python infra/runpod/sync.py up   <repo> <local dir>    # uploads to the same relative path
    python infra/runpod/sync.py down <repo> <local dir>
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    action, repo, path = sys.argv[1:4]
    path = path.rstrip("/")
    if action == "up":
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        if Path(path).is_dir():
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=path, path_in_repo=path)
        else:
            api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=path, path_in_repo=path)
    else:  # a folder or a single file, to the same relative path
        snapshot_download(repo, repo_type="dataset", local_dir=".", allow_patterns=[f"{path}/**", path])
    print(action, path)


if __name__ == "__main__":
    main()

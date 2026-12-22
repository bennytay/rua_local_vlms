"""Where Fast-RUA's harness, the LIBERO Python and SAM 3 are, and the harness on `sys.path`.

The harness (github.com/roboterax/Fast-RUA, Apache-2.0) is a pinned checkout, not a copy:
`infra/setup_sim.sh` clones it to third_party/. It is not an installable package, so importing this
module puts it on the path. Every module of ours that needs `rua_harness` imports this one first.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HARNESS = Path(os.environ.get("RUA_HARNESS_ROOT") or REPO / "third_party" / "Fast-RUA" / "harness")

if not (HARNESS / "src" / "rua_harness").is_dir():
    raise ImportError(f"Fast-RUA's harness is not at {HARNESS}: run infra/setup_sim.sh or set RUA_HARNESS_ROOT")
if str(HARNESS / "src") not in sys.path:
    sys.path.insert(0, str(HARNESS / "src"))


@dataclass(frozen=True)
class SimInstall:
    """The simulator's own Python (its packages clash with ours) and the shell file with its settings."""

    python: str
    env_file: str | None

    @classmethod
    def find(cls) -> SimInstall:
        python = os.environ.get("RUA_LIBERO_PYTHON") or str(HARNESS / ".venvs" / "bench-libero" / "bin" / "python")
        env_file = os.environ.get("RUA_LIBERO_ENV") or str(HARNESS / ".bench-data" / "libero-pro" / "env.sh")
        if not Path(python).exists():
            raise FileNotFoundError(f"no LIBERO Python at {python}: run infra/setup_sim.sh or set RUA_LIBERO_PYTHON")
        return cls(python, env_file if Path(env_file).exists() else None)

"""One study episode as the harness sees it: LIBERO played through our simulator server."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from typing import Any

from .harness import REPO, SimInstall

from rua_harness.benches import session as bench  # isort: skip
from rua_harness.benches.libero.session import LiberoSession  # isort: skip

from ..tasks import EpisodeSpec  # isort: skip

SERVER = "rua_vlm.robot.sim_server"


class StudySimServer(bench.SimServer):
    """Starts our server module; the harness only allows its own and leaves our repo off the path."""

    def start(self) -> None:
        ours, theirs = socket.socketpair()
        env = bench.server_env(self.env_file, self.egl_device)
        env["PYTHONPATH"] = f"{env['PYTHONPATH']}:{REPO}"
        with theirs, open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen([self.python, "-m", SERVER, str(theirs.fileno())],
                                         pass_fds=(theirs.fileno(),), env=env, cwd=str(self.log_path.parent),
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        ours.settimeout(self.timeout_s)
        self.sock = ours


class StudySession(LiberoSession):
    def __init__(self, spec: EpisodeSpec, sim: SimInstall):
        super().__init__({"task_name": spec.task_name, "eval_seed": spec.seed}, python=sim.python,
                         env_file=sim.env_file, profile="libero")
        self.spec = spec

    def open_args(self) -> dict[str, Any]:
        return {**super().open_args(), "colour": self.spec.colour}

    def start_server(self, log_path: Path) -> None:
        self.server = StudySimServer(self.server_module, self.python, env_file=self.env_file,
                                     egl_device=self.egl_device, log_path=log_path, timeout_s=self.server_timeout_s)
        self.server.start()

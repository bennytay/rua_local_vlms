"""Simulator sessions. Import concrete sessions from their modules; they need the simulator venv."""

from .session import PrivilegedSession, RobotSession, SessionStatus, ToolResult
from .suites import BENCHMARKS, EpisodeSpec, eval_episodes, get_benchmark

__all__ = ["BENCHMARKS", "EpisodeSpec", "PrivilegedSession", "RobotSession", "SessionStatus", "ToolResult",
           "eval_episodes", "get_benchmark", "make_session"]


def make_session(spec: EpisodeSpec, *, resolution: int = 256, max_actions: int = 200) -> RobotSession:
    """Open the session for an episode spec. `mock` benchmarks need no simulator."""
    if spec.benchmark.startswith("mock"):
        from .mock import MockSession

        return MockSession(seed=spec.init_state * 1009 + spec.task, max_actions=max_actions)
    from .neso_libero import NesoLiberoSession

    return NesoLiberoSession(spec.suite, spec.task, spec.init_state, resolution=resolution, max_actions=max_actions)

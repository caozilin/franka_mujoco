"""Policy boundary used by teleoperation, collection, and benchmarks."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class ActionPolicy(Protocol):
    """Minimal VLA policy interface; implementations may be local or remote."""

    def infer(self, observation: dict[str, Any]) -> np.ndarray: ...

    def reset(self) -> None: ...

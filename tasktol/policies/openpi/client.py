"""Optional OpenPI websocket client adapter.

The dependency is imported lazily so simulation, collection, and non-OpenPI
benchmarks do not need JAX or the OpenPI source tree installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OpenPIClientConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None
    action_key: str = "actions"


class OpenPIWebsocketPolicy:
    """Adapt ``openpi_client.WebsocketClientPolicy`` to ``ActionPolicy``."""

    def __init__(self, config: OpenPIClientConfig = OpenPIClientConfig()) -> None:
        try:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy
        except ImportError as error:
            raise RuntimeError(
                "OpenPI client is not installed. Install or copy "
                "G:/Code/openpi/packages/openpi-client before using this adapter."
            ) from error
        self.config = config
        self._client = WebsocketClientPolicy(
            host=config.host,
            port=config.port,
            api_key=config.api_key,
        )

    @property
    def server_metadata(self) -> dict[str, Any]:
        return dict(self._client.get_server_metadata())

    def infer(self, observation: dict[str, Any]) -> np.ndarray:
        response = self._client.infer(observation)
        if self.config.action_key not in response:
            raise KeyError(
                f"OpenPI response has no {self.config.action_key!r}: {tuple(response)}"
            )
        actions = np.asarray(response[self.config.action_key], dtype=float)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2 or actions.shape[1] < 7:
            raise ValueError("OpenPI actions must have shape [horizon, >=7]")
        return actions

    def reset(self) -> None:
        self._client.reset()


def libero_style_observation(
    joint_position_rad: np.ndarray,
    gripper_position: float,
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    prompt: str,
) -> dict[str, Any]:
    """Build the OpenPI LIBERO-style request used by this two-camera setup."""
    state = np.concatenate((
        np.asarray(joint_position_rad, dtype=np.float32),
        np.asarray((gripper_position,), dtype=np.float32),
    ))
    if state.shape != (8,):
        raise ValueError("Panda OpenPI state must contain seven joints and one gripper value")
    return {
        "observation/state": state,
        "observation/image": np.asarray(main_rgb, dtype=np.uint8),
        "observation/wrist_image": np.asarray(wrist_rgb, dtype=np.uint8),
        "prompt": str(prompt),
    }

"""Policy-only transforms for the documented vla4desk franka_lora_v2 model.

The legacy recordings encode physical metre/radian deltas multiplied by 100.
No simulation/controller implementation is added or changed by this adapter.
"""
from __future__ import annotations

import numpy as np

STORED_MOTION_SCALE = 100.0


def native_observation(observation: dict) -> dict:
    state = np.asarray(observation["observation/state"], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("TaskTol input must contain a finite 7D state")
    result = dict(observation)
    # Original real-robot format: XYZ, rotvec, positive half-width, negative
    # half-width. The original Pi05 config does not condition on these values.
    result["observation/state"] = np.concatenate((state, [-state[6]])).astype(np.float32)
    return result


def physical_actions(stored_actions) -> np.ndarray:
    values = np.asarray(stored_actions, dtype=np.float64)
    if values.shape != (10, 7) or not np.isfinite(values).all():
        raise ValueError("Legacy model must return finite [10,7] stored actions")
    result = values.copy()
    result[:, :6] /= STORED_MOTION_SCALE
    # Both contracts use negative=open, nonnegative=close. Preserve magnitude
    # and sign; do not apply normalization a second time or tune action gains.
    return result


class LegacyFrankaPhysicalPolicy:
    """Adapt the official loaded policy at the observation/action boundary."""
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation, *, noise=None):
        result = dict(self.policy.infer(native_observation(observation), noise=noise))
        result["actions"] = physical_actions(result["actions"])
        return result

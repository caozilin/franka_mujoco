"""Check the policy environment's segment boundary before the IPOPT solve."""
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.robot import find_handles
from tasktol.simulation.robots import get_robot_spec
from tasktol.tasks.phases import ManipulationPhase as Phase
from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED


class PhaseCaptured(Exception):
    pass


@pytest.mark.parametrize("single", [True, False])
def test_release_with_stable_open_fingers(tmp_path, single):
    env = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path, single_semantic_subtask=single,
        tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,
    ))
    env.model = load_scene_model("Blocks", "panda")
    env.handles = find_handles(env.model, get_robot_spec("panda"))
    env.data = mujoco.MjData(env.model)
    env.simulation_backend = PresetSimulationBackend(env.model, env.data, env.handles)
    env._cached_observation = {}
    env._cached_raw = {"rotation": np.eye(3)}
    env.target = SimpleNamespace(position=np.zeros(3), rotation=np.eye(3))
    env._decode_policy_prediction = Mock(return_value=None)
    env._activate_tolerance_phase = Mock(side_effect=PhaseCaptured)

    def observe(closed):
        fingers = env.simulation_backend.phase_classifier.qpos_ids
        env.data.qpos[fingers] = 0.025 if closed else 0.04
        with pytest.raises(PhaseCaptured):
            env.step(np.array([0., 0., 0., 0., 0., 0., 1. if closed else -1.]))
        args, kwargs = env._activate_tolerance_phase.call_args
        return args[0], kwargs["semantic_changed"]

    assert observe(False) == (Phase.PREGRASP, False)
    assert observe(True) == (Phase.GRASP, False)
    for _ in range(4):
        state = observe(True)
    assert state == (Phase.POSTGRASP, False)
    assert observe(False) == (Phase.RELEASE, False)
    tail = [observe(False) for _ in range(10)]
    if single:
        assert tail == [(Phase.RELEASE, False)] * 10
        assert env._active_subtask_index == 0
    else:
        assert tail.count((Phase.PREGRASP, True)) == 1
        assert tail[-1] == (Phase.PREGRASP, False)
        assert env._active_subtask_index == 1
    assert observe(True) == (Phase.GRASP, False)

import json
from pathlib import Path

import numpy as np
import pytest

from tasktol.policies.openpi.legacy_franka import (
    LegacyFrankaPhysicalPolicy, native_observation, physical_actions,
)
from tasktol.benchmark.openpi_services import ManagedOpenPIServices, OpenPIServiceConfig


def test_observation_mapping_preserves_inputs_and_finger_sign():
    state=np.array([.3,0,.8,np.pi,0,0,.04],dtype=np.float32)
    obs={"observation/state":state,"prompt":"test"}
    result=native_observation(obs)
    np.testing.assert_array_equal(result["observation/state"][:7],state)
    assert result["observation/state"][7]==pytest.approx(-.04)
    assert obs["observation/state"].shape==(7,)
    assert result["prompt"]=="test"


def test_stored_actions_are_decoded_once_and_gripper_is_preserved():
    source=np.ones((10,7));source[0,6]=-1
    result=physical_actions(source)
    np.testing.assert_array_equal(result[:,:6],np.full((10,6),.01))
    np.testing.assert_array_equal(result[:,6],source[:,6])
    np.testing.assert_array_equal(source[:,:6],np.ones((10,6)))


@pytest.mark.parametrize("value", [np.zeros((16,7)), np.full((10,7),np.nan),np.zeros((10,8))])
def test_invalid_action_contract_is_rejected(value):
    with pytest.raises(ValueError):physical_actions(value)


def test_policy_keeps_exact_explicit_noise_and_timing():
    class Fake:
        def infer(self,obs,*,noise):
            assert obs["observation/state"].shape==(8,)
            assert noise is expected
            return dict(actions=np.ones((10,7)),policy_timing={"infer_ms":1})
    expected=np.zeros((10,32))
    result=LegacyFrankaPhysicalPolicy(Fake()).infer({"observation/state":np.zeros(7)},noise=expected)
    assert result["actions"][0,0]==pytest.approx(.01)
    assert result["policy_timing"]=={"infer_ms":1}


def test_custom_policy_launcher_uses_same_owned_lifecycle_and_identity(tmp_path):
    config=OpenPIServiceConfig(gpu_ids=(0,),openpi_root="/openpi",policy_config="legacy",checkpoint="/old/20000",
        server_entrypoint="/project/serve_legacy_franka.py")
    manager=ManagedOpenPIServices(config,tmp_path)
    command,_,_=manager.launch_command(0,0)
    script=json.loads(command[-1])
    assert script[0]==config.server_entrypoint
    assert "--tasktol-run-id" in script and manager.run_id in script
    assert config.model_identity["server_entrypoint"]==config.server_entrypoint
    default=OpenPIServiceConfig(gpu_ids=(0,),openpi_root="/openpi",policy_config="normal",checkpoint="/normal")
    assert "server_entrypoint" not in default.model_identity

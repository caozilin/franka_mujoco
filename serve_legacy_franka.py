"""Serve the supplied real-data checkpoint through the standard owned manager.

Only the policy protocol is adapted. All simulation and evaluation still use
tasktol.benchmark's registered tasks and its existing formal shared backend.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

from tasktol.policies.openpi.legacy_franka import LegacyFrankaPhysicalPolicy

EXPECTED_ASSET = "caozilin/my_franka_dataset"
EXPECTED_NORM = "137e48bb172126ebb3028975ec37edcddf4143968ebcbd810ebb877273937c39"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tasktol-run-id", required=True)
    parser.add_argument("mode", choices=("policy:checkpoint",))
    parser.add_argument("--policy.config", dest="config", required=True)
    parser.add_argument("--policy.dir", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--policy.asset-id", dest="asset", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    if args.host != "127.0.0.1" or args.config != "pi05_franka_lora" or args.asset != EXPECTED_ASSET:
        raise ValueError("This audited launcher is restricted to the legacy Franka policy on loopback")
    project = Path(__file__).resolve().parent
    openpi = project.parent / "openpi"
    expected = openpi/"checkpoints/pi05_franka_lora/franka_lora_v2/20000"
    if args.checkpoint.resolve() != expected.resolve():
        raise ValueError("Unexpected checkpoint for the audited legacy contract")
    norm = args.checkpoint/"assets"/args.asset/"norm_stats.json"
    if hashlib.sha256(norm.read_bytes()).hexdigest() != EXPECTED_NORM:
        raise ValueError("Legacy normalization does not match native inference audit")
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training.config import get_config
    metadata_path=openpi/"data/wandb_exports/openpi_2026-10-26/runs/franka_lora_v2__9l6k3xsb/metadata.json"
    training=json.loads(metadata_path.read_text())["config"]
    assert training["name"]==args.config and training["data"]["repo_id"]==args.asset
    base=get_config("pi05_libero")
    cfg=dataclasses.replace(base,name=args.config,model=Pi0Config(**training["model"]),
        data=dataclasses.replace(base.data,repo_id=args.asset,
            extra_delta_transform=training["data"]["extra_delta_transform"],
            assets=dataclasses.replace(base.data.assets,asset_id=args.asset)))
    assert cfg.model.action_horizon==10 and cfg.model.action_dim==32 and not cfg.model.discrete_state_input
    native=create_trained_policy(cfg,args.checkpoint)
    policy=LegacyFrankaPhysicalPolicy(native)
    metadata=dict(policy_config=args.config,checkpoint_path=str(args.checkpoint),asset_id=args.asset,
        server_entrypoint=str(Path(__file__).resolve()),tasktol_run_id=args.tasktol_run_id,
        tasktol_sampling=dict(version=1,action_horizon=10,action_dim=32),
        evaluation_domain="real_robot_trained_policy_on_unseen_TaskTol_simulation_tasks",
        state_enabled=False,native_state_dim=8,runtime_state_dim=7,
        norm_stats_sha256=EXPECTED_NORM,
        motion_conversion="first6 physical metre/radian deltas = native unnormalized stored output /100; gripper sign preserved",
        training_config_source_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest())
    logging.info("Legacy cross-domain serving identity: %s",json.dumps(metadata))
    WebsocketPolicyServer(policy,host=args.host,port=args.port,metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()

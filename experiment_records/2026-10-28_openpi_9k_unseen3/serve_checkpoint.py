"""Load the audited checkpoint with its explicit asset ID using OpenPI APIs.

The server checkout's serve_policy.py does not expose asset-id. This launcher
only supplies that runtime configuration; model loading and websocket serving
remain the existing OpenPI implementations. Bind loopback and use SSH forwarding.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path


def serving_config(config, repo_id: str, checkpoint: Path):
    return replace(config, data=replace(
        config.data, repo_id=repo_id,
        assets=replace(config.data.assets, asset_id=repo_id,
                       assets_dir=str(checkpoint / "assets")),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--config", default="pi05_tasktol_mix20_4xloss_7gpu_9k")
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--expected-stats-sha256", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    stats = args.checkpoint / "assets" / args.repo_id / "norm_stats.json"
    digest = hashlib.sha256(stats.read_bytes()).hexdigest()
    if digest != args.expected_stats_sha256:
        raise RuntimeError("Checkpoint normalization hash does not match audited training data")

    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training.config import get_config

    config = serving_config(get_config(args.config), args.repo_id, args.checkpoint)
    policy = create_trained_policy(config, args.checkpoint)
    metadata = dict(policy.metadata or {}, policy_config=args.config,
                    checkpoint_path=str(args.checkpoint), asset_id=args.repo_id,
                    norm_stats_sha256=digest)
    logging.info("Audited serving identity: %s", json.dumps(metadata))
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port,
                          metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()

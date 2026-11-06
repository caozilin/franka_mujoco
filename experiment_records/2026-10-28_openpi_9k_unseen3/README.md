# 9k checkpoint / unseen seeds / predicted tolerance

- Server: GPU 0 only, final audited `potpost001_dsp16_20261027/9000` checkpoint.
- 25 Panda training tasks, 3 held-out domain seeds per task, all environment
  randomization enabled. Check seeds against all 2500 training manifest entries.
- Formal local `benchmark_openpi.py --all-training-tasks` execution, sharing
  the maintained simulation backend, controller, rendering and evaluator.
- Model-predicted directional tolerance, current default stage-local EMA 0.25,
  no oracle and no constant full-30 substitution. Default replan interval 10,
  source rendering resolution and dataset-derived episode deadline unchanged.
- The remote OpenPI checkout lacks the documented `--policy.asset-id` option.
  `serve_checkpoint.py` minimally supplies `data.repo_id` and `assets.asset_id`
  to existing `create_trained_policy`, verifies the audited stats hash, and
  invokes existing `WebsocketPolicyServer`. No model/transform code is changed.
- Server binds loopback port 8019, reached through an SSH local-only tunnel.
- Local output: `analysis_results/openpi_9k_unseen3_dr_policy_20261028`.
  `plan.json` records exact seeds and manifest hashes before execution.
  Standard suite/task summaries, rollout JSON and dual videos retain evidence.

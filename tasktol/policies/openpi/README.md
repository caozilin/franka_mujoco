# OpenPI client

`clientlib/` is a locally maintained copy of the complete runtime source from
`G:/Code/openpi/packages/openpi-client`. It includes websocket transport,
NumPy MessagePack serialization, image preprocessing, action-chunk handling,
and the generic agent/environment runtime.

`client.py` maps this project's seven-dimensional EE-pose/gripper observation
and validates the returned chunk dictionary. It supports both the conventional
`actions`-only result and the complete `pi05_franka_mujoco_joint16` result:

```text
actions             [horizon, 7]
stage_target_pose   [horizon, 3]  base-frame continuous rotation vector
tolerance_frame     [horizon, 3]  base-frame continuous rotation vector
rotation_tolerance  [horizon, 6]  non-negative radians in [Rx-, Rx+, Ry-, Ry+, Rz-, Rz+] magnitude order
```

All four arrays are kept row-aligned when the benchmark consumes only part of
an action chunk. The project no longer imports an externally installed `openpi_client`
package. See `UPSTREAM.md` for provenance and update instructions, and
`../../benchmark/README.md` for the offscreen rollout client.

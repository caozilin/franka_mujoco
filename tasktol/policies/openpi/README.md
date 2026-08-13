# OpenPI client

`clientlib/` is a locally maintained copy of the complete runtime source from
`G:/Code/openpi/packages/openpi-client`. It includes websocket transport,
NumPy MessagePack serialization, image preprocessing, action-chunk handling,
and the generic agent/environment runtime.

`client.py` maps this project's seven-dimensional EE-pose/gripper observation
and validates the returned chunk dictionary. It supports both the conventional
`actions`-only result and the complete `pi05_franka_mujoco_joint19` result:

```text
actions             [horizon, 7]
stage_target_pose   [horizon, 6]  first two columns of the target rotation matrix
rotation_tolerance  [horizon, 6]  raw radians in [Rx-, Rx+, Ry-, Ry+, Rz-, Rz+] magnitude order
```

The adapter preserves the raw model arrays and verifies that each 6D pose is
non-degenerate. The benchmark runtime applies Gram-Schmidt to restore a 3x3
rotation, clips the six directional tolerances independently to `[0, maximum]`,
and applies a stage-local EMA (`new=0.25`, `old=0.75`) to pose and tolerance in
Pre-grasp/Post-grasp. It then derives the tolerance frame deterministically
from the filtered target with `box_tolerance_frame`; the frame is neither
stored in LeRobot nor predicted by the network.

All three returned arrays are kept row-aligned when the benchmark consumes only part of
an action chunk. The project no longer imports an externally installed `openpi_client`
package. See `UPSTREAM.md` for provenance and update instructions, and
`../../benchmark/README.md` for the offscreen rollout client.

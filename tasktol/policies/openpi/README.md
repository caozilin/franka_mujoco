# OpenPI client

`clientlib/` is a locally maintained copy of the complete runtime source from
`G:/Code/openpi/packages/openpi-client`. It includes websocket transport,
NumPy MessagePack serialization, image preprocessing, action-chunk handling,
and the generic agent/environment runtime.

`client.py` maps this project's seven-dimensional EE-pose/gripper observation
and validates the returned chunk dictionary. It supports both the conventional
`actions`-only result and the complete `pi05_franka_mujoco_joint15` result:

```text
actions               [horizon, 7]
tolerance_frame_code  [horizon, 2]  [cos(phi), sin(phi)] horizontal heading
rotation_tolerance    [horizon, 6]  raw radians in [Rx-, Rx+, Ry-, Ry+, Rz-, Rz+] magnitude order
```

The adapter preserves the raw model arrays. The benchmark normalizes valid
heading codes, reuses the last valid code within a stage (canonical `[1, 0]`
at stage entry), constructs the gravity-aligned frame, and applies the existing
stage-local SO(3) EMA. Bounds are clipped independently to `[0, 30 deg]` before
their Euclidean EMA.

All three returned arrays are kept row-aligned when the benchmark consumes only part of
an action chunk. The project no longer imports an externally installed `openpi_client`
package. See `UPSTREAM.md` for provenance and update instructions, and
`../../benchmark/README.md` for the offscreen rollout client.

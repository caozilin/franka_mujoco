# OpenPI client

`clientlib/` is a locally maintained copy of the complete runtime source from
`G:/Code/openpi/packages/openpi-client`. It includes websocket transport,
NumPy MessagePack serialization, image preprocessing, action-chunk handling,
and the generic agent/environment runtime.

`client.py` maps this project's seven-dimensional EE-pose/gripper observation
and validates the returned chunk dictionary. It supports both the conventional
`actions`-only result and the 7+6 TaskTol result:

```text
actions               [horizon, 7]
rotation_tolerance    [horizon, 6]  raw radians in [Rx-, Rx+, Ry-, Ry+, Rz-, Rz+] magnitude order
```

The adapter preserves the raw model arrays. The shared execution backend
constructs the gravity-aligned tolerance frame from the action-integrated
nominal EE orientation every control cycle. Bounds are clipped independently
to `[0, 30 deg]` before their stage-local Euclidean EMA. Grasp and Release
remain fully Specific.

Both returned arrays stay row-aligned when the benchmark consumes part of an
action chunk. The 13 values are sent as these two fields, not as a packed
`actions[horizon, 13]` array. Obsolete `tolerance_frame_code`, `tolerance_frame`
and `stage_target_pose` predictions are rejected. The OpenPI server's output
transform and checkpoint must match this 7+6 contract; old joint15 checkpoints
require migration on the OpenPI side.

New source datasets use schema 8.0 and contain no stage-frame targets. Base
collection writes the seven-dimensional actions and synchronized RGB first;
`tasktol.data.tolerance_labels.load_rotation_tolerance` resolves the later
`tolerance_labels.json` into aligned `[N,6]` supervision. Missing labels remain
unlabeled. See `../../data/DATASET_FORMAT_ZH.md` for the annotation interface.

The project no longer imports an externally installed `openpi_client`
package. See `UPSTREAM.md` for provenance and update instructions, and
`../../benchmark/README.md` for the offscreen rollout client.

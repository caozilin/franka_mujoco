# Fixed-Home reachability maps

The maps target Panda, xArm7, and UR5e in `Empty workspace`, with each
end-effector rotation fixed to that robot's Home rotation. The domain covers the complete nominal
tabletop AABB, extends another `20 cm` beyond all four XY edges, and spans from
`10 cm` below to `30 cm` above the tabletop surface. It is independent of grasp
or placement stages. Safe configurations have badness zero. Pose residual, singularity, joint
limits, and self-collision barriers increase badness without an upper clamp.

Build one adaptive map (choose `panda`, `xarm7`, or `ur5e`):

```powershell
uv run python tools/build_reachability_map.py --robot xarm7
```

The default adaptive resolution is 5 cm, 2.5 cm, and 1 cm. A conservative
serial-chain reach bound directly labels targets beyond maximum extension.
Uniformly unreachable cells remain coarse; only workspace boundaries and poor
reachable cells are refined. Generated maps are written to `assets/reachability/`.

Inspect a map interactively in the empty MuJoCo scene:

```powershell
uv run python tools/view_reachability_map.py assets/reachability/panda_table_home_v1.npz
```

Green points are reachable, yellow/red points are increasingly bad reachable
configurations, and purple points are unreachable. Add `--snapshot output.png`
for an offscreen image.

The separate workspace-boundary surface is available for Panda, xArm7 and
UR5e. Build each robot's dense 2 mm fixed-Home-rotation IK surface with:

```powershell
uv run python tools/build_workspace_boundary_surface.py --robot panda
uv run python tools/build_workspace_boundary_surface.py --robot xarm7
uv run python tools/build_workspace_boundary_surface.py --robot ur5e
```

The default Z range includes the table domain randomizer's full `-3 cm` to
`+3 cm` vertical translation. To upgrade an existing surface without
recomputing its nominal slices, run:

```powershell
uv run python tools/build_workspace_boundary_surface.py --robot panda --extend-existing-for-table-randomization
```

This retains every existing 2 mm slice and computes only the missing slices
below and above it. The command is idempotent once the requested range exists.

Each surface covers the far 50 cm of the physical table and the central 90% of
its Y length. Its Z range is measured from all 45 size/orientation variants of
the 15 Geometric Basis Tasks. The UI's **3D boundary surface** overlay automatically
loads the selected robot. **Workspace boundary** moves only the pickup object;
the Post-grasp plate or white region remains nominal.

The boundary factor uses one physical scale for every robot and height:
`signed offset = (factor - 1) * 0.50 m`. Factor 1 lies on the IK curve, 1.1 is
5 cm outward, and 0.9 is 5 cm inward. The UI and benchmark accept a
minimum/maximum in `[0, 2]` and sample uniformly per episode. Offset curves are
clipped to the legal rectangle. The complete current collision footprint, not
only the body centre, must remain inside both it and the tabletop; exact edge
contact is allowed.

Use map-guided placement in the interactive worker, collector, or benchmark:

```powershell
uv run python main.py --scene Blocks --placement-difficulty 0.8
uv run python collect_dataset.py --robot panda --episodes 5 --placement-difficulty 0.8
uv run python benchmark_openpi.py "Blue block -> plate" 5 --placement-difficulty 0.8
```

Difficulty zero is an exact no-op and preserves legacy seeded layouts. A
positive value supports all three robots' two Blocks pick/place tasks. It fixes
the selected source yaw to the Home-compatible top-grasp yaw, chooses either
the grasp or placement endpoint deterministically from the episode seed, and
keeps the object at its physical tabletop Z while querying the nearest map
slice.

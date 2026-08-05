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

The normal `main.py` UI also has a **Reachability map** checkbox beside the
task status. Enable it to overlay a spatially uniform point cloud and the exact
cyan domain box in the main MuJoCo viewer. The map is loaded lazily.

The UI's **Domain randomization** switch is off by default. In that state the
layout seed still changes object layouts, while camera, table, and lighting use
their seed `-1` baseline. **Boundary unreachable** is also off by default. When
enabled for a Blocks pickup task, the table remains at seed `-1` and only that
task's pickup object is moved so its Home-orientation grasp endpoint lies within
`+/-2 cm` of a reachable/unreachable map boundary.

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

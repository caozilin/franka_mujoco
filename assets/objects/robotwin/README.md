# RoboTwin-OD assets

Selected rigid assets converted from the MIT-declared
[RoboTwin 2.0 dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0).
Keep the upstream dataset and paper attribution when redistributing these
derived files.

The converter in `tools/import_robotwin_rigid.py` applies each instance's
annotated scale, maps RoboTwin's Y-up coordinates to MuJoCo Z-up coordinates,
places the collision bottom at zero, preserves the visual UV texture, exports
each convex collision part separately, and converts annotated contact and
functional frames into the resulting object coordinates.

The original downloaded GLBs live under the ignored
`assets/objects/robotwin_source/` directory.

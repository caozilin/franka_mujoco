# RoboCasa saucepan assets

This directory contains six representative `saucepan_with_lid` assets selected
from RoboCasa: `Saucepan002`, `003`, `004`, `006`, `008`, and `013`. Each pot
keeps its matching, independently simulated lid, textured visual meshes, and
original convex-decomposed collision meshes.

The source assets are from the
[RoboCasa object library](https://robocasa.ai/docs/build/html/assets/objects.html)
and are distributed under the RoboCasa asset license (CC BY 4.0). RoboCasa is
available at <https://github.com/robocasa/robocasa>.

The project integration scales all geometry to 50%, assigns explicit simulation
masses and contact parameters, and records stable seated poses for the lids.
Regenerate this subset with:

```powershell
uv run python tools/prepare_robocasa_saucepans.py --archive PATH_TO_OBJECTS_LIGHTWHEEL_ZIP
```

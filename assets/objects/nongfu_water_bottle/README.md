# Nongfu-style 550 mL water bottle

This simulation asset uses a purpose-built lightweight lathed PET shell rather
than a third-party mesh. Its approximate dimensions are 227 mm tall by 64 mm
maximum diameter, with a 560 g full-bottle mass.

- `bottle_shell.obj`: transparent visual shell generated from a radial profile.
- `label_sleeve.obj`: open UV sleeve so the label does not texture the end caps.
- `nongfu_label.png`: project-local generated packaging texture.
- `model.xml`: visual materials plus simplified convex contact geometry.

The detailed meshes are visual-only. Three primitive collision geoms provide
stable grasping and inexpensive contact computation. Regenerate both OBJ files
with:

```powershell
uv run python tools/generate_nongfu_bottle_mesh.py
```

# Chinese water-bottle asset library

![Six bottle variants](preview.png)

The folder contains three common Chinese single-serve water bottles, each in
branded and label-removed variants. Dimensions are represented directly in
metres with no runtime mesh scaling.

| Folder | Nominal size | Approx. model dimensions | Full mass |
| --- | ---: | ---: | ---: |
| `nongfu_550` | 550 mL | 227 x 64 mm | 0.56 kg |
| `cestbon_555` | 555 mL | 225 x 65 mm | 0.565 kg |
| `ganten_570` | 570 mL | 238 x 68 mm | 0.58 kg |

The Nongfu and C'estbon dimensions follow commonly published retail-package
measurements. Ganten publicly identifies the 570 mL capacity but does not
publish manufacturing dimensions, so its outline is reconstructed from
product-image proportions and volume. These are manipulation-grade 1:1 assets,
not manufacturer CAD or metrology-grade digital twins.

Every detailed shell and label sleeve is visual-only. Primitive contact shapes
keep grasping stable and inexpensive. The `*_bare` bodies use the exact same
geometry, cap, mass and collision parameters as their branded counterparts and
only omit the label sleeve.

Regenerate all OBJ files with:

```powershell
uv run python tools/generate_water_bottle_meshes.py
```

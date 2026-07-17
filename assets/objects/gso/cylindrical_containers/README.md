# Cylindrical container scan assets

This scene combines eight Google Scanned Objects with two YCB cans. Alongside
the original allergen-free and probiotic bottles, the GSO selection contains
`5_HTP`, `Borage_GLA240Gamma_Tocopherol`,
`Black_Elderberry_Syrup_54_oz_Gaia_Herbs`, `Pet_Dophilus_powder`,
`Beta_Glucan` and `Bifidus_Balance_FOS`. The YCB asset directory supplies the
short tuna can and tomato can. The former mustard and bleach-cleanser objects
were removed because they were the two largest entries in this scene.

Each GSO directory contains a normalized `visual.obj`, a 1024 px `albedo.png`,
and `metadata.json`. Visual scans are collision-free; the scene XML provides
simple hidden contacts for stable real-time manipulation.

Regenerate the GSO assets with:

```powershell
uv run python tools/prepare_gso_cylinders.py
```

Source assets are from [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/)
through the [MuJoCo conversion repository](https://github.com/kevinzakka/mujoco_scanned_objects).
The GSO OBJ and PNG assets are CC BY 4.0. The YCB provenance is documented in
`assets/objects/ycb/README.md`.

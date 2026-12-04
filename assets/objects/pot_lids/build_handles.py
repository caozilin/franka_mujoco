"""Rebuild photo-style lids and the compact bridge's matching contact shapes.

Run from any directory with the project's Python environment. Generated OBJ
files contain explicit smooth normals and continuous, gently warped wood UVs.
The bridge has filleted trapezoidal inner/outer outlines and rolled edges; its
round wooden mounting puck and the round knob use smooth turned profiles.
Only the visual surfaces are tessellated: the open bridge still uses separate
convex contact pieces, never the convex hull of the entire handle/window.
The bridge has 50% more volume than the previous 55%-scale handle, uniformly
scaled about its glass mounting plane: approximately 46 mm wide and 34 mm high.
The round knob and both lid diameters are unchanged.
Both lids use one flat cylindrical contact envelope for the glass/metal plate.
This retains the full outer radius and thickness without segmented underside
edges that can interlock with the pot wall. Transparent visuals stay separate.
"""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parent
BRIDGE_SCALE = .55 * 1.5 ** (1. / 3.)
BRIDGE_MOUNT_Z = .0016
BRIDGE_BAR_CENTER_Z = BRIDGE_MOUNT_Z + (.0472 - BRIDGE_MOUNT_Z) * BRIDGE_SCALE
BRIDGE_BAR_HALF_SIZE = np.array((.024, .0064, .0064)) * BRIDGE_SCALE
BRIDGE_BASE_MASS = .003 * BRIDGE_SCALE**3 / .52


def compact_bridge_points(points):
    points = np.asarray(points, dtype=float).copy()
    points *= BRIDGE_SCALE
    points[:, 2] += BRIDGE_MOUNT_Z * (1. - BRIDGE_SCALE)
    return points


class Surface:
    def __init__(self):
        self.vertices = []
        self.faces = []

    def ring(self, points):
        start = len(self.vertices)
        self.vertices.extend(points)
        return np.arange(start, len(self.vertices))

    def join(self, a, b):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            self.faces.extend(((a[i], a[j], b[j]), (a[i], b[j], b[i])))

    def obj(self):
        import trimesh

        mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        mesh.fix_normals()
        vertices = np.asarray(mesh.vertices)
        lines = ["# Photo-style wood-effect lid handle; metres, Z up."]
        lines.extend("v %.9f %.9f %.9f" % tuple(p) for p in vertices)
        # Readably broad, diagonal flowing grain, continuous across all parts.
        # The existing beech photograph remains the only bitmap texture.
        for x, y, z in vertices:
            u = .48 + .7 * x + 1.1 * z + .012 * math.sin(55 * z + 28 * x)
            v = .50 + 2.3 * y + 1.2 * z
            lines.append("vt %.8f %.8f" % (u, v))
        lines.extend("vn %.8f %.8f %.8f" % tuple(p) for p in mesh.vertex_normals)
        for face in mesh.faces:
            lines.append("f " + " ".join(f"{i+1}/{i+1}/{i+1}" for i in face))
        return "\n".join(lines) + "\n"


def rounded_polygon(points, cut, steps=12):
    """Quadratic fillets on a CCW convex outline, without hard corner seams."""
    p = np.asarray(points, dtype=float)
    result = []
    for i, corner in enumerate(p):
        before, after = p[i-1] - corner, p[(i+1) % len(p)] - corner
        a = corner + before / np.linalg.norm(before) * cut
        b = corner + after / np.linalg.norm(after) * cut
        for t in np.linspace(0., 1., steps, endpoint=False):
            result.append((1-t)**2 * a + 2*t*(1-t)*corner + t*t*b)
    return np.asarray(result)


def inset_outline(points, distance):
    before = points - np.roll(points, 1, axis=0)
    after = np.roll(points, -1, axis=0) - points
    before /= np.linalg.norm(before, axis=1)[:, None]
    after /= np.linalg.norm(after, axis=1)[:, None]
    n1 = np.column_stack((-before[:, 1], before[:, 0]))
    n2 = np.column_stack((-after[:, 1], after[:, 0]))
    bisector = n1 + n2
    return points + distance * bisector / np.sum(bisector * n1, axis=1)[:, None]


def bridge():
    outer = rounded_polygon(((-.036, .0075), (.036, .0075),
                             (.028, .0536), (-.028, .0536)), .006)
    inner = rounded_polygon(((-.022, .017), (.022, .017),
                             (.017, .0415), (-.017, .0415)), .0035)
    surface = Surface()
    # Quarter-circle edge rolls, then the straight thickness, then rear roll.
    depth, bevel = .0064, .0016
    sections = []
    for angle in np.linspace(0., math.pi/2, 7):
        sections.append((-depth + bevel*(1-math.cos(angle)),
                         bevel*(1-math.sin(angle))))
    sections += [(-y, d) for y, d in reversed(sections)]
    loops = []
    for outline, sign in ((outer, 1), (inner, -1)):
        rings = []
        for y, amount in sections:
            p = inset_outline(outline, sign*amount)
            rings.append(surface.ring([(x, y, z) for x, z in p]))
        for a, b in zip(rings, rings[1:]):
            surface.join(a, b)
        loops.append(rings)
    surface.join(loops[0][0], loops[1][0])
    surface.join(loops[0][-1], loops[1][-1])
    surface.vertices = compact_bridge_points(surface.vertices).tolist()
    return surface


def lathe(profile, *, ellipse=1., samples=128):
    """Smooth turned profile; caps use separate rings for clean flat shading."""
    surface = Surface()
    rings = []
    angles = np.linspace(0., 2*math.pi, samples, endpoint=False)
    for radius, z in profile:
        rings.append(surface.ring([(radius*math.cos(a), ellipse*radius*math.sin(a), z)
                                   for a in angles]))
    for a, b in zip(rings, rings[1:]):
        surface.join(a, b)
    for ring, z in ((rings[0], profile[0][1]), (rings[-1], profile[-1][1])):
        # Reuse boundary vertices so the mesh remains watertight. The tightly
        # sampled edge profile carries the rounded transition into the cap.
        center = surface.ring([(0., 0., z)])[0]
        for i in range(samples):
            surface.faces.append((center, ring[i], ring[(i+1) % samples]))
    return surface


def build():
    visuals = {
        "wood_bridge_refined": bridge(),
        "wood_bridge_base_refined": lathe([
            (.0345, .0016), (.0360, .0020), (.0366, .0027),
            (.0368, .0034), (.0368, .0078), (.0366, .0087),
            (.0363, .0094), (.0350, .0106), (.0335, .0110)]),
        "wood_knob_refined": lathe([
            (.0120, .0016), (.0128, .0020), (.0135, .0030),
            (.0138, .0045), (.0136, .007), (.0137, .011),
            (.0142, .015), (.0151, .0184),
            (.0162, .022), (.0175, .0265), (.0188, .031),
            (.0196, .0338), (.0200, .0350), (.0199, .0360),
            (.0194, .0369), (.0185, .0375), (.0174, .0376)]),
    }
    base = visuals["wood_bridge_base_refined"]
    base.vertices = compact_bridge_points(base.vertices).tolist()
    for name, surface in visuals.items():
        (ROOT / f"{name}.obj").write_text(surface.obj())

    path = ROOT / "model.xml"
    # Update only the bridge's visual/contact dimensions and grasp reference.
    # This is a deterministic asset-generation mechanical rewrite.
    tree = ET.parse(path)
    root = tree.getroot()
    asset = root.find("asset")
    material = asset.find("material[@name='pot_lid_wood']")
    material.set("texrepeat", "1 1")
    material.set("rgba", "1 .94 .84 1")
    material.set("specular", ".25")
    material.set("shininess", ".30")
    for name in visuals:
        if asset.find(f"mesh[@name='{name}']") is None:
            ET.SubElement(asset, "mesh", name=name,
                          file=f"assets/objects/pot_lids/{name}.obj")
    old_neck = asset.find("mesh[@name='wood_knob_neck_refined']")
    if old_neck is not None:
        asset.remove(old_neck)
    for prefix, radius in (("teleop_pot_lid", .09167),
                           ("teleop_pot_lift_lid", .0824)):
        body = root.find(f"worldbody/body[@name='{prefix}']")
        for geom in list(body.findall("geom")):
            if geom.get("name", "").startswith(f"{prefix}_rim_collision_"):
                body.remove(geom)
        glass = body.find(f"geom[@name='{prefix}_glass']")
        glass.set("contype", "0")
        glass.set("conaffinity", "0")
        glass.set("mass", "0")
        collision = body.find(f"geom[@name='{prefix}_plate_collision']")
        if collision is None:
            collision = ET.SubElement(body, "geom", name=f"{prefix}_plate_collision")
        collision.attrib.update(type="cylinder", size=f"{radius} .0032",
            pos="0 0 0", mass=".06656", rgba="0 0 0 0", group="3",
            friction="1.5 .01 .001", contype="1", conaffinity="1")
    bridge_body = root.find("worldbody/body[@name='teleop_pot_lift_lid']")

    def values(array):
        return " ".join(f"{value:.9g}" for value in array)

    mounting_offset = BRIDGE_MOUNT_Z * (1. - BRIDGE_SCALE)
    for side in ("left", "right"):
        mesh = asset.find(f"mesh[@name='wood_bridge_lid_post_{side}']")
        mesh.set("scale", values((BRIDGE_SCALE,) * 3))
        post = bridge_body.find(f"geom[@name='teleop_pot_lift_lid_handle_{side}']")
        post.set("pos", values((0., 0., mounting_offset)))
        post.set("mass", f"{.00618 * BRIDGE_SCALE**3:.9g}")
    base = bridge_body.find("geom[@name='teleop_pot_lift_lid_handle_base']")
    # The puck is convex, so its smooth turned mesh can also be the exact
    # contact shape. It is round in XY, not an ellipse seen from one camera.
    base.set("type", "mesh")
    base.set("mesh", "wood_bridge_base_refined")
    base.attrib.pop("size", None)
    base.set("pos", "0 0 0")
    base.set("mass", f"{BRIDGE_BASE_MASS:.9g}")
    bar = bridge_body.find("geom[@name='teleop_pot_lift_lid_handle_bar']")
    bar.set("pos", values((0., 0., BRIDGE_BAR_CENTER_Z)))
    bar.set("size", values(BRIDGE_BAR_HALF_SIZE))
    bar.set("mass", f"{.01792 * BRIDGE_SCALE**3:.9g}")
    site = bridge_body.find("site[@name='teleop_pot_lift_lid_grasp_site']")
    site.set("pos", values((0., 0., BRIDGE_BAR_CENTER_Z)))
    site.set("size", values(BRIDGE_BAR_HALF_SIZE))
    for body_name, pairs in (
        ("teleop_pot_lid", (("knob", "wood_knob_refined"),)),
        ("teleop_pot_lift_lid", (("handle_base", "wood_bridge_base_refined"),
                                  ("handle_bar", "wood_bridge_refined"))),
    ):
        body = root.find(f"worldbody/body[@name='{body_name}']")
        for suffix, name in pairs:
            source = body.find(f"geom[@name='{body_name}_{suffix}']")
            if body.find(f"geom[@name='{body_name}_{suffix}_visual']") is None:
                ET.SubElement(body, "geom", name=f"{body_name}_{suffix}_visual",
                    type="mesh", mesh=name, material="pot_lid_wood", mass="0",
                    contype="0", conaffinity="0", group="2")
            source.set("rgba", "0 0 0 0")
            source.set("group", "3")
        # No disconnected block/post edges remain visible beneath the arch.
        hidden_parts = (("handle_left", "handle_right")
                        if body_name.endswith("lift_lid") else ("neck",))
        for suffix in hidden_parts:
            source = body.find(f"geom[@name='{body_name}_{suffix}']")
            source.set("rgba", "0 0 0 0")
            source.set("group", "3")
        # A single turned surface avoids a visible seam between knob and neck.
        old_visual = body.find(f"geom[@name='{body_name}_neck_visual']")
        if old_visual is not None:
            body.remove(old_visual)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="unicode")
    print("Rebuilt smooth wood handles; compact bridge visuals, contacts and grasp site agree.")


if __name__ == "__main__":
    build()

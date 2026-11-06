"""Pair-specific support/grasp materials; never attach objects to the hand.

Asset friction is deliberately left intact for object-object interactions
(stacking, insertion, wiping and pot rims). Explicit pairs prevent a large
object coefficient from leaking into its tabletop contact via max mixing.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco


CONTACT_MATERIAL_REVISION = "support_grasp_v1"
PAIR_PREFIX = "tasktol_material__"


@dataclass(frozen=True)
class ContactMaterial:
    name: str
    support: tuple[float, float, float]
    grasp: tuple[float, float, float]
    support_dim: int = 3
    grasp_dim: int = 4


# Calibration profiles. Values are independent of task success and
# remain constant throughout an episode, including opening and release.
MATERIALS = {
    "box": ContactMaterial("box", (.35, .001, .0001), (1.2, .004, .0002)),
    "cube": ContactMaterial("cube", (.45, .001, .0001), (1.0, .003, .0002)),
    "cylinder": ContactMaterial("cylinder", (.40, .001, .0001), (1.8, .008, .001), 6, 6),
    "sphere": ContactMaterial("sphere", (.40, .001, .0001), (1.4, .005, .0005), 6, 6),
    "bottle": ContactMaterial("bottle", (.40, .001, .0001), (2.0, .030, .001), 6, 6),
    "fruit": ContactMaterial("fruit", (.45, .001, .0001), (1.4, .005, .0005), 6, 6),
    "lid": ContactMaterial("lid", (.35, .001, .0001), (1.4, .004, .0002), 3, 6),
    "eraser": ContactMaterial("eraser", (.40, .001, .0001), (1.2, .003, .0002)),
    "insertion": ContactMaterial("insertion", (.40, .001, .0001), (2.0, .030, .002), 3, 6),
    "rigid": ContactMaterial("rigid", (.40, .001, .0001), (1.2, .004, .0002)),
}


def material_for_body(name: str) -> ContactMaterial:
    """Material families shared across scenes, robots and task variants."""
    name = name.lower()
    if name.startswith("insert_object_"):
        key = "insertion"
    elif "lid" in name:
        key = "lid"
    elif "eraser" in name:
        key = "eraser"
    elif "bottle" in name:
        key = "bottle"
    elif any(word in name for word in ("fruit", "apple", "banana", "pear", "lemon", "strawberry")):
        key = "fruit"
    elif any(word in name for word in ("ball", "sphere")):
        key = "sphere"
    elif "cylinder" in name:
        key = "cylinder"
    elif "cube" in name:
        key = "cube"
    elif any(word in name for word in ("box", "block")):
        key = "box"
    else:
        key = "rigid"
    return MATERIALS[key]


def _free_root(body):
    while body is not None and body.name != "world":
        if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in body.joints):
            return body
        body = body.parent
    return None


def _finger(body) -> bool:
    while body is not None and body.name != "world":
        if any(word in body.name.lower() for word in ("finger", "pad")):
            return True
        body = body.parent
    return False


def _compatible(first, second) -> bool:
    return bool((first.contype & second.conaffinity) or (second.contype & first.conaffinity))


def _friction_five(values):
    slide, twist, roll = values
    return (slide, slide, twist, roll, roll)


def add_contact_material_pairs(spec: mujoco.MjSpec) -> dict:
    """Add constant material pairs to a fully resolved scene specification.

    No visual/collision shapes, masks, mass, joints or actuators are changed.
    Hidden variants remain below the workcell as in SceneManager.activate.
    Fixed mechanisms (buttons/knob) are not made free or assigned tabletop
    self-centering. Cloth/board, lid/pot, cube/cube pairs stay asset-defined.
    """
    geoms = tuple(spec.geoms)
    collision = [g for g in geoms if g.contype or g.conaffinity]
    fingers = [g for g in collision if _finger(g.parent)]
    supports = [g for g in collision if g.parent.name == "work_surface"]
    existing = {frozenset((p.geomname1, p.geomname2)): p for p in spec.pairs}
    used_names = {g.name for g in geoms if g.name}

    def ensure_name(geom):
        if not geom.name:
            base = f"{PAIR_PREFIX}geom_{geoms.index(geom)}"
            if base in used_names:
                raise ValueError(f"Contact material geom name collision: {base}")
            geom.name = base
            used_names.add(base)
        return geom.name

    records = []
    for geom in collision:
        root = _free_root(geom.parent)
        if root is None or _finger(geom.parent):
            continue
        material = material_for_body(root.name)
        for role, partners, values, dim in (
            ("support", supports, material.support, material.support_dim),
            ("grasp", fingers, material.grasp, material.grasp_dim),
        ):
            for other in partners:
                if not _compatible(geom, other):
                    continue
                first, second = ensure_name(geom), ensure_name(other)
                key = frozenset((first, second))
                pair = existing.get(key)
                # Existing round-pad pairs are replaced in place, never
                # duplicated; all other nonmatching explicit pairs survive.
                if pair is None:
                    pair = spec.add_pair(geomname1=first, geomname2=second)
                    existing[key] = pair
                pair.name = f"{PAIR_PREFIX}{role}__{material.name}__{len(records)}"
                pair.condim = dim
                pair.friction = _friction_five(values)
                # Match the already mixed asset normal solver rather than
                # silently hardening every surface for a friction change.
                if geom.priority != other.priority:
                    dominant = geom if geom.priority > other.priority else other
                    pair.solref = dominant.solref
                    pair.solimp = dominant.solimp
                else:
                    weight = geom.solmix / (geom.solmix + other.solmix)
                    pair.solref = (weight * geom.solref + (1-weight) * other.solref).tolist()
                    pair.solimp = (weight * geom.solimp + (1-weight) * other.solimp).tolist()
                    if min(*geom.solref, *other.solref) <= 0:
                        pair.solref = [min(a, b) for a, b in zip(geom.solref, other.solref)]
                pair.margin = geom.margin + other.margin
                pair.gap = geom.gap + other.gap
                records.append(dict(body=root.name, role=role, material=material.name,
                                    geoms=(first, second), friction=tuple(pair.friction), condim=dim))
    return dict(revision=CONTACT_MATERIAL_REVISION, pairs=records)


def configure_grasp_pair_friction(model: mujoco.MjModel, finger_friction: float) -> None:
    """Honor the public finger-friction setting for explicit material pairs.

    Values in MATERIALS correspond to the normal project setting of 2.0.
    Set absolutely from the profile, not relative to last call's pair values.
    """
    for index in range(model.npair):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_PAIR, index) or ""
        prefix = f"{PAIR_PREFIX}grasp__"
        if not name.startswith(prefix):
            continue
        key = name[len(prefix):].split("__", 1)[0]
        values = list(_friction_five(MATERIALS[key].grasp))
        values[0] *= finger_friction / 2.0
        values[1] *= finger_friction / 2.0
        model.pair_friction[index] = values


def model_contact_revision(model: mujoco.MjModel) -> str:
    return (CONTACT_MATERIAL_REVISION if any(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_PAIR, i) or "").startswith(PAIR_PREFIX)
        for i in range(model.npair)
    ) else "asset_contacts_v0")

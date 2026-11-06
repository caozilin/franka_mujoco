"""Read source XML transforms/recorded coordinates; never build a task model."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def vector(element, name, default):
    return np.fromstring(element.get(name, default), sep=" ")


def rotation(element):
    if any(name in element.attrib for name in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("Recorded metadata must use explicit quaternion rotations")
    quat = vector(element, "quat", "1 0 0 0")
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return matrix.reshape(3, 3)


class RecordedGeometry:
    def __init__(self, xml):
        self.root = ET.fromstring(xml)
        self.qpos = {}
        offset = 0
        for joint in self.root.find("worldbody").iter("joint"):
            kind = joint.get("type", "hinge")
            size = {"free": 7, "ball": 4, "hinge": 1, "slide": 1}[kind]
            self.qpos[joint.get("name")] = (offset, size)
            offset += size
        self.nq = offset

    def transforms(self, state):
        state = np.asarray(state)
        qpos = state[1 : 1 + self.nq]
        bodies = {}
        sites = {}
        geoms = []

        def visit(body, parent_position, parent_rotation):
            local_position = vector(body, "pos", "0 0 0")
            local_rotation = rotation(body)
            position = parent_position + parent_rotation @ local_position
            matrix = parent_rotation @ local_rotation
            for joint in body.findall("joint"):
                address, size = self.qpos[joint.get("name")]
                kind = joint.get("type", "hinge")
                value = qpos[address : address + size]
                if kind == "free":
                    position = parent_position + parent_rotation @ value[:3]
                    quat = np.empty(9)
                    mujoco.mju_quat2Mat(quat, value[3:])
                    matrix = parent_rotation @ quat.reshape(3, 3)
                elif kind == "slide":
                    position = position + matrix @ vector(joint, "axis", "0 0 1") * (
                        value[0] - float(joint.get("ref", "0"))
                    )
                elif kind == "hinge":
                    axis = vector(joint, "axis", "0 0 1")
                    quat = np.empty(4)
                    mujoco.mju_axisAngle2Quat(
                        quat, axis / np.linalg.norm(axis), float(value[0] - float(joint.get("ref", "0")))
                    )
                    delta = np.empty(9)
                    mujoco.mju_quat2Mat(delta, quat)
                    delta = delta.reshape(3, 3)
                    pivot = vector(joint, "pos", "0 0 0")
                    position = position + matrix @ (pivot - delta @ pivot)
                    matrix = matrix @ delta
                else:
                    raise ValueError("Ball-joint metadata routing is not supported")
            bodies[body.get("name")] = (position, matrix)
            for site in body.findall("site"):
                sites[site.get("name")] = (
                    position + matrix @ vector(site, "pos", "0 0 0"),
                    matrix @ rotation(site),
                    vector(site, "size", "0 0 0"),
                )
            for geom in body.findall("geom"):
                geoms.append(
                    (body.get("name"), geom, position + matrix @ vector(geom, "pos", "0 0 0"), matrix @ rotation(geom))
                )
            for child in body.findall("body"):
                visit(child, position, matrix)

        for body in self.root.find("worldbody").findall("body"):
            visit(body, np.zeros(3), np.eye(3))
        return bodies, sites, geoms

    def tabletop(self, state):
        _, _, geoms = self.transforms(state)
        slabs = []
        floor_planes = []
        for body, geom, position, matrix in geoms:
            if body != "floor" or geom.get("type") != "plane":
                continue
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                continue
            if not np.allclose(matrix[:, 2], [0., 0., 1.], atol=1e-10, rtol=0):
                raise ValueError("Recorded floor support must be an upward horizontal plane")
            floor_planes.append((geom.get("name"), float(position[2])))
        for body, geom, position, matrix in geoms:
            if body != "table" and not body.startswith(("living_room_table", "kitchen_table", "study_table")):
                continue
            if geom.get("type", "sphere") != "box" or (geom.get("contype") == "0" and geom.get("conaffinity") == "0"):
                continue
            size = vector(geom, "size", "0 0 0")
            extent = np.abs(matrix) @ size
            if extent[2] >= min(extent[:2]):
                continue  # Legs/supports are not the worktop.
            slabs.append((position, extent))
        if not slabs:
            if len(floor_planes) != 1:
                raise ValueError("Cannot extract unique horizontal tabletop/floor from recorded metadata")
            name, height = floor_planes[0]
            return dict(height_m=height, geometry_type="plane", xy_lower_m=None, xy_upper_m=None,
                        source_geom=name, source_body="floor", xy_domain="infinite as recorded plane",
                        source="horizontal collision plane in recorded XML; plane size is rendering extent, not collision boundary; no task scene instantiated")

        height = max(float(p[2] + e[2]) for p, e in slabs)
        top = [(p, e) for p, e in slabs if abs(float(p[2] + e[2]) - height) < 1e-5]
        lower = np.min([p[:2] - e[:2] for p, e in top], axis=0)
        upper = np.max([p[:2] + e[:2] for p, e in top], axis=0)
        return dict(
            height_m=height,
            xy_lower_m=lower.tolist(),
            xy_upper_m=upper.tolist(),
            source="horizontal top collision boxes in recorded XML; no task scene instantiated",
        )

    def inside(self, state, body, site):
        bodies, sites, _ = self.transforms(state)
        position, matrix, size = sites[site]
        extent = np.abs(matrix @ size)
        lower = position - extent
        lower[2] -= 0.01
        other = bodies[body][0]
        return bool(np.all(other > lower) and np.all(other < position + extent))

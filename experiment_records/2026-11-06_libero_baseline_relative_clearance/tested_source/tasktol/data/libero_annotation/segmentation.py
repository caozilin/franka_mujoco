"""Freeze recorded observed phases/cycles and resolve authored axis masks.

Observed grasp cycles are annotation units, not invented semantic identities.
Repeated cycles with identical authored masks are explicitly marked shared.
No replay results or counterfactual finger states change this source mapping.
"""

import numpy as np

from ...counterfactual.stored import StoredStageReference, StoredSubtaskReference
from ...geometry import rotation_matrix
from ...tolerance.annotations import box_tolerance_frame
from .recorded_geometry import RecordedGeometry

PHASES = {"APP": "pregrasp", "ENG": "grasp", "EXEC": "postgrasp", "DIS": "release"}
TARGET_BODIES = {
    ("libero_10", 3): ("akita_black_bowl_1_main", "white_cabinet_1_cabinet_bottom"),
    ("libero_10", 6): ("porcelain_mug_1_main", "chocolate_pudding_1_main"),
    ("libero_10", 7): ("alphabet_soup_1_main", "cream_cheese_1_main"),
    ("libero_10", 9): ("white_yellow_mug_1_main", "microwave_1_microdoorroot"),
}
PLACEMENT_REGIONS = {
    ("libero_10", 3): ("akita_black_bowl_1_main", "white_cabinet_1_bottom_region"),
    ("libero_10", 9): ("white_yellow_mug_1_main", "microwave_1_heating_region"),
}


def authored_tolerances(table, suite, task_id):
    task = next(t for t in table["tasks"] if (t["suite"], t["task_id"]) == (suite, task_id))
    result = []
    for subtask in task["subtasks"]:
        phases = {}
        for phase in ("APP", "EXEC"):
            values = subtask[phase]
            if isinstance(values, str):
                if len(values) != 3 or set(values) - {"0", "1"}:
                    raise ValueError("Invalid authored binary mask")
                caps = tuple(30.0 * int(v) for v in values)
            else:
                if len(values) != 3 or any(type(v) not in (float, int) or not np.isfinite(v) or not 0 <= v <= 30 for v in values):
                    raise ValueError("Invalid authored angle")
                caps = tuple(float(v) for v in values)
            phases[phase] = caps
        result.append(dict(label=subtask["label"], **phases))
    return result


def authored_masks(table, suite, task_id):
    """Binary eligibility retained for callers; numerical caps remain separate."""
    return [dict(label=s["label"], **{phase: tuple(int(v > 0) for v in s[phase])
            for phase in ("APP", "EXEC")})
            for s in authored_tolerances(table, suite, task_id)]


def adapt_frames(episode, model, data, handles, table):
    source = episode["source"]
    rows = episode["rows"]
    authored = authored_tolerances(table, source.suite, source.task_id)
    observed = [min(int(r["observed_subtask_index"]), len(authored) - 1) for r in rows]
    if observed[0] != 0 or any(b < a or b > a + 1 for a, b in zip(observed, observed[1:])):
        raise ValueError("Recorded grasp cycles must be contiguous and monotonic")
    phases = [r["observed_phase"] for r in rows]
    if any(p not in PHASES.values() for p in phases):
        raise ValueError("Missing recorded causal phase")
    geometry = RecordedGeometry(episode["xml"])
    signatures = {a["APP"] + a["EXEC"] for a in authored}
    key = source.suite, source.task_id
    # An approach after actual recorded placement routes to the mechanism,
    # even if no new close command occurs (drawer/door may be pushed open-handed).
    placement_routes = None
    if key in PLACEMENT_REGIONS:
        semantic = 0
        placement_routes = []
        for i, phase in enumerate(phases):
            if phase == "pregrasp" and geometry.inside(episode["states"][i], *PLACEMENT_REGIONS[key]):
                semantic = 1
            placement_routes.append(semantic)
        pairs = list(zip(observed, placement_routes))
        segment = -1
        previous = None
        segmented = []
        for pair in pairs:
            if pair != previous:
                segment += 1
            segmented.append(segment)
            previous = pair
        source_cycles = observed
        observed = segmented
    else:
        source_cycles = observed
    descriptors = []
    mapping = []
    for cycle in range(max(observed) + 1):
        indices = [i for i, c in enumerate(observed) if c == cycle]
        if placement_routes is not None:
            selected = placement_routes[indices[0]]
            identity = authored[selected]["label"]
            route = dict(
                placement_region=list(PLACEMENT_REGIONS[key]),
                routing="recorded native In(site) geometry; approach-time switch",
            )
        elif len(signatures) == 1:
            selected = 0
            identity = "shared authored tolerances; semantic identity not inferred"
            route = {}
        else:
            targets = TARGET_BODIES.get((source.suite, source.task_id))
            if targets is None or len(targets) != len(authored):
                raise ValueError("Distinct authored masks require an explicit semantic target mapping")
            # First closing/grasp sample in this source cycle; never the next
            # object's future frames or any result of a tolerance trial.
            anchor = next((i for i in indices if phases[i] == "grasp"), indices[-1])
            bodies, _, _ = geometry.transforms(episode["states"][anchor])
            eef = np.asarray(rows[anchor]["pre_action"]["position_m"])
            distances = [float(np.linalg.norm(bodies[name][0] - eef)) for name in targets]
            if abs(distances[0] - distances[1]) < 0.001:
                raise ValueError(f"Ambiguous semantic target at source frame {anchor}; explicit review needed")
            selected = int(np.argmin(distances))
            identity = authored[selected]["label"]
            route = dict(source_frame=anchor, target_bodies=list(targets), distances_m=distances)
        subtask = authored[selected]
        references = []
        for phase, source_phase in [("APP", "pregrasp"), ("EXEC", "postgrasp")]:
            samples = [i for i in indices if phases[i] == source_phase]
            endpoint = samples[-1] if samples else indices[-1]
            rotation = episode["rotations"][endpoint]
            # A stage absent from this source cycle supplies no train label.
            mask = tuple(int(v > 0) for v in subtask[phase]) if samples else (0, 0, 0)
            references.append(StoredStageReference(rotation, box_tolerance_frame(rotation), mask))
        label = f"Observed cycle {cycle}: {identity}"
        descriptors.append(StoredSubtaskReference(label, *references))
        mapping.append(
            dict(
                annotation_subtask_index=cycle,
                source_observed_cycle=source_cycles[indices[0]],
                semantic_identity=identity,
                authored_subtask_index=selected,
                source_frames=indices,
                APP_mask=list(references[0].ranged_axes),
                EXEC_mask=list(references[1].ranged_axes),
                APP_caps_deg=[v if references[0].ranged_axes[j] else 0.0 for j, v in enumerate(subtask["APP"])],
                EXEC_caps_deg=[v if references[1].ranged_axes[j] else 0.0 for j, v in enumerate(subtask["EXEC"])],
                **route,
            )
        )
    frames = []
    for i, row in enumerate(rows):
        pre = row["pre_action"]
        raw = np.asarray(pre["finger_qpos_m"])
        frames.append(
            dict(
                index=i,
                source_frame_index=i,
                time_s=i / 20,
                phase=phases[i],
                subtask_index=observed[i],
                action=row["action"],
                nominal_target_pose=dict(
                    position_m=episode["positions"][i].tolist(),
                    rotation_vector_base_rad=row["nominal_target"]["rotation_vector_rad"],
                ),
                joint_state=dict(position_rad=pre["joint_position_rad"]),
                gripper_state=dict(
                    finger_positions_m=np.clip(raw * [1.0, -1.0], 0, 0.04).tolist(), raw_joint_positions_m=raw.tolist()
                ),
            )
        )
        if not np.allclose(row["nominal_target"]["position_m"], episode["positions"][i], atol=1e-10, rtol=0):
            raise ValueError(f"Saved nominal position differs from frozen reference at {i}")
        if not np.allclose(
            rotation_matrix(row["nominal_target"]["rotation_vector_rad"]), episode["rotations"][i], atol=1e-9, rtol=0
        ):
            raise ValueError(f"Saved nominal orientation differs from frozen reference at {i}")
        source_arm = [geometry.qpos[f"robot0_joint{j}"][0] for j in range(1, 8)]
        if not np.allclose(
            pre["joint_position_rad"], episode["states"][i, 1 + np.asarray(source_arm)], atol=1e-12, rtol=0
        ):
            raise ValueError(f"Native joint-state alignment mismatch at {i}")
    return tuple(frames), tuple(descriptors), mapping

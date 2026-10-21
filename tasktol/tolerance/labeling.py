"""Training labels from the executed peaks of a speed-selected trajectory.

Search coordinates remain optimizer inputs. Labels describe the running signed
release extrema of that SAME complete rollout, never extrema across BO trials.
This module performs no replay and never changes a fixed POST search box.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


RELEASE_PEAK_LABEL_POLICY = "speed_best_complete_rollout_signed_release_peaks_v1"
STAGES = ("pregrasp", "postgrasp")


def _peaks(values):
    result = [float(v) for v in values]
    if len(result) != 6 or any(not math.isfinite(v) or v < 0 for v in result):
        raise ValueError("Labels require six finite nonnegative release peaks")
    return result


def release_peak_label(raw):
    """Extract unrounded per-stage peaks from a qualified full backend trial.

    PRE and POST are both measured in the final selected rollout, not spliced
    from the earlier PRE=0 POST search. Long tasks retain separate subtask rows.
    Missing statistics are errors, not evidence of zero release.
    """
    rollout = raw["rollout"]
    if not raw["success"] or not raw["trajectory_complete"]:
        raise ValueError("Only qualified complete trajectories may supply labels")
    if (not math.isfinite(raw["velocity_rad_s"])
            or raw["velocity_rad_s"] < 0):
        raise ValueError("A label requires a finite full-trajectory velocity")
    index = rollout.get("semantic_subtask_index", 0)
    statistics = rollout.get("subtask_release_statistics")
    subtasks = []
    if statistics is not None:
        for i, item in enumerate(statistics):
            stages = {}
            for stage in STAGES:
                stages[stage] = _peaks([
                    item[stage][side][axis]
                    for axis in range(3) for side in ("negative", "positive")
                ])
            subtasks.append(dict(subtask_index=i, **stages))
        if not 0 <= index < len(subtasks):
            raise ValueError("Selected semantic subtask has no release statistics")
    else:
        stages = {}
        for stage in STAGES:
            stat = rollout["release_statistics"][stage]
            if stat["samples"] <= 0:
                raise ValueError("A completed stage must have release samples")
            stages[stage] = _peaks(stat["peak_directional_deg"])
        subtasks.append(dict(subtask_index=index, **stages))
    selected = next(s for s in subtasks if s["subtask_index"] == index)
    return dict(
        label_policy=RELEASE_PEAK_LABEL_POLICY,
        pre_caps_deg=list(selected["pregrasp"]),
        post_caps_deg=list(selected["postgrasp"]),
        search_pre_caps_deg=list(raw["pre_caps_deg"]),
        search_post_caps_deg=list(raw["post_caps_deg"]),
        velocity_rad_s=raw["velocity_rad_s"],
        semantic_subtask_index=index, subtask_release_labels_deg=subtasks,
    )


def label_from_observation(row):
    """Load the selected observation with provenance checks, without replay."""
    path = Path(row["raw_trial_path"])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["raw_trial_sha256"]:
        raise ValueError("Selected label trial changed")
    raw = json.loads(content)
    for stage in ("pre", "post"):
        key = f"{stage}_caps_deg"
        # Some GP checkpoints call POST coordinates pre_caps_deg. Prefer their
        # explicitly recorded physical coordinates, never the legacy GP field.
        expected = row.get(f"actual_{key}", row.get(key))
        if expected is not None and expected != raw[key]:
            raise ValueError("Label trial differs from the selected physical box")
    if raw["velocity_rad_s"] != row["velocity_rad_s"]:
        raise ValueError("Label trial differs from the selected velocity")
    return dict(release_peak_label(raw), raw_trial_path=str(path.resolve()),
                raw_trial_sha256=row["raw_trial_sha256"])

"""LIBERO inputs to the current nominal-dataset DSP search; no new algorithm."""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from ...counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial
from ...counterfactual.stored import StoredKinematicContext, StoredStageReference, StoredSubtaskReference
from ...geometry import rotation_matrix
from ...tasks.planning.types import TaskFrame
from ...tolerance.annotations import box_tolerance_frame
from ...tolerance.labeling import SEARCH_SOLUTION_LABEL_POLICY
from .scene import native_handles
from .source import read, write, sha


def search_prepared(path, *, extra=16, preflight=False):
    # This is the same maintained search used by extend_franka_nominal_dsp16.
    from label_franka_nominal_dsp import search_subtask, evaluate, digest, stage_caps
    from ...tolerance.clearance_policy import make_baseline, BaselineUnavailable
    from benchmark_paper_cbo import stable_seed
    from recover_dsp_random_fit import retry_factory
    import botorch_joint_search as engine
    import torch
    from threadpoolctl import threadpool_limits

    path = Path(path).resolve()
    output = path.parent
    document = read(path)
    provenance = document["provenance"]
    if provenance["adapter"] != "libero_robot_table_dsp_relative_clearance_v3":
        raise ValueError("Prepared input predates baseline-relative clearance; prepare a new run")
    source = document["source"]
    all_frames = document["frames"]
    for name, expected in provenance["source_code_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"Changed DSP/source backend: {name}")
    if extra < 0:
        raise ValueError("Adaptive query budget must be nonnegative")
    for name, expected in document["metadata"]["asset_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"Changed robot mesh: {name}")
    torch.set_num_threads(1)
    settings = dict(
        profile="dsp",
        extra=extra,
        fit_maxiter=100,
        sobol_points=1024,
        restarts=8,
        optimizer_maxiter=100,
        model_fit_max_attempts=5,
        clearance_m=0.005,
    )
    annotations = []
    trace = []
    selected_boxes = []
    work = []
    baselines = []
    with (
        threadpool_limits(limits=1),
        patch("mujoco.mj_step", side_effect=AssertionError("Physics forbidden in offline LIBERO annotation")),
        patch.object(engine, "fit_gpytorch_mll", retry_factory(engine.fit_gpytorch_mll, trace)),
    ):
        for index, subtask in enumerate(document["subtasks"]):
            frames = tuple(f for f in all_frames if f["subtask_index"] == index)
            if not frames:
                raise ValueError("Missing source subtask frames")
            model = mujoco.MjModel.from_xml_string(document["metadata"]["robot_xml"])
            data = mujoco.MjData(model)
            row = frames[0]
            for j, value in enumerate(row["joint_state"]["position_rad"], 1):
                data.qpos[model.joint(f"robot0_joint{j}").qposadr[0]] = value
            for j, value in enumerate(row["gripper_state"]["raw_joint_positions_m"], 1):
                data.qpos[model.joint(f"gripper0_finger_joint{j}").qposadr[0]] = value
            mujoco.mj_forward(model, data)
            handles = native_handles(model, data)
            masks = (tuple(subtask["APP_mask"]), tuple(subtask["EXEC_mask"]))
            references = []
            for phase, mask in zip(("pregrasp", "postgrasp"), masks):
                endpoint = next((f for f in reversed(frames) if f["phase"] == phase), frames[-1])
                rotation = rotation_matrix(endpoint["nominal_target_pose"]["rotation_vector_base_rad"])
                references.append(StoredStageReference(rotation, box_tolerance_frame(rotation), mask))
            goal = row["nominal_target_pose"]
            action = np.asarray(row["action"])
            initial_position = np.asarray(goal["position_m"]) - action[:3]
            initial_rotation = rotation_matrix(-action[3:6]) @ rotation_matrix(goal["rotation_vector_base_rad"])
            context = StoredKinematicContext(
                handles,
                0.05,
                ("work_surface",),
                initial_position,
                initial_rotation,
                (StoredSubtaskReference(subtask["label"], *references),),
            )
            plan = tuple(
                TaskFrame(
                    np.asarray(f["nominal_target_pose"]["position_m"]),
                    rotation_matrix(f["nominal_target_pose"]["rotation_vector_base_rad"]),
                    bool(f["action"][6] > 0),
                    f["phase"],
                )
                for f in frames
            )
            prepared = PreparedNominalTrial(model, data, "panda", plan, document["metadata"], context)
            spec = CounterfactualTrialSpec(
                scene=source["suite"],
                task=f"task_{source['task_id']:02d}",
                execution_mode="kinematic",
                angle_deg=0,
                maximum_frames=len(frames),
                controller_mode="sqp_specific",
                sqp_loss_profile="delta_q_squared_only",
                sqp_loss_weights=(1.0, 0.0, 10.0),
                sqp_max_time_s=0.0,
                ipopt_max_iterations=20,
                kinematic_check_table_collisions=True,
                kinematic_record_robot_table_clearance=True,
                kinematic_record_clearance_samples=True,
                kinematic_continue_after_table_contact=True,
            )
            current = dict(
                settings, search_seed=stable_seed(20261105, source["suite"], source["task_id"], source["demo"], index),
                maximum_caps_deg=np.repeat(np.asarray([subtask["APP_caps_deg"], subtask["EXEC_caps_deg"]], float), 2, axis=1).ravel().tolist()
            )
            identity = dict(prepared_input_sha256=sha(path), source_subtask=index, metadata=provenance)
            folder = output / f"subtask_{index:02d}"
            # One zero replay per disjoint source-frame block, with exactly the
            # same stored initialization as every candidate. Together these
            # blocks cover the episode once, before any Bayesian query.
            baseline_folder = output / "zero_baselines" / f"subtask_{index:02d}"
            zero_spec = stage_caps(spec, [0.] * 12, masks)
            baseline_row, _ = evaluate(baseline_folder, zero_spec, prepared, frames, [0.] * 12,
                                       digest(dict(identity=identity, role="frozen_zero_baseline")))
            baseline_path = Path(baseline_row["raw_trial_path"])
            baseline_result = read(baseline_path)["result"]
            try:
                policy = make_baseline(baseline_result, [f["source_frame_index"] for f in frames],
                                       minimum_m=provenance["clearance_policy"]["minimum_m"],
                                       epsilon_m=provenance["clearance_policy"]["epsilon_m"])
            except BaselineUnavailable as error:
                status = dict(complete=True, status="baseline_unavailable", source_episode_index=source["episode_index"],
                              suite=source["suite"], task_id=source["task_id"], demo=source["demo"],
                              frames=len(all_frames), extra=extra, preflight=preflight, labels=None,
                              failed_subtask=index, reason=str(error), zero_trial=str(baseline_path),
                              zero_trial_sha256=sha(baseline_path))
                write(output / "annotation_status.json", status)
                return status
            current.update(clearance_m=0., clearance_policy=policy,
                           zero_baseline_trial=str(baseline_path), zero_baseline_trial_sha256=sha(baseline_path))
            baselines.append(dict(subtask_index=index, policy=policy, trial=str(baseline_path), sha256=sha(baseline_path)))
            work.append((index, frames, prepared, spec, masks, current, identity, folder))
        baseline_indices = [i for b in baselines for i in b["policy"]["source_frame_indices"]]
        if sorted(baseline_indices) != [f["source_frame_index"] for f in all_frames]:
            raise ValueError("Zero baseline must cover every source frame exactly once")
        write(output / "zero_baseline.json", dict(complete=True, source=source, provenance=provenance,
              frame_count=len(all_frames), replayed_frames=len(baseline_indices),
              reset_protocol="same recorded subtask initialization for zero and every candidate", subtasks=baselines))
        for index, frames, prepared, spec, masks, current, identity, folder in work:
            if any(masks[0] + masks[1]):
                report = search_subtask(
                    folder, spec, frames, masks, current, identity, preflight=preflight, prepared_nominal=prepared
                )
            else:
                # Authored strict axes have no search domain; validate their
                # actual zero point without fabricating adaptive observations.
                row, _ = evaluate(folder, stage_caps(spec, [0.] * 12, masks), prepared, frames, [0.0] * 12, digest(identity),
                                  clearance_policy=current["clearance_policy"],
                                  zero_result=read(current["zero_baseline_trial"])["result"])
                report = dict(
                    complete=True,
                    best=row if row["success"] else None,
                    observations=[row],
                    additional_queries=0,
                    strict_authored_task=True,
                )
                write(folder / "annotation.json", report)
            if "clearance_policy" not in report:
                report.update(clearance_policy=current["clearance_policy"], zero_baseline_trial=current["zero_baseline_trial"],
                              zero_baseline_trial_sha256=current["zero_baseline_trial_sha256"])
                write(folder / ("preflight.json" if preflight else "annotation.json"), report)
            annotations.append(report)
            write(output / "fit_attempts.json", dict(attempts=trace))
            write(
                output / "search_progress.json",
                dict(
                    completed_subtasks=len(annotations),
                    total_subtasks=len(document["subtasks"]),
                    extra=extra,
                    preflight=preflight,
                ),
            )
            print(
                f"DSP {source['suite']}/{source['task_id']:02d}/{source['demo']} subtask {index} complete", flush=True
            )
            if not preflight:
                chosen = report["best"]
                selected_boxes.append(
                    None
                    if chosen is None
                    else dict(pregrasp=chosen["actual_pre_caps_deg"], postgrasp=chosen["actual_post_caps_deg"])
                )
    found = not preflight and all(v is not None for v in selected_boxes)
    if found:
        labels = []
        for frame in all_frames:
            box = selected_boxes[frame["subtask_index"]]
            degrees = box[frame["phase"]] if frame["phase"] in ("pregrasp", "postgrasp") else [0.0] * 6
            labels.append(
                dict(
                    source_frame_index=frame["source_frame_index"],
                    time_s=frame["time_s"],
                    subtask_index=frame["subtask_index"],
                    phase=frame["phase"],
                    rotation_tolerance_rad=np.deg2rad(degrees).tolist(),
                )
            )
        write(
            output / "tolerance_labels.json",
            dict(
                schema_version="libero.dsp.1",
                label_policy=SEARCH_SOLUTION_LABEL_POLICY,
                units="rad",
                order=["rx_negative", "rx_positive", "ry_negative", "ry_positive", "rz_negative", "rz_positive"],
                control_hz=20,
                source=source,
                provenance=dict(provenance, zero_baseline_sha256=sha(output / "zero_baseline.json")),
                subtasks=selected_boxes,
                frames=labels,
                selected_trials=[
                    dict(path=a["best"]["raw_trial_path"], sha256=a["best"]["raw_trial_sha256"]) for a in annotations
                ],
            ),
        )
    status = dict(
        complete=True,
        status="preflight_complete" if preflight else "labeled" if found else "no_feasible_label",
        source_episode_index=source["episode_index"],
        suite=source["suite"],
        task_id=source["task_id"],
        demo=source["demo"],
        frames=len(all_frames),
        semantic_subtasks=len(annotations),
        extra=extra,
        preflight=preflight,
        label_policy=SEARCH_SOLUTION_LABEL_POLICY,
        clearance_policy=provenance["clearance_policy"], zero_baseline_sha256=sha(output / "zero_baseline.json"),
        labels=str(output / "tolerance_labels.json") if found else None,
    )
    write(output / "annotation_status.json", status)
    return status

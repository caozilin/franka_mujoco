"""Read-only action7 diagnostics on recorded training observations.

No simulation loop or controller lives here. Teacher-forced video inference
reuses compare_recorded_actions; tracking analysis reads the formal backend's
existing telemetry. Run in the OpenPI uv environment, after formal evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from diagnose_openpi_offline_loss import action_metrics, read_selected_video, write_json


def sampling_noise(seed, index, horizon=16, dimensions=32):
    digest = hashlib.blake2s(f"{seed}:{index}".encode(), digest_size=4).digest()
    return np.random.default_rng(int.from_bytes(digest, "little")).standard_normal(
        (horizon, dimensions), dtype=np.float32,
    )


def direction_metrics(prediction, truth, *, rotation=True):
    start, end, threshold = (3, 6, np.deg2rad(.5)) if rotation else (0, 3, .001)
    a, b = np.asarray(prediction)[..., start:end], np.asarray(truth)[..., start:end]
    active = np.linalg.norm(b, axis=-1) >= threshold
    if not active.any():
        return dict(active_rows=0, signed_projection_gain=None, under_half_fraction=None)
    a, b = a[active], b[active]
    gains = np.sum(a * b, axis=-1) / np.sum(b * b, axis=-1)
    return dict(active_rows=int(len(a)),
        signed_projection_gain=float(np.sum(a*b)/np.sum(b*b)),
        median_per_row_gain=float(np.median(gains)),
        under_half_fraction=float(np.mean(gains < .5)),
        reversed_fraction=float(np.mean(gains < 0)))


def compose_rotation(increments):
    result = Rotation.identity()
    for row in np.asarray(increments):
        result = Rotation.from_rotvec(row) * result
    return result


def chunk_endpoint_errors(prediction, truth):
    a, b = np.asarray(prediction), np.asarray(truth)
    rotation_error = (compose_rotation(a[:, 3:6]) * compose_rotation(b[:, 3:6]).inv()).magnitude()
    return dict(translation_mm=float(np.linalg.norm((a[:, :3]-b[:, :3]).sum(axis=0))*1000),
        rotation_deg=float(np.rad2deg(rotation_error)))


def metrics_for_chunks(records, prefix=10):
    pairs = [(np.asarray(r["response"]["actions"])[:min(prefix, r["valid_truth_length"])],
              np.asarray(r["truth"])[:min(prefix, r["valid_truth_length"])]) for r in records]
    if not pairs:
        return dict(chunks=0)
    a, b = (np.concatenate([pair[i] for pair in pairs]) for i in (0, 1))
    endpoints = [chunk_endpoint_errors(x, y) for x, y in pairs]
    return dict(chunks=len(pairs), rows=len(a), **action_metrics(a, b),
        rotation_direction=direction_metrics(a, b),
        translation_direction=direction_metrics(a, b, rotation=False),
        endpoint_translation_mean_mm=float(np.mean([e["translation_mm"] for e in endpoints])),
        endpoint_rotation_mean_deg=float(np.mean([e["rotation_deg"] for e in endpoints])))


def alignment_sweep(records, frames):
    truth = np.asarray([f["action"] for f in frames])
    result = {}
    # Use the same comparable chunk positions for all five shifts.
    eligible = [r for r in records if r["source_frame_index"] >= 2
                and r["source_frame_index"] + 12 <= len(truth)]
    for shift in range(-2, 3):
        pairs = [(np.asarray(r["response"]["actions"])[:10],
                  truth[r["source_frame_index"]+shift:r["source_frame_index"]+shift+10]) for r in eligible]
        if pairs:
            result[str(shift)] = action_metrics(np.concatenate([a for a,b in pairs]),
                                               np.concatenate([b for a,b in pairs]))
    return result


def tracking_metrics(frames, target_key):
    position, rotation, motion_prediction, motion_actual = [], [], [], []
    for current, following in zip(frames, frames[1:]):
        if target_key not in current:
            continue
        target, actual = current[target_key], following["ee_state"]
        position.append(np.linalg.norm(np.asarray(target["position_m"])-actual["position_m"])*1000)
        rotation.append(np.rad2deg((Rotation.from_rotvec(target["rotation_vector_base_rad"])
            * Rotation.from_rotvec(actual["rotation_vector_base_rad"]).inv()).magnitude()))
        old = current["ee_state"]
        delta_r = (Rotation.from_rotvec(actual["rotation_vector_base_rad"])
                   * Rotation.from_rotvec(old["rotation_vector_base_rad"]).inv()).as_rotvec()
        motion_actual.append([*(np.asarray(actual["position_m"])-old["position_m"]), *delta_r, 0])
        motion_prediction.append(current["action"])
    if not position:
        return dict(rows=0)
    return dict(rows=len(position), next_frame_target_translation_mean_mm=float(np.mean(position)),
        next_frame_target_translation_p95_mm=float(np.percentile(position,95)),
        next_frame_target_rotation_mean_deg=float(np.mean(rotation)),
        next_frame_target_rotation_p95_deg=float(np.percentile(rotation,95)),
        realized_vs_command_rotation=direction_metrics(motion_actual, motion_prediction),
        realized_vs_command_translation=direction_metrics(motion_actual, motion_prediction,rotation=False),
        interpretation="next observation versus preceding target; includes normal dynamics lag, not a solver feasibility test")


def observation(frame, main, wrist, prompt):
    from tasktol.policies.openpi.client import franka_mujoco_observation
    return franka_mujoco_observation(frame["ee_state"]["position_m"],
        frame["ee_state"]["rotation_vector_base_rad"], frame["gripper_state"]["finger_positions_m"],
        main, wrist, prompt)


class RecordedPolicy:
    """Official policy with exactly the benchmark's explicit-noise protocol."""
    def __init__(self, policy, seed):
        from types import SimpleNamespace
        self.policy, self.seed, self.index = policy, seed, 0
        self.config = SimpleNamespace(sampling_seed=seed)
        self.server_metadata = dict(tasktol_sampling=dict(version=1, action_horizon=16, action_dim=32))

    def reset(self):
        self.index = 0

    def infer(self, obs):
        noise = sampling_noise(self.seed, self.index)
        self.index += 1
        return self.policy.infer(obs, noise=noise)


def sensitivity(policy, episode, document, records, seed, output):
    from tasktol.geometry import continuous_rotation_vector
    frames = document["trajectory"]
    full = [r for r in records if r["valid_truth_length"] >= 16]
    if not full:
        raise ValueError("no full chunks for sensitivity")
    def rotation_size(r):
        return float(np.linalg.norm(np.asarray(r["truth"])[:10,3:6],axis=1).sum())
    def error(r):
        return metrics_for_chunks([r])["translation_mean_mm"]
    # Explicitly selected diagnostic stress points, not an unbiased error estimate.
    chosen = {max(full,key=rotation_size)["source_frame_index"], max(full,key=error)["source_frame_index"]}
    main = read_selected_video(episode/"main_rgb.mp4",chosen,len(frames))
    wrist = read_selected_video(episode/"wrist_rgb.mp4",chosen,len(frames))
    results = []
    for r in full:
        index = r["source_frame_index"]
        if index not in chosen:
            continue
        obs = observation(frames[index],main[index],wrist[index],document["episode"]["instruction"])
        noise = sampling_noise(seed,index//10)
        baseline = np.asarray(r["response"]["actions"])
        replay = np.asarray(policy.infer(obs,noise=noise)["actions"])
        if not np.allclose(replay,baseline,atol=2e-6,rtol=1e-5):
            raise RuntimeError("paired sensitivity baseline differs from recorded deterministic inference")
        variants = {}
        for sign in (-1,1):
            changed = dict(obs)
            state = obs["observation/state"].copy()
            state[0] += sign*.002
            changed["observation/state"] = state
            variants[f"state_x_{sign:+d}_2mm"] = changed
            changed = dict(obs)
            state = obs["observation/state"].copy()
            matrix = (Rotation.from_rotvec([0,0,sign*np.deg2rad(2)])
                      * Rotation.from_rotvec(state[3:6])).as_matrix()
            state[3:6] = continuous_rotation_vector(matrix,state[3:6])
            changed["observation/state"] = state
            variants[f"state_yaw_{sign:+d}_2deg"] = changed
        variants["main_blacked"] = dict(obs, **{"observation/image":np.zeros_like(main[index])})
        variants["wrist_blacked"] = dict(obs, **{"observation/wrist_image":np.zeros_like(wrist[index])})
        variants["state_episode_initial"] = dict(obs, **{"observation/state":observation(
            frames[0],main[index],wrist[index],document["episode"]["instruction"])["observation/state"]})
        transformed = policy._input_transform(obs)
        for name, changed in variants.items():
            pred = np.asarray(policy.infer(changed,noise=noise)["actions"])
            tokens = policy._input_transform(changed)
            results.append(dict(frame_index=index,variant=name,
                changed_prompt_tokens=int(np.sum(transformed["tokenized_prompt"] != tokens["tokenized_prompt"])),
                prediction=pred, truth=r["truth"],
                versus_truth=action_metrics(pred[:10],np.asarray(r["truth"])[:10]),
                output_change_vs_same_noise_baseline=action_metrics(pred[:10],baseline[:10])))
        for repeat in (1,2):
            pred = np.asarray(policy.infer(obs,noise=sampling_noise(seed+repeat,index//10))["actions"])
            results.append(dict(frame_index=index,variant=f"noise_repeat_{repeat}",prediction=pred,truth=r["truth"],
                versus_truth=action_metrics(pred[:10],np.asarray(r["truth"])[:10]),
                output_change_vs_same_noise_baseline=action_metrics(pred[:10],baseline[:10])))
    write_json(output,dict(complete=True,selection="first seed per task; full chunks with largest rotation and largest teacher-forced position error",samples=results))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.project_root))
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from tasktol.benchmark.offline_observation_runner import compare_recorded_actions
    args.output.mkdir(parents=True,exist_ok=True)
    plan=json.loads((args.suite/"plan.json").read_text())
    suite=json.loads((args.suite/"suite.json").read_text())
    assert suite["status"]=="complete" and suite["completed_episodes"]==75
    assert Path(plan["model"]["checkpoint_path"]).resolve()==args.checkpoint.resolve()
    norm=args.checkpoint/"assets/caozilin/franka_100_nominal/norm_stats.json"
    assert hashlib.sha256(norm.read_bytes()).hexdigest()=="e1e3c4e7630f6ee524d99ae99cb0dfe8f61306d83c3feebbfa564edc0c5b7a07"
    cfg=get_config("pi05_franka_mujoco_state_action7_lora")
    assert cfg.model.discrete_state_input and cfg.model.action_horizon==16
    policy=create_trained_policy(cfg,args.checkpoint)
    episodes, chunks, by_offset, hashes, sensitivity_results = [], [], {}, [], []
    first_tasks=set()
    old=json.loads((args.project_root/"analysis_results/openpi_state_action7_9k_offline_loss_train75_20261029/summary.json").read_text())
    old_hashes={r["path"]:r["sha256"] for r in old["source_trajectories"]}
    for job in plan["jobs"]:
        task=Path(job["task"]["directory"]).name
        directory=args.project_root/job["task"]["directory"]
        manifest=json.loads((directory/"manifest.json").read_text())
        entry=next(e for e in manifest["episodes"] if e["seed"]==job["seed"] and e["success"])
        source=directory/entry["path"]
        document=json.loads((source/"trajectory.json").read_text())
        frames=document["trajectory"]
        assert hashlib.sha256((source/"trajectory.json").read_bytes()).hexdigest()==old_hashes[str((source/"trajectory.json").resolve())]
        result=json.loads((args.suite/"jobs"/job["job_id"]/"result.json").read_text())
        rollout=json.loads((Path(result["episode_path"])/"rollout.json").read_text())
        output=args.output/"episodes"/task/f"seed_{job['seed']:05d}"
        completed=output/"comparison.json"
        if completed.exists():
            comparison=json.loads(completed.read_text())
            assert comparison["complete"] and comparison["source"]==str(source.resolve())
            for name, digest in comparison["source_sha256"].items():
                assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
        else:
            comparison=compare_recorded_actions(RecordedPolicy(policy,job["sampling_seed"]),source,output,replan_steps=10)
        records=json.loads((output/"inferences.json").read_text())["inferences"]
        tagged=[dict(r,task=task,seed=job["seed"],closed_loop_success=result["result"]["success"]) for r in records]
        chunks.extend(tagged)
        for r in tagged:
            for offset in range(r["valid_truth_length"]):
                a=np.asarray(r["response"]["actions"])[offset:offset+1]
                b=np.asarray(r["truth"])[offset:offset+1]
                by_offset.setdefault(offset,[]).append((a,b))
        episodes.append(dict(task=task,seed=job["seed"],success=result["result"]["success"],
            termination_reason=result["result"]["termination_reason"],
            teacher_forced=metrics_for_chunks(records),alignment=alignment_sweep(records,frames),
            demonstration_tracking=tracking_metrics(frames,"nominal_target_pose"),
            closed_loop_tracking=tracking_metrics(rollout["rollout"],"controller_target_pose"),
            initial_pose_matches=np.allclose(frames[0]["ee_state"]["position_m"],rollout["rollout"][0]["ee_state"]["position_m"],atol=1e-6),
            nominal_dr=document["episode"]["domain_randomization"],rollout_dr=rollout["episode"]["domain_randomization"]))
        hashes.append(dict(source=str(source),sha256=comparison["source_sha256"]))
        if task not in first_tasks:
            sensitivity_path=output/"sensitivity.json"
            if sensitivity_path.exists():
                sensitivity_results.extend(json.loads(sensitivity_path.read_text())["samples"])
            else:
                sensitivity_results.extend(sensitivity(policy,source,document,records,job["sampling_seed"],sensitivity_path))
            first_tasks.add(task)
        write_json(args.output/"progress.json",dict(status="running",episodes=len(episodes),total=75,pid=__import__('os').getpid(),updated_unix=time.time()))
        print(f"Recorded diagnostics {len(episodes)}/75 {task} seed={job['seed']}",flush=True)
    summary=dict(complete=True,checkpoint=str(args.checkpoint),suite=str(args.suite),episodes=75,
        state_enabled=True,gradients=False,training_modified=False,source_unchanged=True,
        selection="all 75 training episodes at every 10th recorded frame; no padded targets",
        teacher_forced=metrics_for_chunks(chunks),
        by_prefix={str(p):metrics_for_chunks([r for r in chunks if r["valid_truth_length"]>=16],p) for p in (1,6,10,16)},
        by_offset={str(o):action_metrics(np.concatenate([a for a,b in pairs]),np.concatenate([b for a,b in pairs])) for o,pairs in by_offset.items()},
        by_closed_loop_outcome={str(s):metrics_for_chunks([r for r in chunks if r["closed_loop_success"]==s]) for s in (False,True)},
        by_task={task:metrics_for_chunks([r for r in chunks if r["task"]==task]) for task in sorted(first_tasks)},
        sensitivity={name:dict(samples=len(rows),
            translation_output_change_mean_mm=float(np.mean([r["output_change_vs_same_noise_baseline"]["translation_mean_mm"] for r in rows])),
            rotation_output_change_mean_deg=float(np.mean([r["output_change_vs_same_noise_baseline"]["rotation_mean_deg"] for r in rows])))
            for name in sorted({r["variant"] for r in sensitivity_results})
            if (rows:=[r for r in sensitivity_results if r["variant"]==name])},
        episode_results=episodes,source_sha256=hashes,
        limitations=["Teacher forcing is not closed-loop success; actual rollout frames have no frame-aligned nominal action truth.",
            "Black images and stale state are stress tests, not in-distribution validation or recommendations.",
            "Prefix endpoint errors integrate predicted deltas without robot dynamics; rotations are composed on SO(3), not added.",
            "Timing shifts are a diagnostic sweep, not proof of an alignment bug or permission to change training labels."])
    write_json(args.output/"summary.json",summary)
    write_json(args.output/"completion_audit.json",dict(passed=True,episodes=len(episodes),tasks=len(first_tasks),
        source_unchanged=True,baseline_9k_sources_match=True,normalization_matches=True,
        sensitivity_samples=len(sensitivity_results),checkpoint=str(args.checkpoint)))
    write_json(args.output/"progress.json",dict(status="complete",episodes=75,total=75,updated_unix=time.time()))


if __name__=="__main__":
    main()

"""Small deterministic recorded-data evaluation; execute in the OpenPI uv env.

Uses official policy transforms and Pi0.compute_loss_with_breakdown(train=False).
No physics, gradients, updates, training configuration or checkpoint changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def anchors(length: int, horizon: int, count: int) -> list[int]:
    if length < horizon or count < 1:
        raise ValueError("need at least one full chunk and a positive sample count")
    return sorted(set(np.linspace(0, length - horizon, count, dtype=int).tolist()))


def action_metrics(prediction, truth):
    a, b = np.asarray(prediction), np.asarray(truth)
    if a.shape != b.shape or a.shape[-1] != 7:
        raise ValueError("expected matching [..., 7] action arrays")
    error = a - b
    translation = np.linalg.norm(error[..., :3], axis=-1) * 1000
    rotation = np.rad2deg(np.linalg.norm(error[..., 3:6], axis=-1))
    active = np.linalg.norm(b[..., 3:6], axis=-1) >= np.deg2rad(.5)
    return dict(
        translation_mean_mm=float(translation.mean()),
        translation_p95_mm=float(np.percentile(translation, 95)),
        rotation_mean_deg=float(rotation.mean()),
        rotation_p95_deg=float(np.percentile(rotation, 95)),
        gripper_sign_accuracy=float(((a[..., 6] >= 0) == (b[..., 6] >= 0)).mean()),
        active_rotation_rows=int(active.sum()),
        active_rotation_mean_error_deg=float(rotation[active].mean()) if active.any() else None,
        active_rotation_amplitude_ratio=float(
            np.linalg.norm(a[..., 3:6], axis=-1)[active].sum()
            / np.linalg.norm(b[..., 3:6], axis=-1)[active].sum()
        ) if active.any() else None,
    )


def read_selected_video(path, selected, expected_count):
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    found = {}
    try:
        meta = next(reader)
        width, height = meta["size"]
        count = 0
        for index, encoded in enumerate(reader):
            count += 1
            if index in selected:
                found[index] = np.frombuffer(encoded, np.uint8).reshape(height, width, 3).copy()
        if count != expected_count or set(found) != set(selected):
            raise ValueError(f"video/trajectory mismatch: {path}")
    finally:
        reader.close()
    return found


def write_json(path, payload):
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=encode))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-plan", type=Path, required=True)
    parser.add_argument("--samples-per-episode", type=int, default=4)
    parser.add_argument("--mc-draws", type=int, default=4)
    args = parser.parse_args()
    if args.mc_draws < 1:
        raise ValueError("mc-draws must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project_root))
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils
    from openpi.training import config
    from tasktol.policies.openpi.client import franka_mujoco_observation

    cfg = config.get_config("pi05_franka_mujoco_state_action7_lora")
    assert cfg.model.discrete_state_input and cfg.model.action_dim == 32
    assert cfg.model.action_loss_groups == (("action", 0, 7, 1.0),)
    print("Loading official policy/checkpoint and checkpoint normalization", flush=True)
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    model.eval()
    # Exactly the same seven-dimension mean, just a disjoint diagnostic breakdown.
    # (3/7)*mean(xyz) + (3/7)*mean(rot) + (1/7)*mean(gripper) == mean(action7).
    model.action_loss_groups = (("translation", 0, 3, 3/7), ("rotation", 3, 6, 3/7), ("gripper", 6, 7, 1/7))
    evaluate = nnx_utils.module_jit(model.compute_loss_with_breakdown)
    seeds = json.loads(args.seed_plan.read_text())
    root = args.project_root / "datasets/franka_100_nominal/panda"
    manifests = {p.parent.name: p for p in root.glob("*/*/manifest.json")}
    records = []
    episode_checksums = []
    for task, task_seeds in seeds.items():
        manifest = json.loads(manifests[task].read_text())
        for seed in task_seeds:
            entry = next(e for e in manifest["episodes"] if e["seed"] == seed and e["success"])
            episode = manifests[task].parent / entry["path"]
            trajectory_path = episode / "trajectory.json"
            raw = trajectory_path.read_bytes()
            document = json.loads(raw)
            frames = document["trajectory"]
            horizon = cfg.model.action_horizon
            indices = anchors(len(frames), horizon, args.samples_per_episode)
            selected = set(indices)
            main = read_selected_video(episode / "main_rgb.mp4", selected, len(frames))
            wrist = read_selected_video(episode / "wrist_rgb.mp4", selected, len(frames))
            episode_checksums.append(dict(path=str(trajectory_path), sha256=hashlib.sha256(raw).hexdigest()))
            for index in indices:
                frame = frames[index]
                fingers = frame["gripper_state"]["finger_positions_m"]
                obs = franka_mujoco_observation(
                    frame["ee_state"]["position_m"], frame["ee_state"]["rotation_vector_base_rad"],
                    fingers, main[index], wrist[index], document["episode"]["instruction"],
                )
                truth = np.asarray([f["action"] for f in frames[index:index + horizon]], np.float32)
                inputs = policy._input_transform(dict(obs, actions=truth))
                inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
                observation = model_lib.Observation.from_dict(inputs)
                losses = []
                started = time.perf_counter()
                stable_seed = int.from_bytes(hashlib.blake2s(f"42:{task}:{seed}:{index}".encode(), digest_size=4).digest(), "little")
                for draw in range(args.mc_draws):
                    key = jax.random.fold_in(jax.random.key(stable_seed), draw)
                    # Omit the optional flag: its Python default is False.
                    # Passing it through module_jit's **kwargs traces a bool.
                    loss, breakdown = evaluate(key, observation, inputs["actions"])
                    losses.append(dict(total=float(np.asarray(loss).mean()), **{
                        name: float(np.asarray(value).mean()) for name, value in breakdown.items()
                    }))
                noise = np.random.default_rng(stable_seed).standard_normal((horizon, cfg.model.action_dim)).astype(np.float32)
                predicted = policy.infer(obs, noise=noise)["actions"]
                records.append(dict(
                    task=task, seed=seed, frame_index=index, phase=frame["phase"],
                    stable_seed=stable_seed, losses=losses, truth=truth,
                    prediction=predicted, physical_errors=action_metrics(predicted, truth),
                    elapsed_s=time.perf_counter() - started,
                ))
                print(f"[{len(records)}/{sum(map(len,seeds.values())) * args.samples_per_episode}] {task} seed={seed} frame={index}: loss={np.mean([r['total'] for r in losses]):.5f}", flush=True)
            write_json(args.output / "samples.json", dict(complete=False, samples=records))
    for item in episode_checksums:
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
    def summary(subset):
        loss = np.array([[r["total"] for r in c["losses"]] for c in subset])
        result = dict(
            anchors=len(subset), flow_loss_mean=float(loss.mean()),
            flow_loss_mc_draw_means=loss.mean(axis=0).tolist(),
            flow_loss_sample_p50=float(np.median(loss.mean(axis=1))),
            flow_loss_sample_p95=float(np.percentile(loss.mean(axis=1), 95)),
            flow_loss_groups={name: float(np.mean([d[f"loss/{name}"] for c in subset for d in c["losses"]])) for name in ("translation", "rotation", "gripper")},
            generated_action_errors=action_metrics(
                np.stack([c["prediction"] for c in subset]), np.stack([c["truth"] for c in subset]),
            ),
        )
        return result
    result = dict(
        complete=True, policy_config=cfg.name, checkpoint=str(args.checkpoint),
        dataset="franka_100_nominal", evaluation_split="training examples, not held-out validation",
        state_enabled=True, horizon=cfg.model.action_horizon, samples_per_episode=args.samples_per_episode,
        selection="4 deterministic equally spaced full-horizon anchors per episode; no end padding",
        mc_draws=args.mc_draws, seed_base=42, augmentation=False, gradients=False,
        flow_loss_definition="official flow-matching velocity-field MSE, normalized action7 dimensions only; 25 padded dims excluded",
        flow_loss_breakdown_identity="total = (3*translation + 3*rotation + gripper)/7",
        source_trajectories_unchanged=True, source_trajectories=episode_checksums,
        overall=summary(records), by_task={task: summary([c for c in records if c["task"] == task]) for task in seeds},
    )
    write_json(args.output / "samples.json", dict(complete=True, samples=records))
    write_json(args.output / "summary.json", result)
    print(json.dumps(result["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()

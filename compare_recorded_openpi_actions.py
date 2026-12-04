"""Read-only recorded-observation diagnostic using the managed OpenPI server."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import threading

from tasktol.config import DEFAULT_REPLAN_STEPS


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    document = json.loads((output / "comparison.json").read_text())
    replan_steps = document["replan_steps"]
    with (output / "action_comparison.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["executed_prefix"] == "True"]
    t = np.array([float(r["frame_index"]) / 10 for r in rows])
    fig, axes = plt.subplots(7, 1, figsize=(14, 14), sharex=True)
    for i, axis in enumerate(("dx", "dy", "dz", "rx", "ry", "rz", "gripper")):
        scale = 1000 if i < 3 else 180 / np.pi if i < 6 else 1
        axes[i].plot(t, [float(r[f"truth_{axis}"]) * scale for r in rows], label="Ground truth", color="black", lw=1.4)
        axes[i].plot(t, [float(r[f"pred_{axis}"]) * scale for r in rows],
                     label=f"9k prediction (first {replan_steps}/chunk)", color="#df692b", lw=1.1)
        for start in sorted({int(r["chunk_start"]) for r in rows}):
            axes[i].axvline(start / 10, color="gray", alpha=.15, lw=.7)
        axes[i].set_ylabel(axis + (" (mm)" if i < 3 else " (deg)" if i < 6 else ""))
        axes[i].grid(alpha=.2)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Recorded frame index / 10 (filtered timeline, seconds)")
    fig.suptitle("Whiteboard seed 6: teacher-forced recorded observations, local checkpoint 9000")
    fig.tight_layout()
    fig.savefig(output / "action_overlay.png", dpi=150)
    plt.close(fig)
    offsets = document["by_offset"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, label in zip(axes, ("translation_mean_mm", "rotation_mean_deg", "gripper_accuracy"), ("Mean translation error (mm)", "Mean rotation increment error (deg)", "Gripper sign accuracy")):
        ax.plot([int(k) + 1 for k in offsets], [v[key] for v in offsets.values()], "o-")
        ax.set(xlabel="Offset within predicted chunk (1-16)", ylabel=label)
        ax.axvline(replan_steps + 0.5, ls="--", color="gray")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "horizon_errors.png", dpi=150)
    plt.close(fig)
    chunks = json.loads((output / "inferences.json").read_text())["inferences"]
    eligible = [c for c in chunks if c["valid_truth_length"] >= replan_steps]
    def mean_error(c):
        a, b = np.array(c["response"]["actions"])[:replan_steps], np.array(c["truth"])[:replan_steps]
        return np.linalg.norm(a[:, :3] - b[:, :3], axis=1).mean()
    transition = next((c for c in eligible if len(set(np.array(c["truth"])[:replan_steps, 6] >= 0)) > 1), eligible[0])
    selected = [chunks[0], transition, max(eligible, key=mean_error)]
    fig, axes = plt.subplots(7, 3, figsize=(15, 13), sharex=True)
    for col, chunk in enumerate(selected):
        a, b = np.array(chunk["response"]["actions"]), np.array(chunk["truth"])
        for i, axis in enumerate(("dx", "dy", "dz", "rx", "ry", "rz", "gripper")):
            scale = 1000 if i < 3 else 180 / np.pi if i < 6 else 1
            ax = axes[i, col]
            ax.plot(np.arange(len(b)) + 1, b[:, i] * scale, "o-", ms=3, color="black", label="Ground truth")
            ax.plot(np.arange(len(a)) + 1, a[:, i] * scale, "o-", ms=3, color="#df692b", label="Prediction")
            ax.axvline(replan_steps + 0.5, color="gray", ls="--")
            ax.grid(alpha=.2)
            if col == 0:
                ax.set_ylabel(axis + (" (mm)" if i < 3 else " (deg)" if i < 6 else ""))
        axes[0, col].set_title(f"Observation frame {chunk['source_frame_index']}")
        axes[-1, col].set_xlabel("Predicted chunk step (1-16)")
    axes[0, 0].legend()
    fig.suptitle("Full action chunks: initial approach / gripper transition / worst mean translation error")
    fig.tight_layout()
    fig.savefig(output / "action_chunks.png", dpi=150)
    plt.close(fig)


def main():
    from tasktol.benchmark.offline_observation_runner import compare_recorded_actions
    from tasktol.benchmark.openpi_services import ManagedOpenPIServices, OpenPIServiceConfig
    from tasktol.benchmark.openpi_parallel import _ready_and_warm
    from tasktol.policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--openpi-root", default="/media/czl/sata/franka_my_code/openpi")
    parser.add_argument("--policy-config", default="pi05_tasktol_mix20_4xloss_7gpu_9k")
    parser.add_argument("--asset-id", default="caozilin/franka_nominal80_tolerance20_potpost001_dsp16_20261027")
    parser.add_argument("--port", type=int, default=8029)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--replan-steps", type=int, default=DEFAULT_REPLAN_STEPS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pool = ManagedOpenPIServices(OpenPIServiceConfig(
        gpu_ids=(0,), openpi_root=args.openpi_root, policy_config=args.policy_config,
        checkpoint=args.checkpoint, asset_id=args.asset_id, uv="/snap/astral-uv/current/bin/uv",
        port_base=args.port, local_port_base=args.port, memory_fraction=.70,
    ), args.output / "services")
    stop = threading.Event()
    policy = None
    pulse_errors = []
    def pulse():
        while not stop.wait(2):
            try:
                pool.pulse()
            except Exception as error:
                pulse_errors.append(str(error))
                return
    thread = None
    try:
        pool.start()
        _ready_and_warm(pool, args.output, {"jobs": [{"config": {"tolerance_mode": "off"}}]})
        thread = threading.Thread(target=pulse, daemon=True)
        thread.start()
        policy = OpenPIWebsocketPolicy(OpenPIClientConfig(port=args.port, request_timeout=180, sampling_seed=args.sampling_seed))
        result = compare_recorded_actions(policy, args.episode, args.output, replan_steps=args.replan_steps)
        if pulse_errors:
            raise RuntimeError(pulse_errors)
        try:
            plot(args.output)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            # The simulation environment intentionally has no plotting extras.
            # Reuse the existing OpenPI environment; never install dependencies.
            subprocess.run([
                "/snap/astral-uv/current/bin/uv", "run", "--no-sync", "python", "-c",
                "import runpy,sys; from pathlib import Path; runpy.run_path(sys.argv[1])['plot'](Path(sys.argv[2]))",
                str(Path(__file__).resolve()), str(args.output.resolve()),
            ], cwd=args.openpi_root, check=True)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        stop.set()
        if thread:
            thread.join(timeout=5)
        if policy:
            policy.close()
        pool.close()


if __name__ == "__main__":
    main()

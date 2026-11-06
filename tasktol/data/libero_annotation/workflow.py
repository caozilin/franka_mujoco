"""Prepare immutable LIBERO inputs, then invoke the maintained DSP annotator."""

import fcntl
from pathlib import Path
import os
import signal
import subprocess

from .scene import prepare_scene
from .segmentation import adapt_frames
from .source import load_episode, read, sha, write


def prepare_episode(source, *, openpi_root, output_root, mask_table, robosuite_assets=None, clearance_epsilon_m=1e-6):
    output = Path(output_root) / source.suite / f"task_{source.task_id:02d}" / source.demo
    output.mkdir(parents=True, exist_ok=True)
    episode = load_episode(source)
    model, data, handles, metadata = prepare_scene(episode, openpi_root, robosuite_assets)
    frames, subtasks, mapping = adapt_frames(episode, model, data, handles, read(mask_table))
    package_root = Path(__file__).resolve().parents[2]
    project_root = package_root.parent
    files = [
        *sorted(package_root.rglob("*.py")),
        *[
            project_root / name
            for name in (
                "label_franka_nominal_dsp.py",
                "literature_botorch_search.py",
                "botorch_joint_search.py",
                "benchmark_reduced_joint_init_t1_60.py",
                "recover_dsp_random_fit.py",
            )
        ],
    ]
    provenance = dict(
        adapter="libero_robot_table_dsp_relative_clearance_v3",
        clearance_policy=dict(type="baseline_relative_clearance_v1", minimum_m=.005, epsilon_m=clearance_epsilon_m),
        input_sha256=episode["input_sha256"],
        source_code_sha256={str(p): sha(p) for p in files},
        mask_table_sha256=sha(mask_table),
        authored_angle_use="per-axis signed search upper bounds from authored degrees; strict zero axes",
        control_hz=20,
        source_segmentation=mapping,
    )
    names = [
        dict(label=s.label, APP_mask=list(s.pregrasp.ranged_axes), EXEC_mask=list(s.postgrasp.ranged_axes),
             APP_caps_deg=m["APP_caps_deg"], EXEC_caps_deg=m["EXEC_caps_deg"])
        for s, m in zip(subtasks, mapping, strict=True)
    ]
    payload = dict(
        source=dict(
            episode_index=source.episode_index,
            suite=source.suite,
            task_id=source.task_id,
            demo=source.demo,
            frames=source.frames,
            folder=str(source.folder),
            recording_sha256=source.recording_sha256,
        ),
        frames=list(frames),
        subtasks=names,
        metadata=metadata,
        provenance=provenance,
    )
    path = output / "prepared_input.json"
    if path.exists() and read(path) != payload:
        raise ValueError("Prepared source/code changed; use a new output directory")
    write(path, payload)
    return path


def annotate_episode(source, *, openpi_root, output_root, mask_table, robosuite_assets=None, extra=16, preflight=False, clearance_epsilon_m=1e-6):
    request_path = Path(output_root) / "annotation_request.json"
    if request_path.exists():
        request = read(request_path)
        if sha(mask_table) != request["mask_table_sha256"]:
            raise ValueError("Frozen batch authored caps changed")
        for name, digest in request["code_sha256"].items():
            if sha(name) != digest:
                raise ValueError(f"Frozen batch source changed: {name}")
    output = Path(output_root) / source.suite / f"task_{source.task_id:02d}" / source.demo
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = prepare_episode(
            source,
            openpi_root=openpi_root,
            output_root=output_root,
            mask_table=mask_table,
            robosuite_assets=robosuite_assets,
            clearance_epsilon_m=clearance_epsilon_m,
        )
    # Source reading uses the already installed LIBERO/h5py environment. DSP
    # runs in the project's existing BoTorch environment, with portable JSON
    # and robot-only XML between them. No dependency install or environment mixing.
    project = Path(__file__).resolve().parents[3]
    command = [
        str(project / ".venv/bin/python"),
        "-u",
        str(project / "annotate_libero_tolerance.py"),
        "--search-prepared",
        str(path),
        "--extra",
        str(extra),
    ]
    if preflight:
        command.append("--preflight")
    with (output / "search.log").open("a") as log:
        process = subprocess.Popen(command, cwd=project, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait()
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    status_path = output / "annotation_status.json"
    if code and not status_path.exists():
        raise RuntimeError(f"DSP worker failed (exit {code}); inspect {output}/search.log")
    for name, digest in read(path)["provenance"]["input_sha256"].items():
        if name != "source_xml_sha256" and sha(name) != digest:
            raise ValueError("Source changed during annotation")
    return read(status_path)

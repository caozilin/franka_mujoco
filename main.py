"""Lightweight supervisor for disposable, single-scene MuJoCo workers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


_WORKER_FLAG = "--_scene-worker"
_HANDOFF_FLAG = "--_scene-handoff"
_DEFAULT_SCENE = "Geometry Plate - Upright Box"
_DEFAULT_SCENE_GROUP = "training_tasks"


def _worker_environment(project_root: Path | None = None) -> dict[str, str]:
    """Expose an optional user-local IPOPT runtime to disposable workers."""
    root = Path(__file__).resolve().parent if project_root is None else project_root
    runtime_root = root / ".runtime" / "ipopt" / "usr" / "lib"
    native_paths = (
        runtime_root,
        runtime_root / "x86_64-linux-gnu",
    )
    environment = os.environ.copy()
    if (runtime_root / "libipopt.so.1").is_file():
        inherited = environment.get("LD_LIBRARY_PATH", "")
        entries = [str(path) for path in native_paths]
        if inherited:
            entries.append(inherited)
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(entries)
    return environment


def _extract_option(arguments: list[str], option: str, default: str) -> str:
    for index, argument in enumerate(arguments):
        if argument == option and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith(option + "="):
            return argument.split("=", 1)[1]
    return default


def _replace_option(arguments: list[str], option: str, value: str) -> list[str]:
    result: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
            continue
        if argument == option:
            skip = True
            continue
        if argument.startswith(option + "="):
            continue
        result.append(argument)
    return [*result, option, value]


def _remove_option(arguments: list[str], option: str) -> list[str]:
    result: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
            continue
        if argument == option:
            skip = True
            continue
        if argument.startswith(option + "="):
            continue
        result.append(argument)
    return result


def _worker_main(arguments: list[str]) -> int:
    handoff_path = Path(_extract_option(arguments, _HANDOFF_FLAG, ""))
    cleaned: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
            continue
        if argument == _WORKER_FLAG:
            continue
        if argument == _HANDOFF_FLAG:
            skip = True
            continue
        if argument.startswith(_HANDOFF_FLAG + "="):
            continue
        cleaned.append(argument)

    # Heavy imports deliberately occur only in the disposable worker.  The
    # supervisor never imports MuJoCo, NumPy, meshes, or renderer libraries.
    from tasktol.teleop.app import parse_args, run

    sys.argv = [sys.argv[0], *cleaned]
    next_scene = run(parse_args(default_fixed_training=True))
    handoff_path.write_text(json.dumps(next_scene, ensure_ascii=False), encoding="utf-8")
    return 0


def supervise(arguments: list[str]) -> int:
    scene_name = _extract_option(arguments, "--scene", _DEFAULT_SCENE)
    scene_group = _extract_option(arguments, "--scene-group", _DEFAULT_SCENE_GROUP)
    scene_choice = _extract_option(arguments, "--scene-choice", "")
    robot_uid = _extract_option(arguments, "--robot", "panda")
    domain_seed = _extract_option(arguments, "--domain-seed", "")
    workspace_boundary: bool | None = None
    while True:
        with tempfile.NamedTemporaryFile(prefix="franka_scene_", suffix=".json", delete=False) as file:
            handoff_path = Path(file.name)
        handoff_path.unlink(missing_ok=True)
        worker_arguments = _replace_option(arguments, "--scene", scene_name)
        worker_arguments = _replace_option(worker_arguments, "--scene-group", scene_group)
        if scene_choice:
            worker_arguments = _replace_option(worker_arguments, "--scene-choice", scene_choice)
        else:
            # Let the UI resolve the logical training-task choice from the
            # runtime scene on the first launch.
            worker_arguments = _remove_option(worker_arguments, "--scene-choice")
        worker_arguments = _replace_option(worker_arguments, "--robot", robot_uid)
        if domain_seed:
            worker_arguments = _replace_option(worker_arguments, "--domain-seed", domain_seed)
        if workspace_boundary is not None:
            worker_arguments = [
                argument for argument in worker_arguments
                if argument not in ("--workspace-boundary", "--no-workspace-boundary")
            ]
            worker_arguments.append(
                "--workspace-boundary" if workspace_boundary else "--no-workspace-boundary"
            )
        command = [
            sys.executable, str(Path(__file__).resolve()),
            _WORKER_FLAG, _HANDOFF_FLAG, str(handoff_path),
            *worker_arguments,
        ]
        worker = subprocess.Popen(command, env=_worker_environment())
        try:
            exit_code = worker.wait()
        except KeyboardInterrupt:
            worker.terminate()
            worker.wait()
            handoff_path.unlink(missing_ok=True)
            return 130
        if exit_code != 0:
            handoff_path.unlink(missing_ok=True)
            return exit_code
        try:
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return 1
        finally:
            handoff_path.unlink(missing_ok=True)
        if handoff is None:
            return 0
        if isinstance(handoff, str):
            scene_name = handoff
        else:
            scene_name = str(handoff["scene"])
            scene_group = str(handoff.get("scene_group", scene_group))
            scene_choice = str(handoff.get("scene_choice", scene_choice))
            robot_uid = str(handoff["robot"])
            domain_seed = str(handoff.get("domain_seed", domain_seed))
            workspace_boundary = handoff.get("workspace_boundary", workspace_boundary)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if _WORKER_FLAG in arguments:
        raise SystemExit(_worker_main(arguments))
    raise SystemExit(supervise(arguments))

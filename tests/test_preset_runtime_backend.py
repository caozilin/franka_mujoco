from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_PATH = PROJECT_ROOT / "tasktol/simulation/preset_runtime.py"
PRODUCTION_PATHS = (
    PROJECT_ROOT / "tasktol/teleop/app.py",
    PROJECT_ROOT / "tasktol/counterfactual/runner.py",
    PROJECT_ROOT / "tasktol/data/collector.py",
    PROJECT_ROOT / "tasktol/benchmark/environment.py",
)


def _calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def test_only_canonical_backend_steps_mujoco_and_updates_tracker() -> None:
    backend_calls = _calls(BACKEND_PATH)
    assert any(
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "mujoco"
        and call.func.attr == "mj_step"
        for call in backend_calls
    )
    for path in PRODUCTION_PATHS:
        for call in _calls(path):
            if not isinstance(call.func, ast.Attribute):
                continue
            assert call.func.attr != "mj_step", path
            assert not (
                call.func.attr == "update"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in {"joint_tracker", "tracker"}
            ), path


def test_every_production_entry_uses_the_single_backend_interface() -> None:
    for path in PRODUCTION_PATHS:
        source = path.read_text(encoding="utf-8")
        assert "PresetSimulationBackend" in source, path
        assert "teleop.runtime" not in source, path

    assert not (PROJECT_ROOT / "tasktol/teleop/runtime.py").exists()

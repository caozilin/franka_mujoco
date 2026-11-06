"""Data-only annotation JSON I/O and saved-layout discovery; no search policy."""
from pathlib import Path
from typing import Any
import json
import hashlib
import numpy as np
from .task_sets import training_tasks
from ..simulation.layouts import load_custom_layout


def write_json(path: Path, value: Any) -> None:
    def scalar(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=scalar) + "\n")
    temporary.replace(path)


def discover(layout_root: Path) -> list[dict[str, Any]]:
    cases = []
    for path in sorted(layout_root.glob("*/*.json")):
        layout = load_custom_layout(path)
        for scene, task in training_tasks():
            if layout.scene != scene.runtime_scene:
                continue
            cases.append({
                "scene_id": scene.scene_id, "task_id": task.task_id,
                "runtime_scene": scene.runtime_scene,
                "runtime_task": task.runtime_task,
                "instruction": task.instructions[0], "robot": layout.robot,
                "layout_name": path.stem, "source_path": str(path.resolve()),
                # -1 is the UI's unseeded export; placement is replaced by
                # the saved layout, so use a deterministic simulation seed.
                "seed": max(0, layout.source_seed),
                "layout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "variant_index": layout.variant_index,
            })
    return cases

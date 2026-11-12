"""Read-only episode discovery and frame/action provenance; no simulation."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from ..trial_io import read_json


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return read_json(path)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class EpisodeSource:
    episode_index: int
    suite: str
    task_id: int
    demo: str
    frames: int
    folder: Path
    recording_sha256: str


def discover(raw_dir, source_index):
    """Follow the same immutable source list as the current LeRobot dataset."""
    raw_dir = Path(raw_dir).resolve()
    index = read(source_index)
    if sha(raw_dir / "manifest.json") != index["manifest_sha256"] or index["fps"] != 20:
        raise ValueError("Source dataset manifest/frequency differs from conversion index")
    sources = []
    for row in index["sources"]:
        recording = (raw_dir.parent / row["recording"]).resolve()
        if not recording.is_relative_to(raw_dir.parent):
            raise ValueError("Recording is outside the audited dataset roots")
        sources.append(
            EpisodeSource(
                row["episode_index"],
                row["suite"],
                row["task_id"],
                row["demo"],
                row["frames"],
                recording.parent,
                row["recording_sha256"],
            )
        )
    keys = [(s.suite, s.task_id, s.demo) for s in sources]
    if len(set(keys)) != len(keys) or [s.episode_index for s in sources] != list(range(len(sources))):
        raise ValueError("Duplicate or unordered source episode index")
    return tuple(sources)


def select_first_successful_per_task(sources, count):
    """Select audited successful demos by original numeric ID, independently of labels."""
    from collections import defaultdict
    if type(count) is not int or count < 1:
        raise ValueError("Require a positive per-task sample count")
    groups = defaultdict(list)
    for source in sources:
        groups[(source.suite, source.task_id)].append(source)
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    if set(groups) != {(s, t) for s in suites for t in range(10)}:
        raise ValueError("Require all40 audited LIBERO tasks")
    selected = []
    for suite in suites:
        for task in range(10):
            candidates = sorted(groups[(suite, task)], key=lambda s: int(s.demo.removeprefix("demo_")))
            if len(candidates) < count:
                raise ValueError(f"Not enough successful demos for {suite}/{task:02d}")
            selected.extend(candidates[:count])
    return tuple(selected)


def load_episode(source):
    import h5py

    folder = source.folder
    report = read(folder / "report.json")
    rows = read(folder / "trajectory.json")
    if not report["success"] or report["mode"] != "off" or len(rows) != source.frames:
        raise ValueError("Annotation source must be a complete nominal episode")
    if sha(folder / "recording.hdf5") != source.recording_sha256:
        raise ValueError("Recording no longer matches the audited dataset")
    with np.load(folder / "states.npz", allow_pickle=False) as z:
        states = z["pre_action_states"].copy()
    if states.shape[0] != len(rows) or not np.isfinite(states).all():
        raise ValueError("Invalid recorded pre-action states")
    with h5py.File(folder / "recording.hdf5", "r") as f:
        group = f["data"][source.demo]
        original = Path(group.attrs["source_hdf5"]).resolve()
        if int(f.attrs["control_hz"]) != 20 or not group.attrs["success"]:
            raise ValueError("Expected a successful 20Hz recording")
        if not np.array_equal(group["states"][()], states):
            raise ValueError("Recording states differ from trajectory archive")
        actions = group["actions"][()]
    if not np.array_equal(actions, np.asarray([r["action"] for r in rows])):
        raise ValueError("Physical actions differ between trajectory and recording")
    with h5py.File(original, "r") as f:
        xml = str(f["data"][source.demo].attrs["model_file"])
    with h5py.File(folder / "state_reference.hdf5", "r") as f:
        if not np.array_equal(f["actions"][()], actions):
            raise ValueError("Reference actions differ from recorded nominal actions")
        anchor_position = f["positions"][0]
        anchor_rotation = f["rotations"][0]
        positions = f["positions"][1:]
        rotations = f["rotations"][1:]
    for i, row in enumerate(rows):
        if row["aborted"] or row["effective_mask"] != "000" or not row["optimizer"]["feasible"]:
            raise ValueError("Non-nominal or rejected source frame")
        if row["index"] != i or not np.isclose(row["time_s"], i / 20, atol=1e-10, rtol=0):
            raise ValueError("Source frame timestamps are not unchanged 20Hz")
    inputs = {
        str(folder / name): sha(folder / name)
        for name in ("trajectory.json", "states.npz", "report.json", "state_reference.hdf5", "recording.hdf5")
    }
    inputs["source_xml_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
    return dict(
        source=source,
        rows=rows,
        states=states,
        actions=actions,
        xml=xml,
        anchor_position=anchor_position,
        anchor_rotation=anchor_rotation,
        positions=positions,
        rotations=rotations,
        input_sha256=inputs,
        original_hdf5=str(original),
        report=report,
    )

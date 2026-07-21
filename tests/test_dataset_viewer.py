"""Read-only API and byte-range checks for the local dataset viewer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from tasktol.data.viewer import DatasetCatalog, create_server


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(root: Path) -> tuple[str, str]:
    dataset_name = "blocks_task"
    episode_name = "episode_0000_seed_-1"
    dataset = root / dataset_name
    episode = dataset / episode_name
    episode.mkdir(parents=True)
    _write_json(dataset / "task_metadata.json", {
        "schema_version": "3.0", "scene": "Blocks", "task_id": "Blue block -> plate",
        "task_name": "Place the block", "frequency_hz": 10.0,
    })
    _write_json(dataset / "instructions.json", {"instructions": ["Place the block"]})
    _write_json(dataset / "manifest.json", {
        "instruction_file": "instructions.json",
        "episodes": [{"path": episode_name, "seed": -1, "frames": 1, "success": True}],
    })
    _write_json(episode / "trajectory.json", {
        "episode": {"seed": -1}, "stage_annotations": [], "trajectory": [{"index": 0}],
    })
    (episode / "main_rgb.mp4").write_bytes(bytes(range(32)))
    (episode / "wrist_rgb.mp4").write_bytes(bytes(range(32, 64)))
    return dataset_name, episode_name


def test_catalog_and_http_range() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        dataset_name, episode_name = _fixture(root)
        catalog = DatasetCatalog(root)
        listed = catalog.list_datasets()
        assert len(listed) == 1
        assert listed[0]["relative_path"] == dataset_name
        episode_payload = catalog.episode(dataset_name, episode_name)
        assert episode_payload["trajectory"][0]["index"] == 0
        camera = episode_payload["viewer"]["default_main_camera"]
        assert camera["source"] == "unrandomized MuJoCo front_view"
        assert abs(np.linalg.norm(camera["forward_world"]) - 1.0) < 1e-9

        server = create_server(root, port=0)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            with urlopen(f"{base}/api/datasets") as response:
                assert json.load(response)["datasets"][0]["task_id"] == "Blue block -> plate"
            query = urlencode({"dataset": dataset_name, "episode": episode_name, "stream": "main_rgb.mp4"})
            request = Request(f"{base}/media?{query}", headers={"Range": "bytes=4-9"})
            with urlopen(request) as response:
                assert response.status == 206
                assert response.headers["Content-Range"] == "bytes 4-9/32"
                assert response.read() == bytes(range(4, 10))
            with urlopen(f"{base}/") as response:
                html = response.read().decode("utf-8")
                assert "TaskTol Dataset Studio" in html
                assert "data-speed=\"0.5\"" in html
                assert "actionTranslationChart" in html
                assert "actionRotationChart" in html
                assert "actionGripperChart" in html
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    test_catalog_and_http_range()
    print("Dataset viewer API and media-range checks passed")

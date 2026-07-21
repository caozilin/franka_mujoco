"""Serve TaskTol datasets and the local browser visualizer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import mimetypes
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser


STATIC_ROOT = Path(__file__).with_name("static")
MEDIA_NAMES = frozenset(("main_rgb.mp4", "wrist_rgb.mp4"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _nominal_main_camera(scene: str) -> dict[str, Any]:
    """Return the unrandomized MuJoCo front-camera basis for spatial plots."""
    import mujoco

    from ...simulation.loader import load_scene_model

    model = load_scene_model(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_view")
    if camera_id < 0:
        raise RuntimeError(f"Scene {scene!r} has no front_view camera")
    rotation = data.cam_xmat[camera_id].reshape(3, 3)
    return {
        "position_m": data.cam_xpos[camera_id].tolist(),
        "right_world": rotation[:, 0].tolist(),
        "up_world": rotation[:, 1].tolist(),
        "forward_world": (-rotation[:, 2]).tolist(),
        "source": "unrandomized MuJoCo front_view",
    }


@dataclass(frozen=True)
class DatasetRecord:
    relative_path: str
    metadata: dict[str, Any]
    manifest: dict[str, Any]
    instructions: Any

    def as_index_entry(self) -> dict[str, Any]:
        episodes = self.manifest.get("episodes", [])
        return {
            "relative_path": self.relative_path,
            "scene": self.metadata.get("scene", "Unknown scene"),
            "task_id": self.metadata.get("task_id", self.relative_path),
            "task_name": self.metadata.get("task_name", self.metadata.get("task_id", self.relative_path)),
            "frequency_hz": self.metadata.get("frequency_hz", 10.0),
            "episode_count": len(episodes),
            "episodes": episodes,
        }


class DatasetCatalog:
    """Read-only, path-confined access to TaskTol dataset directories."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

    def _resolve(self, relative_path: str) -> Path:
        candidate = (self.root / unquote(relative_path)).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("Path escapes the dataset root")
        return candidate

    def _record(self, relative_path: str) -> DatasetRecord:
        directory = self._resolve(relative_path)
        manifest_path = directory / "manifest.json"
        metadata_path = directory / "task_metadata.json"
        if not manifest_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"Not a TaskTol dataset: {relative_path}")
        manifest = _read_json(manifest_path)
        metadata = _read_json(metadata_path)
        instruction_name = manifest.get(
            "instruction_file", metadata.get("instruction_file", "instructions.json")
        )
        instruction_path = directory / str(instruction_name)
        instructions = _read_json(instruction_path) if instruction_path.is_file() else []
        normalized = directory.relative_to(self.root).as_posix()
        return DatasetRecord(normalized, metadata, manifest, instructions)

    def list_datasets(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for manifest_path in sorted(self.root.rglob("manifest.json")):
            if "failed_episodes" in manifest_path.parts:
                continue
            directory = manifest_path.parent
            if not (directory / "task_metadata.json").is_file():
                continue
            relative = directory.relative_to(self.root).as_posix()
            records.append(self._record(relative).as_index_entry())
        return records

    def dataset_details(self, relative_path: str) -> dict[str, Any]:
        record = self._record(relative_path)
        return {
            "relative_path": record.relative_path,
            "metadata": record.metadata,
            "manifest": record.manifest,
            "instructions": record.instructions,
        }

    def episode(self, relative_path: str, episode_path: str) -> dict[str, Any]:
        record = self._record(relative_path)
        known_paths = {
            str(item.get("path")) for item in record.manifest.get("episodes", [])
        }
        if episode_path not in known_paths:
            raise FileNotFoundError(f"Unknown episode: {episode_path}")
        trajectory_path = self._resolve(
            f"{record.relative_path}/{episode_path}/trajectory.json"
        )
        payload = _read_json(trajectory_path)
        payload["dataset"] = {
            "relative_path": record.relative_path,
            "metadata": record.metadata,
            "instructions": record.instructions,
        }
        payload["viewer"] = {
            # Deliberately independent of this episode's camera domain
            # randomization: spatial plots always start in the canonical main
            # RGB orientation requested for cross-episode comparison.
            "default_main_camera": _nominal_main_camera(
                str(record.metadata.get("scene", "Blocks"))
            ),
        }
        return payload

    def media(self, relative_path: str, episode_path: str, stream: str) -> Path:
        if stream not in MEDIA_NAMES:
            raise FileNotFoundError(f"Unknown video stream: {stream}")
        record = self._record(relative_path)
        known_paths = {
            str(item.get("path")) for item in record.manifest.get("episodes", [])
        }
        if episode_path not in known_paths:
            raise FileNotFoundError(f"Unknown episode: {episode_path}")
        path = self._resolve(f"{record.relative_path}/{episode_path}/{stream}")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path


class DatasetViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], catalog: DatasetCatalog) -> None:
        super().__init__(address, DatasetViewerHandler)
        self.catalog = catalog


class DatasetViewerHandler(BaseHTTPRequestHandler):
    server: DatasetViewerServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/datasets":
                self._send_json({"datasets": self.server.catalog.list_datasets()})
                return
            if parsed.path == "/api/dataset":
                query = parse_qs(parsed.query)
                self._send_json(self.server.catalog.dataset_details(self._one(query, "dataset")))
                return
            if parsed.path == "/api/episode":
                query = parse_qs(parsed.query)
                self._send_json(self.server.catalog.episode(
                    self._one(query, "dataset"), self._one(query, "episode")
                ))
                return
            if parsed.path == "/media":
                query = parse_qs(parsed.query)
                path = self.server.catalog.media(
                    self._one(query, "dataset"),
                    self._one(query, "episode"),
                    self._one(query, "stream"),
                )
                self._send_file(path, allow_ranges=True)
                return
            self._send_static(parsed.path)
        except (FileNotFoundError, ValueError, KeyError) as error:
            self._send_json({"error": str(error)}, status=HTTPStatus.NOT_FOUND)
        except Exception as error:  # keep malformed episodes from terminating the server
            self._send_json({"error": f"Unable to read dataset: {error}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/media":
                query = parse_qs(parsed.query)
                path = self.server.catalog.media(
                    self._one(query, "dataset"),
                    self._one(query, "episode"),
                    self._one(query, "stream"),
                )
                self._send_file(path, allow_ranges=True, body=False)
                return
            self._send_static(parsed.path, body=False)
        except (FileNotFoundError, ValueError, KeyError):
            self.send_error(HTTPStatus.NOT_FOUND)

    @staticmethod
    def _one(query: dict[str, list[str]], name: str) -> str:
        values = query.get(name)
        if not values:
            raise ValueError(f"Missing query parameter: {name}")
        return values[0]

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_static(self, request_path: str, body: bool = True) -> None:
        relative = "index.html" if request_path in ("", "/") else unquote(request_path.lstrip("/"))
        path = (STATIC_ROOT / relative).resolve()
        if path != STATIC_ROOT and STATIC_ROOT not in path.parents:
            raise FileNotFoundError(relative)
        if not path.is_file():
            raise FileNotFoundError(relative)
        self._send_file(path, allow_ranges=False, body=body)

    def _send_file(self, path: Path, allow_ranges: bool, body: bool = True) -> None:
        size = path.stat().st_size
        start, end = 0, max(0, size - 1)
        status = HTTPStatus.OK
        range_header = self.headers.get("Range") if allow_ranges else None
        if range_header:
            if not range_header.startswith("bytes=") or "," in range_header:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            spec = range_header.removeprefix("bytes=")
            left, separator, right = spec.partition("-")
            if not separator:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if left:
                start = int(left)
                end = int(right) if right else end
            else:
                suffix = int(right)
                start = max(0, size - suffix)
            end = min(end, size - 1)
            if start < 0 or start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        length = max(0, end - start + 1)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        if allow_ranges:
            self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if not body or length == 0:
            return
        with path.open("rb") as source:
            source.seek(start)
            remaining = length
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args: object) -> None:
        if self.path.startswith("/api") and args and str(args[1]) >= "400":
            super().log_message(format, *args)


def create_server(dataset_root: Path, host: str = "127.0.0.1", port: int = 8765) -> DatasetViewerServer:
    return DatasetViewerServer((host, port), DatasetCatalog(dataset_root))


def run_viewer(
    dataset_root: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    server = create_server(dataset_root, host, port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"TaskTol dataset viewer: {url}")
    print(f"Dataset root: {server.catalog.root}")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not open the default browser")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_viewer(args.dataset_root, args.host, args.port, not args.no_open)


if __name__ == "__main__":
    main()

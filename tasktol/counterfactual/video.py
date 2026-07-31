"""Optional synchronized RGB recording for counterfactual replays."""

from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np


VIDEO_VIEWS = ("combined", "main", "wrist")


class CounterfactualVideoRecorder:
    """Write one 10 Hz MP4, optionally combining both 4:3 RGB streams."""

    def __init__(
        self,
        model: mujoco.MjModel,
        path: Path,
        *,
        width: int = 640,
        height: int = 480,
        view: str = "combined",
    ) -> None:
        if width <= 0 or height <= 0 or width * 3 != height * 4:
            raise ValueError("Each RGB stream must use a positive 4:3 resolution")
        if width % 2 or height % 2:
            raise ValueError("H.264 yuv420p requires even dimensions")
        if view not in VIDEO_VIEWS:
            raise ValueError(f"Unknown video view: {view}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.view = view
        self.main_renderer = (
            mujoco.Renderer(model, height=height, width=width)
            if view in ("combined", "main")
            else None
        )
        self.wrist_renderer = (
            mujoco.Renderer(model, height=height, width=width)
            if view in ("combined", "wrist")
            else None
        )
        output_width = width * (2 if view == "combined" else 1)
        self.writer = imageio_ffmpeg.write_frames(
            str(self.path),
            (output_width, height),
            fps=10,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
        )
        self.writer.send(None)
        self.frame_count = 0

    @staticmethod
    def _render(
        renderer: mujoco.Renderer,
        data: mujoco.MjData,
        camera: str,
    ) -> np.ndarray:
        renderer.update_scene(data, camera=camera)
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)

    def capture(self, data: mujoco.MjData) -> None:
        if self.view == "main":
            assert self.main_renderer is not None
            image = self._render(self.main_renderer, data, "front_view")
        elif self.view == "wrist":
            assert self.wrist_renderer is not None
            image = self._render(self.wrist_renderer, data, "wrist_camera")
        else:
            assert self.main_renderer is not None
            assert self.wrist_renderer is not None
            image = np.concatenate((
                self._render(self.main_renderer, data, "front_view"),
                self._render(self.wrist_renderer, data, "wrist_camera"),
            ), axis=1)
        self.writer.send(image)
        self.frame_count += 1

    def close(self) -> None:
        self.writer.close()
        if self.main_renderer is not None:
            self.main_renderer.close()
        if self.wrist_renderer is not None:
            self.wrist_renderer.close()

    def __enter__(self) -> "CounterfactualVideoRecorder":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

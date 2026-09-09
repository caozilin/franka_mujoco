"""Record the shared preset runtime with UI-equivalent scene initialization."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import imageio_ffmpeg
from tests.test_adjust_bottle_task import run_episode
from tasktol.simulation.scenes import ADJUST_RECTANGULAR_BOTTLE_SCENE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2195314465)
    parser.add_argument('--output', default='analysis_results/adjust_bottle_video/seed_2195314465_test.mp4')
    parser.add_argument('--trace-output', default=None)
    args = parser.parse_args()
    path = Path(args.output).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    renderer = None
    writer = None
    count = 0
    trace = []
    next_time = None
    original = mujoco.mj_step

    def recorded_step(model, data, *a, **kw):
        nonlocal renderer, writer, count, next_time
        original(model, data, *a, **kw)
        # Only record execution in the episode loop, not settling or planning.
        stack = inspect.stack()
        episode_frame = next(
            (item.frame for item in stack if item.function == 'run_episode'
             and 'frame_index' in item.frame.f_locals),
            None,
        )
        if episode_frame is None:
            return
        if next_time is not None and data.time < next_time:
            return
        if renderer is None:
            renderer = mujoco.Renderer(model, height=480, width=640)
            writer = imageio_ffmpeg.write_frames(str(path), (640, 480), fps=20)
            writer.send(None)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.35, 0.0, 0.85]
        camera.distance = 1.8
        camera.azimuth = 135
        camera.elevation = -25
        renderer.update_scene(data, camera=camera)
        writer.send(renderer.render())
        trace.append({
            'physics_step': count,
            'time': float(data.time),
            'frame_index': int(episode_frame.f_locals['frame_index']),
            'phase': str(episode_frame.f_locals['frame'].phase),
            'gripper_closed': bool(episode_frame.f_locals['frame'].gripper_closed),
            'q': data.qpos[episode_frame.f_locals['handles'].qpos_ids].tolist(),
        })
        count += 1
        next_time = float(data.time) + 0.05 - 1e-9

    mujoco.mj_step = recorded_step
    try:
        result = run_episode(
            seed=args.seed,
            hold_frames=20,
            scene_name=ADJUST_RECTANGULAR_BOTTLE_SCENE,
        )
        print('test execution:', result['success'], result['termination_reason'])
    finally:
        mujoco.mj_step = original
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
    print(f'video={path} frames={count} duration={count / 20:.2f}s')
    if args.trace_output:
        trace_path = Path(args.trace_output).resolve()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps({
            'scene': 'adjust_rectangular_bottle',
            'seed': args.seed,
            'trace': trace,
        }, indent=2), encoding='utf-8')
        print(f'trace={trace_path} samples={len(trace)}')


if __name__ == '__main__':
    main()

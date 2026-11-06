"""Exercise the real local OpenPI transport and both official task suites.

The deterministic stub checks wiring only; its timeout rate is not a model
success metric. All simulation, control, recording and evaluation are owned
by run_openpi_training_suite / run_openpi_workspace_boundary_suite.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import threading

import numpy as np
import websockets.asyncio.server

from tasktol.benchmark.catalog import builtin_training_tasks_for_robot
from tasktol.benchmark.openpi_runner import (
    OpenPIBenchmarkConfig, run_openpi_training_suite, run_openpi_workspace_boundary_suite,
)
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings


class ContractPolicy:
    def __init__(self):
        self.calls = 0

    def infer(self, observation):
        assert observation['observation/state'].shape == (7,)
        assert np.isfinite(observation['observation/state']).all()
        for key in ('observation/image', 'observation/wrist_image'):
            assert observation[key].shape == (48, 64, 3)
            assert observation[key].dtype == np.uint8
        assert observation['prompt']
        self.calls += 1
        actions = np.zeros((16, 7), dtype=np.float32)
        actions[:, 6] = -1.
        tolerance = np.tile((0., 0., .2, .2, 0., 0.), (16, 1)).astype(np.float32)
        tolerance[1] = 0.  # Each chunk exercises an EMA contraction to zero.
        return dict(actions=actions, rotation_tolerance=tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--openpi-root', type=Path, default=Path('../openpi'))
    parser.add_argument('--output-root', type=Path, default=Path('analysis_results/openpi_integration_20261027'))
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.openpi_root.resolve() / 'packages/openpi-client/src'))
    server_path = args.openpi_root / 'src/openpi/serving/websocket_policy_server.py'
    spec = importlib.util.spec_from_file_location('audited_openpi_server', server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = ContractPolicy()
    server = module.WebsocketPolicyServer(policy, metadata={'policy_config': 'transport_stub_joint13'})
    ready = threading.Event()
    state = {}

    async def serve():
        state['loop'] = asyncio.get_running_loop()
        state['stop'] = asyncio.Event()
        async with websockets.asyncio.server.serve(
            server._handler, '127.0.0.1', 0, compression=None, max_size=None,
        ) as active:
            state['port'] = active.sockets[0].getsockname()[1]
            ready.set()
            await state['stop'].wait()

    thread = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    thread.start()
    if not ready.wait(10):
        raise RuntimeError('OpenPI transport server did not start')
    try:
        catalogue = args.output_root / 'smoke_catalogue'
        # Match the registered scenes, tasks and prompts, with small source
        # renders to keep this transport audit independent of GPU throughput.
        for task in builtin_training_tasks_for_robot(catalogue, 'panda'):
            directory = catalogue / task.directory.name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'task_metadata.json').write_text(json.dumps(dict(
                schema_version='8.0', scene=task.scene, task_id=task.task_id,
                task_name=task.task_name, robot={'uid': 'panda'},
                instruction_file='instructions.json', video={'source_render_resolution': [64, 48]},
                collection={'maximum_frames_per_episode': 600},
            )))
            (directory / 'instructions.json').write_text(json.dumps({'instructions': task.instructions}))
        config = OpenPIBenchmarkConfig(
            task='*', count=1, dataset_root=catalogue, output_root=args.output_root / 'smoke',
            seed=19, port=state['port'], maximum_steps=2, replan_steps=2,
            tolerance_mode='policy-predicted',
            so3_preprocessor=SO3PreprocessorSettings(
                recovery_strategy='tsr_scalar', limits_source='ema',
                eligibility_mode='prediction', acceptance_mode='reject',
            ),
        )
        paths = []
        for mode in ('policy-predicted', 'off', 'full-30deg'):
            condition = replace(
                config, tolerance_mode=mode,
                so3_preprocessor=None if mode == 'off' else config.so3_preprocessor,
            )
            paths.extend((run_openpi_training_suite(condition), run_openpi_workspace_boundary_suite(condition)))
        report = dict(kind='transport_and_execution_smoke_with_stub_policy', inference_calls=policy.calls,
                      suites=[dict(path=str(path), **json.loads(path.read_text())) for path in paths])
        assert [suite['completed_tasks'] for suite in report['suites']] == [25, 22] * 3
        assert all(suite['status'] == 'complete' for suite in report['suites'])
        frames = 0
        optimizers = []
        for path in (path for suite in paths for path in suite.parent.rglob('rollout.json')):
            episode = json.loads(path.read_text())
            mode = episode['episode']['tolerance_mode']
            for frame in episode['rollout']:
                frames += 1
                optimizers.append(frame['optimizer'])
                if mode == 'off':
                    assert frame['tolerance']['ranged_axes'] == [False, False, False]
                    continue
                assert frame['tolerance']['so3_preprocessor']['recovery_strategy'] == 'tsr_scalar'
                expected = (np.pi / 6. if mode == 'full-30deg'
                            else .2 if frame['index'] == 0 else .15)
                assert abs(frame['tolerance']['rotation_tolerance_rad'][2] - expected) < 1e-6
                if mode == 'full-30deg':
                    assert frame['tolerance']['ranged_axes'] == [True, True, True]
        assert frames == 282
        assert all(row['publishable'] and not row['so3_budget_exceeded'] for row in optimizers)
        report['verified_frames'] = frames
        report['optimizer_audit'] = dict(
            publishable_frames=sum(row['publishable'] for row in optimizers),
            over_budget_frames=sum(bool(row['so3_budget_exceeded']) for row in optimizers),
            rejected_frames=sum(row['prepublication_rejection_reason'] is not None for row in optimizers),
            maximum_fk_command_step_rad=max(row['candidate_rotation_step_rad'] or 0. for row in optimizers),
        )
        (args.output_root / 'transport_smoke.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(dict(tasks=[25, 22] * 3, frames=frames, calls=policy.calls)))
    finally:
        state['loop'].call_soon_threadsafe(state['stop'].set)
        thread.join(timeout=10)


if __name__ == '__main__':
    main()

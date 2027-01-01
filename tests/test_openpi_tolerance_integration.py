"""Production VLA filtering and TSR wiring through the canonical backend."""

from dataclasses import replace
import json
import sys

import numpy as np
import pytest

import benchmark_openpi
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.policies.base import PolicyStep
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings


@pytest.mark.parametrize('correction', ['ema', 'ema-tsr'])
@pytest.mark.parametrize('mode_args, expected_mode', [((), 'leaky-envelope'), (('--action-damping', 'ema'), 'ema')])
def test_cli_routes_tolerance_settings_to_production_runner(monkeypatch, correction, mode_args, expected_mode):
    monkeypatch.setattr(sys, 'argv', [
        'benchmark_openpi.py', 'geometry_plate_box_upright', '1',
        '--tolerance', 'policy', '--tolerance-correction', correction,
        '--tolerance-ema-alpha', '0.4', '--tsr-max-step-deg', '6',
        *mode_args,
    ])
    configs = []
    monkeypatch.setattr(benchmark_openpi, 'run_openpi_benchmark', configs.append)
    benchmark_openpi.main()
    config, = configs
    assert config.tolerance_prediction_ema_alpha == .4
    assert config.action_damping_mode == expected_mode
    if correction == 'ema':
        assert config.so3_preprocessor is None
    else:
        settings = config.so3_preprocessor
        assert settings.recovery_strategy == 'tsr_scalar'
        assert settings.limits_source == 'ema'
        assert settings.eligibility_mode == 'prediction'
        assert settings.acceptance_mode == 'reject'
        assert settings.maximum_step_rad == pytest.approx(np.radians(6))


@pytest.mark.parametrize('alpha', [0., -1., 1.1, np.nan])
def test_configs_reject_invalid_ema(alpha, tmp_path):
    with pytest.raises(ValueError, match='EMA'):
        OpenPIBenchmarkConfig(task='test', count=1, tolerance_prediction_ema_alpha=alpha)
    with pytest.raises(ValueError, match='EMA'):
        BenchmarkEnvironmentConfig(output_dir=tmp_path, tolerance_prediction_ema_alpha=alpha)


@pytest.mark.parametrize('correction', ['ema', 'ema-tsr'])
def test_prediction_zero_contraction_and_subtask_reset_use_ema(tmp_path, correction):
    settings = None if correction == 'ema' else SO3PreprocessorSettings(
        recovery_strategy='tsr_scalar', limits_source='ema',
        eligibility_mode='prediction', acceptance_mode='reject',
    )
    env = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / 'episode', width=16, height=12, record_media=False,
        tolerance_mode='policy-predicted', so3_preprocessor=settings,
    ))
    try:
        env.reset(BenchmarkCase(
            scene='Blocks', task=BLOCK_TO_PLATE_TASK, seed=-1,
            instruction='Place the block on the tray', maximum_steps=10,
        ))
        action = np.array((0., 0., 0., 0., 0., 0., -1.))
        # A zero first prediction cannot permanently freeze TSR eligibility.
        for value, expected in ((0., 0.), (.4, .1), (0., .075)):
            bounds = np.array((0., 0., value, value, 0., 0.))
            env.step(PolicyStep(action, rotation_tolerance_rad=bounds))
            frame = env._frames[-1]
            assert frame['phase'] == 'pregrasp'
            tolerance = frame['tolerance']
            assert tolerance['rotation_tolerance_rad'][2] == pytest.approx(expected)
            assert tolerance['ranged_axes'] == [False, expected > 0., False]
            if settings is not None:
                assert tolerance['coordinate_governor']['effective_upper_limits_rad'][1] == pytest.approx(expected)
                assert tolerance['so3_preprocessor']['recovery_strategy'] == 'tsr_scalar'
                assert tolerance['parameter_source'] == 'policy_rotation_tolerance_ema_so3_preprocessed'
        state = env._rotational_tolerance
        # Rebase before installing the first descriptor so it is neither
        # blended with the old subtask nor discarded before the second sample.
        env._active_subtask_index += 1
        first = env._prediction_decoder.decode(ManipulationPhase.PREGRASP, np.full(6, .2))
        env._activate_tolerance_phase(ManipulationPhase.PREGRASP, first, semantic_changed=True)
        np.testing.assert_allclose(state.negative_limits, .2)
        second = env._prediction_decoder.decode(ManipulationPhase.PREGRASP, np.full(6, .4))
        env._activate_tolerance_phase(ManipulationPhase.PREGRASP, second)
        np.testing.assert_allclose(state.negative_limits, .25)
        grasp = ManipulationPhase.GRASP
        prediction = env._decode_policy_prediction(
            grasp, PolicyStep(action, rotation_tolerance_rad=np.full(6, .3)),
        )
        if correction == 'ema':
            with pytest.raises(RuntimeError, match='requires 6D rotation_tolerance'):
                env._activate_tolerance_phase(grasp, None)
            env._activate_tolerance_phase(grasp, prediction)
            assert np.all(state.ranged)
            np.testing.assert_allclose(state.negative_limits, .3)
            np.testing.assert_allclose(state.positive_limits, .3)
        else:
            assert prediction is None
            env._activate_tolerance_phase(grasp, None)
            assert not np.any(state.ranged)
        env._activate_tolerance_phase(ManipulationPhase.POSTGRASP, first)
        np.testing.assert_allclose(state.negative_limits, .2)
        env.mark_timeout()
        env.result()
        episode = json.loads((tmp_path / 'episode' / 'rollout.json').read_text())['episode']
        assert episode['tolerance_prediction_ema_alpha'] == .25
        assert episode['predicted_tolerance_bounds_only'] is (correction == 'ema')
    finally:
        env.close()


def test_tsr_options_survive_suite_replacement():
    settings = SO3PreprocessorSettings(recovery_strategy='tsr_scalar', limits_source='ema')
    config = OpenPIBenchmarkConfig(
        task='*', count=1, tolerance_mode='policy-predicted',
        so3_preprocessor=settings, tolerance_prediction_ema_alpha=.4,
    )
    child = replace(config, task='press_button', workspace_boundary=True)
    assert child.so3_preprocessor is settings
    assert child.tolerance_prediction_ema_alpha == .4


@pytest.mark.parametrize('extra', [
    ['--tolerance-ema-alpha', 'nan'],
    ['--tsr-max-step-deg', '180'],
    ['--tolerance-correction', 'ema-tsr'],
])
def test_cli_rejects_invalid_filter_settings(monkeypatch, extra):
    monkeypatch.setattr(sys, 'argv', ['benchmark_openpi.py', 'press_button', '1', *extra])
    with pytest.raises(SystemExit):
        benchmark_openpi.parse_args()


@pytest.mark.parametrize('correction', ['ema', 'ema-tsr'])
@pytest.mark.parametrize('with_prediction', [False, True])
def test_full30_ignores_model_bounds_and_needs_no_oracle(tmp_path, correction, with_prediction):
    settings = None if correction == 'ema' else SO3PreprocessorSettings(
        recovery_strategy='tsr_scalar', limits_source='ema', acceptance_mode='reject',
    )
    env = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / 'episode', width=16, height=12, record_media=False,
        tolerance_mode='full-30deg', so3_preprocessor=settings,
    ))
    try:
        env.reset(BenchmarkCase(
            scene='Blocks', task=BLOCK_TO_PLATE_TASK, seed=-1,
            instruction='Place the block on the tray', maximum_steps=10,
        ))
        assert env.config.dataset_task_id is None
        prediction = np.zeros(6) if with_prediction else None
        env.step(PolicyStep(np.array((0., 0., 0., 0., 0., .01, -1.)), rotation_tolerance_rad=prediction))
        frame = env._frames[-1]
        assert frame['tolerance']['ranged_axes'] == [True, True, True]
        assert frame['tolerance']['parameter_source'] == 'constant_full_mask_30deg'
        np.testing.assert_allclose(frame['tolerance']['rotation_tolerance_rad'], np.pi / 6.)
        np.testing.assert_allclose(env._rotational_tolerance.target, env.target.rotation)
        assert env.config.tolerance_frame_mode == 'realtime_nominal'
        assert env._decoded_prediction is None
        for phase, enabled in (
            (ManipulationPhase.GRASP, False), (ManipulationPhase.POSTGRASP, True),
            (ManipulationPhase.RELEASE, False), (ManipulationPhase.PREGRASP, True),
        ):
            env._activate_tolerance_phase(phase, None)
            np.testing.assert_array_equal(env._rotational_tolerance.ranged, [enabled] * 3)
            if enabled:
                np.testing.assert_allclose(env._rotational_tolerance.positive_limits, np.pi / 6.)
    finally:
        env.close()


def test_formal_benchmark_exposes_exactly_three_tolerance_sources(monkeypatch):
    assert set(benchmark_openpi.TOLERANCE_CLI_MODES) == {'policy', 'off', 'full30'}
    with pytest.raises(ValueError, match='Unknown tolerance mode'):
        OpenPIBenchmarkConfig(task='test', count=1, tolerance_mode='dataset-oracle')
    monkeypatch.setattr(sys, 'argv', ['benchmark_openpi.py', 'press_button', '1', '--tolerance', 'full30'])
    configs = []
    monkeypatch.setattr(benchmark_openpi, 'run_openpi_benchmark', configs.append)
    benchmark_openpi.main()
    assert configs[0].tolerance_mode == 'full-30deg'

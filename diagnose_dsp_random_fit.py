"""Reproduce one frozen failed GP ask, then try BoTorch's standard fit retries."""
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
import botorch_joint_search as engine
from benchmark_stage_joint_search import read
from literature_botorch_search import LiteratureJointSearch


def main():
    import torch
    from threadpoolctl import threadpool_limits
    limit = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    root = Path('/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/dsp_random_60_extra32_paired_20261023')
    name = 'geometry_region_box_lying/seed_00178'
    manifest = read(root/'manifest.json')
    case = next(c for c in manifest['cases'] if c['case'] == name)
    saved = read(root/'cases'/name/'checkpoint.json')
    history = read(root/'cases'/name/'common_initial.json')['observations']
    records = []
    original = engine.fit_gpytorch_mll
    for attempts in (1, 5):
        runs = []
        def fit(mll, *args, **kwargs):
            optimizer = kwargs['optimizer']
            def trace(*a, **kw):
                result = optimizer(*a, **kw)
                runs.append(dict(model=type(mll).__name__, status=result.status.name,
                    iterations=int(result.step), message=result.message))
                return result
            kwargs.update(max_attempts=attempts, optimizer=trace)
            return original(mll, *args, **kwargs)
        search = LiteratureJointSearch(case['design']['maximum_caps_deg'], case['dsp_seed'], history,
            state=deepcopy(saved['dsp_state']), profile='dsp', **manifest['policy'])
        started = time.monotonic()
        record = dict(max_attempts=attempts)
        try:
            with patch.object(engine, 'fit_gpytorch_mll', fit):
                record['coordinates'] = search.ask()
            record.update(success=True, diagnostic=search.pending_diagnostic)
        except Exception as error:
            record.update(success=False, error=repr(error))
        record.update(seconds=time.monotonic()-started, optimizer_attempts=runs)
        records.append(record)
    write_json(root/'fit_failure_diagnosis.json', dict(case=name,
        completed_prefix=len(saved['dsp_timings']), records=records, real_evaluations=0))
    print(records, flush=True)


if __name__ == '__main__':
    main()

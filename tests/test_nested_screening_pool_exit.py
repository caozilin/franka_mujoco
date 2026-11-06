"""Regression: spawned workers must close their persistent child executors."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys


def _nested_screening_job(value):
    from tasktol.simulation.nominal_plan_table import _screening_pool

    pool = _screening_pool(2)
    # Deliberately leave the pool cached, exactly as nominal candidate screening
    # does. The multiprocessing finalizer, not an explicit test close, must run.
    return pool.submit(abs, -value).result(timeout=15)


def test_spawned_workers_exit_with_live_cached_screening_pools():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--exercise"],
        env=env, text=True, capture_output=True, timeout=30, check=True)
    assert completed.stdout.count("batch complete") == 2


if __name__ == "__main__":
    for batch in range(2):
        with ProcessPoolExecutor(max_workers=2,
                mp_context=multiprocessing.get_context("spawn")) as pool:
            assert list(pool.map(_nested_screening_job, (1, 2))) == [1, 2]
        print("batch complete", flush=True)

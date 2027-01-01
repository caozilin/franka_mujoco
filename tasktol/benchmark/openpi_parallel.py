"""Episode scheduling for owned OpenPI replicas; no simulation loop lives here."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import threading

import numpy as np
from websockets.exceptions import ConnectionClosed, InvalidMessage

from .catalog import (
    DatasetTaskSpec,
    benchmark_only_tasks_for_robot,
    benchmark_seed_plan,
    builtin_tolerance_discrimination_tasks_for_robot,
    builtin_training_tasks_for_robot,
    dataset_tasks_for_robot,
    resolve_dataset_task,
)
from .metrics import BenchmarkEpisodeResult, EvaluationSummary, aggregate_episode_results
from .openpi_runner import (
    OpenPIBenchmarkConfig,
    _environment_randomization_plan,
    _jsonable,
    _safe_directory_label,
    run_openpi_episode,
    workspace_boundary_tasks,
)
from .openpi_services import ManagedOpenPIServices, OpenPIServiceConfig
from ..policies.openpi.client import (
    OpenPIClientConfig,
    OpenPIWebsocketPolicy,
    franka_mujoco_observation,
)
from ..tolerance.oracle import TOLERANCE_MODE_OFF, TOLERANCE_MODE_POLICY_PREDICTED
from ..tolerance.so3_preprocessor import SO3PreprocessorSettings


@dataclass(frozen=True)
class ParallelBenchmarkConfig:
    services: OpenPIServiceConfig
    series: str = "single"
    tolerance_modes: tuple[str, ...] = ("policy-predicted", "off", "full-30deg")
    clients_per_gpu: int = 1
    episode_timeout: float = 1800.0
    retries: int = 1
    resume_dir: Path | None = None
    dry_run: bool = False
    task_seeds: dict[str, list[int] | tuple[int, ...]] | None = None

    def __post_init__(self):
        if self.series not in ("single", "training_tasks", "workspace_boundary", "unseen_objects"):
            raise ValueError("Only registered project simulation suites are supported")
        if not 1 <= self.clients_per_gpu <= 8:
            raise ValueError("clients_per_gpu must be in [1,8]")
        if not math.isfinite(self.episode_timeout) or self.episode_timeout <= 0.0:
            raise ValueError("episode_timeout must be positive and finite")
        if not 0 <= self.retries <= 5:
            raise ValueError("retries must be in [0,5]")
        if not self.tolerance_modes or len(set(self.tolerance_modes)) != len(self.tolerance_modes):
            raise ValueError("Choose distinct tolerance conditions")
        if set(self.tolerance_modes) - {"off", "policy-predicted", "full-30deg"}:
            raise ValueError("Unknown parallel tolerance condition")
        if self.task_seeds is not None:
            if not isinstance(self.task_seeds, dict) or not self.task_seeds:
                raise ValueError("task_seeds must be a nonempty task-directory to seed-list mapping")
            for name, seeds in self.task_seeds.items():
                if (not isinstance(name, str) or not name or not isinstance(seeds, (list, tuple))
                        or not seeds or any(type(seed) is not int or not -1 <= seed < 2**32 for seed in seeds)
                        or len(set(seeds)) != len(seeds)):
                    raise ValueError("task_seeds requires distinct integer seeds in [-1, 2**32)")


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")
    staged.replace(path)


def _config_from_dict(value):
    value = dict(value)
    # Old managed plans omitted the damping mode and used EMA.
    value.setdefault("action_damping_mode", "ema")
    for key in ("dataset_root", "output_root", "reachability_map_dir"):
        if value.get(key) is not None:
            value[key] = Path(value[key])
    if value.get("so3_preprocessor") is not None:
        value["so3_preprocessor"] = SO3PreprocessorSettings(**value["so3_preprocessor"])
    # Previously frozen requests have the original phase rules.
    value.setdefault("predicted_tolerance_bounds_only", False)
    return OpenPIBenchmarkConfig(**value)


def _task_from_dict(value):
    return DatasetTaskSpec(**dict(value, directory=Path(value["directory"])))


def build_parallel_plan(config: OpenPIBenchmarkConfig, parallel: ParallelBenchmarkConfig) -> dict:
    """Freeze the full seed/randomization/instruction plan before sharding."""
    if parallel.series == "single":
        tasks = (resolve_dataset_task(config.dataset_root, config.task, config.robot_uid),)
    elif parallel.series == "unseen_objects":
        tasks = benchmark_only_tasks_for_robot(config.dataset_root, config.robot_uid)
    else:
        tasks = dataset_tasks_for_robot(config.dataset_root, config.robot_uid)
        if parallel.series == "workspace_boundary":
            tasks = workspace_boundary_tasks(tasks, fixed_training=config.fixed_training)
    if not tasks:
        raise ValueError("The selected suite contains no tasks")
    # Dataset metadata cannot turn the supervisor into an arbitrary rollout runner.
    registered = (
        *builtin_training_tasks_for_robot(config.dataset_root, "panda"),
        *builtin_tolerance_discrimination_tasks_for_robot(config.dataset_root, config.robot_uid),
        *benchmark_only_tasks_for_robot(config.dataset_root, config.robot_uid),
    )
    allowed = {(task.scene, task.task_id) for task in registered}
    if len({t.directory.name for t in tasks}) != len(tasks):
        raise ValueError("Duplicate dataset task-directory identities in suite")
    for task in tasks:
        if (task.scene, task.task_id) not in allowed:
            raise ValueError(
                f"Unregistered project simulation task: {task.scene!r}, {task.task_id!r}"
            )
    if parallel.task_seeds is not None:
        if set(parallel.task_seeds) != {task.directory.name for task in tasks}:
            raise ValueError("Seed-plan task names must exactly match the selected tasks")
        if any(len(seeds) != config.count for seeds in parallel.task_seeds.values()):
            raise ValueError("Every seed-plan list must match the requested episodes per task")
    jobs = []
    for task in tasks:
        seeds = (tuple(parallel.task_seeds[task.directory.name])
                 if parallel.task_seeds is not None else benchmark_seed_plan(config.count, config.seed))
        environments = _environment_randomization_plan(
            task.task_id,
            seeds,
            config.environment_randomization_probability,
        )
        for index, seed in enumerate(seeds):
            sampling_seed = int.from_bytes(
                hashlib.blake2s(
                    f"{config.robot_uid}:{task.directory.name}:{seed}:{index}".encode(),
                    digest_size=4,
                ).digest(),
                "little",
            )
            for mode in parallel.tolerance_modes:
                correction = None if mode == TOLERANCE_MODE_OFF else config.so3_preprocessor
                if correction is not None:
                    correction = replace(
                        correction,
                        eligibility_mode="prediction"
                        if mode == TOLERANCE_MODE_POLICY_PREDICTED
                        else "stage",
                    )
                condition = replace(
                    config,
                    tolerance_mode=mode,
                    so3_preprocessor=correction,
                    workspace_boundary=parallel.series == "workspace_boundary",
                )
                options = _jsonable(asdict(condition))
                if (mode != TOLERANCE_MODE_POLICY_PREDICTED or correction is not None
                        or not condition.predicted_tolerance_bounds_only):
                    options.pop("predicted_tolerance_bounds_only")
                if condition.action_damping_mode == "ema":
                    # Keep existing default-EMA plans resumable.
                    options.pop("action_damping_mode")
                # Runtime resources do not affect immutable experimental identity.
                for key in ("host", "port", "api_key", "output_root", "run_name", "model_name"):
                    options.pop(key, None)
                key = f"{mode}/{_safe_directory_label(task.directory.name)}/{index:04d}_seed_{seed}"
                jobs.append(
                    dict(
                        job_id=key,
                        config=options,
                        task=_jsonable(asdict(task)),
                        episode_index=index,
                        seed=seed,
                        instruction=task.instructions[index % len(task.instructions)],
                        environment_randomization=environments[index],
                        sampling_seed=sampling_seed,
                    )
                )
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Task names collide after output-path normalization")
    payload = dict(
        version=1, series=parallel.series, model=parallel.services.model_identity, jobs=jobs
    )
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return dict(**payload, fingerprint=fingerprint)


def _restore_result(value):
    value = dict(value)
    for field in ("trajectory", "optimized_10hz_trajectory"):
        if field in value:
            value[field] = EvaluationSummary(**value[field])
    return BenchmarkEpisodeResult(**value)


def _write_parallel_summary(root, plan, records, status, services=None, error=None):
    groups = {}
    for job in plan["jobs"]:
        mode = job["config"]["tolerance_mode"]
        task = job["task"]["directory"]
        entry = groups.setdefault(
            (mode, task), dict(tolerance_mode=mode, task=job["task"], results=[], requested=0)
        )
        entry["requested"] += 1
        record = records.get(job["job_id"])
        if record and record["status"] == "complete":
            entry["results"].append(_restore_result(record["result"]))
    conditions = []
    for mode in dict.fromkeys(job["config"]["tolerance_mode"] for job in plan["jobs"]):
        entries = [v for (m, _), v in groups.items() if m == mode]
        all_results = [r for v in entries for r in v["results"]]
        conditions.append(
            dict(
                tolerance_mode=mode,
                requested_episodes=sum(v["requested"] for v in entries),
                summary=aggregate_episode_results(all_results).as_dict(),
                tasks=[
                    dict(
                        task=v["task"],
                        requested_episodes=v["requested"],
                        summary=aggregate_episode_results(v["results"]).as_dict(),
                    )
                    for v in entries
                ],
            )
        )
    _atomic_json(
        root / "suite.json",
        dict(
            benchmark_version="parallel-1.0",
            status=status,
            series=plan["series"],
            fingerprint=plan["fingerprint"],
            model=plan["model"],
            requested_episodes=len(plan["jobs"]),
            completed_episodes=sum(v["status"] == "complete" for v in records.values()),
            infrastructure_failures=sum(v["status"] == "failed" for v in records.values()),
            conditions=conditions,
            episodes=[records[k] for k in sorted(records)],
            services=services or [],
            error=error,
        ),
    )


def _worker_environment():
    return dict(
        os.environ,
        MUJOCO_GL="egl",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )


def _spawn_worker(spec: dict, directory: Path):
    directory.mkdir(parents=True, exist_ok=False)
    _atomic_json(directory / "request.json", spec)
    with (directory / "worker.log").open("wb") as log:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tasktol.benchmark.openpi_parallel",
                "--worker",
                str(directory / "request.json"),
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=_worker_environment(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def _stop_worker(process):
    # Workers may own video encoders; reap the complete local process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _worker_main(path: Path):
    request = json.loads(path.read_text())
    result_path = path.parent / "result.json"
    policy = None
    try:
        policy = OpenPIWebsocketPolicy(
            OpenPIClientConfig(
                port=request["port"],
                connect_timeout=10.0,
                request_timeout=request["request_timeout"],
                sampling_seed=request.get("sampling_seed", 0),
            )
        )
        if policy.server_metadata.get("tasktol_run_id") != request["run_id"]:
            raise RuntimeError("Service ownership changed before inference")
        if request.get("warmup"):
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            response = policy.infer(
                franka_mujoco_observation(
                    np.array((0.4, 0.0, 0.5)),
                    np.array((np.pi, 0.0, 0.0)),
                    np.full(2, 0.04),
                    image,
                    image,
                    "Place the object on the tray",
                )
            )
            if request["require_tolerance"] and "rotation_tolerance" not in response:
                raise RuntimeError(
                    "Policy comparison requires a joint13 checkpoint returning rotation_tolerance"
                )
            record = dict(status="complete", metadata=policy.server_metadata)
        else:
            job = request["job"]
            result = run_openpi_episode(
                _config_from_dict(job["config"]),
                _task_from_dict(job["task"]),
                policy,
                seed=job["seed"],
                instruction=job["instruction"],
                episode_dir=path.parent / "episode",
                environment_randomization=job["environment_randomization"],
                episode_index=job["episode_index"],
            )
            record = dict(
                status="complete",
                job_id=job["job_id"],
                result=result.as_dict(),
                sampling_seed=job["sampling_seed"],
                environment_randomization=job["environment_randomization"],
                episode_path=str(path.parent / "episode"),
                metadata=policy.server_metadata,
            )
        _atomic_json(result_path, record)
    except Exception as error:
        traceback.print_exc()
        _atomic_json(result_path, dict(status="failed", error=f"{type(error).__name__}: {error}"))
        return 1
    finally:
        if policy is not None:
            policy.close()
    return 0


def _ready_and_warm(pool, root, plan):
    deadline = time.monotonic() + pool.config.startup_timeout
    pending = list(pool.endpoints)
    active = []
    try:
        while pending or active:
            pool.pulse()
            if time.monotonic() > deadline:
                raise TimeoutError(f"OpenPI startup/warmup timed out; see {pool.run_dir}")
            for endpoint in pending[:]:
                pool.pulse()
                try:
                    endpoint.metadata = pool.probe(endpoint)
                except (OSError, TimeoutError, InvalidMessage, ConnectionClosed):
                    # An SSH forwarding listener exists before the remote
                    # model binds its port. It may accept TCP and then close
                    # without an HTTP upgrade response until loading finishes.
                    # Retry only readiness transport errors under the existing
                    # startup deadline; identity/protocol errors remain fatal.
                    continue
                directory = root / "warmup" / pool.run_id / str(endpoint.gpu_id)
                spec = dict(
                    port=endpoint.port,
                    run_id=pool.run_id,
                    warmup=True,
                    request_timeout=pool.config.request_timeout,
                    require_tolerance=any(
                        j["config"]["tolerance_mode"] == TOLERANCE_MODE_POLICY_PREDICTED
                        for j in plan["jobs"]
                    ),
                )
                active.append((endpoint, _spawn_worker(spec, directory), directory))
                pending.remove(endpoint)
            for endpoint, process, directory in active[:]:
                code = process.poll()
                if code is None:
                    continue
                result = directory / "result.json"
                if (
                    code != 0
                    or not result.is_file()
                    or json.loads(result.read_text())["status"] != "complete"
                ):
                    raise RuntimeError(
                        f"GPU {endpoint.gpu_id} warmup failed; see {directory / 'worker.log'}"
                    )
                active.remove((endpoint, process, directory))
                print(
                    f"GPU {endpoint.gpu_id}: model ready and warmed on port {endpoint.port}",
                    flush=True,
                )
            time.sleep(0.1)
    finally:
        for _, process, _ in active:
            _stop_worker(process)


def run_parallel_benchmark(
    config: OpenPIBenchmarkConfig, parallel: ParallelBenchmarkConfig
) -> Path:
    """Make SIGTERM follow the same owned-process cleanup path as Ctrl+C."""
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGTERM)

        def interrupted(signum, frame):
            raise KeyboardInterrupt("parallel benchmark terminated")

        signal.signal(signal.SIGTERM, interrupted)
    try:
        return _run_parallel_benchmark(config, parallel)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _run_parallel_benchmark(
    config: OpenPIBenchmarkConfig, parallel: ParallelBenchmarkConfig
) -> Path:
    plan = build_parallel_plan(config, parallel)
    root = (
        parallel.resume_dir
        if parallel.resume_dir
        else config.output_root
        / (
            f"{_safe_directory_label(config.run_name or 'openpi')}_parallel_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )
    ).resolve()
    if parallel.resume_dir and not (root / "plan.json").is_file():
        raise ValueError("Resume directory must contain an existing plan.json")
    root.mkdir(parents=True, exist_ok=bool(parallel.resume_dir))
    # A second supervisor must never dispatch the same immutable plan.
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "plan.json"
        if plan_path.exists():
            existing = json.loads(plan_path.read_text())
            if existing["fingerprint"] != plan["fingerprint"]:
                raise ValueError(
                    "Resume experiment differs from the saved plan; preserve original model/tasks/seeds/options"
                )
        else:
            _atomic_json(plan_path, plan)
        records = {}
        pending = deque()
        for job in plan["jobs"]:
            saved = root / "jobs" / job["job_id"] / "result.json"
            if saved.is_file():
                record = json.loads(saved.read_text())
                if record.get("job_id") != job["job_id"]:
                    raise ValueError(f"Result identity mismatch: {saved}")
                if record["status"] == "complete":
                    records[job["job_id"]] = record
                    continue
            pending.append(job)
        if parallel.dry_run:
            _write_parallel_summary(root, plan, records, "planned")
            return root / "suite.json"
        if not pending:
            prior = root / "suite.json"
            service_records = (
                json.loads(prior.read_text()).get("services", []) if prior.is_file() else []
            )
            _write_parallel_summary(root, plan, records, "complete", service_records)
            return root / "suite.json"
        pool = ManagedOpenPIServices(parallel.services, root / "services")
        active = []
        attempts = Counter()
        service_records = []
        _write_parallel_summary(root, plan, records, "starting")
        try:
            pool.start()
            _ready_and_warm(pool, root, plan)
            service_records = [
                dict(gpu_id=e.gpu_id, port=e.port, metadata=e.metadata, log_path=str(e.log_path))
                for e in pool.endpoints
            ]
            slots = deque(e for e in pool.endpoints for _ in range(parallel.clients_per_gpu))
            while pending or active:
                pool.pulse()
                while pending and slots:
                    pool.pulse()
                    endpoint, job = slots.popleft(), pending.popleft()
                    attempts[job["job_id"]] += 1
                    job_root = root / "jobs" / job["job_id"]
                    # Partial attempts are preserved across retries/resumes.
                    number = 1
                    while (job_root / f"attempt_{number:04d}").exists():
                        number += 1
                    directory = job_root / f"attempt_{number:04d}"
                    spec = dict(
                        port=endpoint.port,
                        run_id=pool.run_id,
                        job=job,
                        sampling_seed=job["sampling_seed"],
                        request_timeout=parallel.services.request_timeout,
                    )
                    process = _spawn_worker(spec, directory)
                    active.append((endpoint, job, process, directory, time.monotonic()))
                for item in active[:]:
                    pool.pulse()
                    endpoint, job, process, directory, started = item
                    timed_out = time.monotonic() - started > parallel.episode_timeout
                    code = process.poll()
                    if code is None and not timed_out:
                        continue
                    if timed_out:
                        _stop_worker(process)
                    path = directory / "result.json"
                    record = (
                        json.loads(path.read_text()) if path.is_file() else dict(status="failed")
                    )
                    if timed_out or code != 0 or record.get("job_id") != job["job_id"]:
                        record = dict(
                            status="failed",
                            job_id=job["job_id"],
                            error=record.get(
                                "error",
                                "episode wall timeout" if timed_out else f"worker exited {code}",
                            ),
                        )
                    record.update(
                        gpu_id=endpoint.gpu_id,
                        attempt=directory.name,
                        worker_log=str(directory / "worker.log"),
                    )
                    active.remove(item)
                    slots.append(endpoint)
                    if record["status"] == "failed" and attempts[job["job_id"]] <= parallel.retries:
                        pending.append(job)
                        print(f"Retrying {job['job_id']}: {record.get('error')}", flush=True)
                    else:
                        records[job["job_id"]] = record
                        _atomic_json(root / "jobs" / job["job_id"] / "result.json", record)
                        print(
                            f"[{len(records)}/{len(plan['jobs'])}] GPU {endpoint.gpu_id} {job['job_id']}: "
                            f"{record['status']}",
                            flush=True,
                        )
                    _write_parallel_summary(root, plan, records, "running", service_records)
                time.sleep(0.1)
            failed = sum(r["status"] == "failed" for r in records.values())
            _write_parallel_summary(
                root, plan, records, "failed" if failed else "complete", service_records
            )
            if failed:
                raise RuntimeError(f"{failed} infrastructure failures; resume with --resume {root}")
        except BaseException as error:
            _write_parallel_summary(
                root,
                plan,
                records,
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                service_records,
                f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            for _, _, process, _, _ in active:
                _stop_worker(process)
            pool.close()
    return root / "suite.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    raise SystemExit(_worker_main(parser.parse_args().worker))

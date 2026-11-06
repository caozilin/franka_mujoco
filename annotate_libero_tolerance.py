"""Annotate selected LIBERO nominal episodes with the current Bayesian DSP search."""

import argparse
import fcntl
import os
import sys
import signal
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import traceback

from tasktol.data.libero_annotation.source import discover, write, read, sha, select_first_successful_per_task
from tasktol.data.libero_annotation.workflow import annotate_episode


def run_job(job):
    source, options = job
    try:
        return annotate_episode(source, **options)
    except Exception as error:
        output = Path(options["output_root"]) / source.suite / f"task_{source.task_id:02d}" / source.demo
        record = dict(
            complete=False,
            status="adapter_error",
            suite=source.suite,
            task_id=source.task_id,
            demo=source.demo,
            source_episode_index=source.episode_index,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        write(output / "adapter_error.json", record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", type=Path)
    parser.add_argument("--search-prepared", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--extra",
        type=int,
        default=16,
        help="Adaptive DSP queries per subtask after unchanged structured initialization",
    )
    parser.add_argument("--preflight", action="store_true", help="Only first two structured probes; no labels")
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--source-index", type=Path)
    parser.add_argument("--mask-table", type=Path)
    parser.add_argument("--robosuite-assets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--episode", action="append", help="Exact suite/task_id/demo_id; repeat to select a small sample"
    )
    parser.add_argument("--all", action="store_true", help="Explicitly select all nominal episodes")
    parser.add_argument("--first-successful-per-task", type=int,
                        help="Select this many audited successful demos per task in original demo-ID order")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clearance-epsilon-m", type=float, default=1e-6,
                        help="Numerical slack for baseline-relative clearance, default 1 micrometre")
    parser.add_argument(
        "--dry-run", action="store_true", help="Resolve source episodes only, without loading models or searching"
    )
    args = parser.parse_args()
    import math
    if not math.isfinite(args.clearance_epsilon_m) or args.clearance_epsilon_m < 0:
        parser.error("--clearance-epsilon-m must be finite and nonnegative")

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    if args.search_prepared:
        from tasktol.data.libero_annotation.dsp import search_prepared

        print(search_prepared(args.search_prepared, extra=args.extra, preflight=args.preflight), flush=True)
        return
    if args.openpi_root is None or args.output is None:
        parser.error("--openpi-root and --output are required")
    root = args.openpi_root.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if sum((bool(args.episode), args.all, args.first_successful_per_task is not None)) != 1:
        parser.error("Select exactly one of --episode, --all, --first-successful-per-task")
    raw = args.raw_dir or root / "data/libero_tasktol_joint_servo/20261101_full_v1"
    index = (
        args.source_index
        or root / "data/lerobot/caozilin/libero_reconstructed_full_20261101/meta/reconstruction_sources.json"
    )
    masks = args.mask_table or root / "examples/libero/configs/libero40_semantic_tolerances_deg.json"
    sources = discover(raw, index)
    if args.first_successful_per_task is not None:
        sources = select_first_successful_per_task(sources, args.first_successful_per_task)
    elif not args.all:
        requested = set(args.episode)
        if len(requested) != len(args.episode):
            parser.error("Duplicate requested episodes")
        sources = tuple(s for s in sources if f"{s.suite}/{s.task_id:02d}/{s.demo}" in requested)
        if len(sources) != len(requested):
            parser.error("Requested episodes are not in the audited nominal dataset")
    manifest = dict(
        scope="pure offline kinematics; self and table geometry; no physics or policy inference",
        planned_episodes=len(sources),
        control_hz=20,
        workers=args.workers,
        extra_queries_per_subtask=args.extra,
        preflight=args.preflight,
        selection="first successful demos in numeric demo-ID order" if args.first_successful_per_task else "explicit episodes" if args.episode else "all audited episodes",
        authored_angle_use="per-axis signed search upper bounds from authored degrees; strict zero axes",
        clearance_policy=dict(type="baseline_relative_clearance_v1", minimum_m=.005, epsilon_m=args.clearance_epsilon_m),
        mask_table=str(masks.resolve()), mask_table_sha256=sha(masks),
        source_index=str(index.resolve()), source_index_sha256=sha(index),
        code_sha256={str(p): sha(p) for p in [
            *sorted((Path(__file__).resolve().parent / "tasktol").rglob("*.py")),
            *[Path(__file__).resolve().parent / name for name in (
                "annotate_libero_tolerance.py", "label_franka_nominal_dsp.py", "botorch_joint_search.py",
                "literature_botorch_search.py", "benchmark_joint_pre_post_t1_60.py",
                "benchmark_reduced_joint_init_t1_60.py", "recover_dsp_random_fit.py")]]},
        sources=[
            dict(
                episode_index=s.episode_index,
                suite=s.suite,
                task_id=s.task_id,
                demo=s.demo,
                folder=str(s.folder),
                frames=s.frames,
            )
            for s in sources
        ],
    )
    if args.dry_run:
        print(manifest, flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    batch_lock = (args.output / "annotation.lock").open("a")
    fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    request_path = args.output / "annotation_request.json"
    if request_path.exists() and read(request_path) != manifest:
        raise ValueError("Batch request changed; use a new output directory")
    write(request_path, manifest)
    write(args.output / "annotation_process.json", dict(pid=os.getpid(), command=sys.argv))
    options = dict(
        openpi_root=root,
        output_root=args.output,
        mask_table=masks,
        robosuite_assets=args.robosuite_assets,
        extra=args.extra,
        preflight=args.preflight,
        clearance_epsilon_m=args.clearance_epsilon_m,
    )
    jobs = [(s, options) for s in sources]
    results = []
    if args.workers == 1:
        iterator = map(run_job, jobs)
        for result in iterator:
            results.append(result)
            print(result, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_job, jobs):
                results.append(result)
                print(result, flush=True)
    summary = dict(
        complete=all(r["complete"] for r in results),
        processing_complete=all(r["complete"] for r in results),
        all_labeled=all(r["status"] == "labeled" for r in results),
        processed=len(results),
        labeled=sum(r["status"] == "labeled" for r in results),
        no_feasible_label=sum(r["status"] == "no_feasible_label" for r in results),
        adapter_errors=sum(r["status"] == "adapter_error" for r in results),
        baseline_unavailable=sum(r["status"] == "baseline_unavailable" for r in results),
        results=results,
    )
    write(args.output / "annotation_summary.json", summary)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

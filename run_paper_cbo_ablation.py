"""Run resumable paired ablations in order, with a report after every stage."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo_ablation import DEFAULT_OUTPUT, VARIANTS, read_json, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--start", choices=VARIANTS, default="m0")
    p.add_argument("--through", choices=VARIANTS, default="m3")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--detach",action="store_true",help="Run this immediate experiment independently of the terminal")
    args = p.parse_args()
    start, end = VARIANTS.index(args.start), VARIANTS.index(args.through)
    if end < start or args.workers < 1:
        p.error("Invalid stage interval/workers")
    if args.detach:
        args.output.mkdir(parents=True,exist_ok=True)
        with (args.output/"pipeline.log").open("a") as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),
                *[s for s in sys.argv[1:] if s!="--detach"]],stdout=log,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True)
        launch={"pid":child.pid,"process_group":child.pid,"start":args.start,"through":args.through,
                "workers":args.workers,"output":str(args.output.resolve()),
                "kind":"immediate finite experiment, not a recurring job"}
        write_json(args.output/"launch.json",launch)
        print(json.dumps(launch),flush=True)
        return
    protocol = Path("experiment_records/2026-10-08_paper_cbo_ablation/protocol_zh.md")
    run_manifest = {"protocol": str(protocol.resolve()), "protocol_sha256": sha(protocol),
                    "runner_sha256": sha("benchmark_paper_cbo_ablation.py"),
                    "analysis_sha256": sha("analyze_paper_cbo_ablation.py"),
                    "collector_sha256": sha("collect_paper_cbo_clearance.py"),
                    "cost_sha256":sha("benchmark_paper_cbo_clearance_cost.py"),
                    "audit_sha256":sha("verify_paper_cbo_ablation_reproducibility.py"), "workers": args.workers}
    target = args.output / "pipeline_manifest.json"
    if target.exists() and read_json(target) != run_manifest:
        raise ValueError("Changed preregistered protocol/code during resumable experiment")
    write_json(target, run_manifest)
    for v in VARIANTS[:start]:
        if not (args.output / f"completion_{v}.json").exists():
            raise ValueError(f"Earlier stage {v} must complete first")
    env = dict(os.environ)
    env.update(MUJOCO_GL="egl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    started = time.monotonic()

    def command(script, extra, label):
        write_json(args.output / "pipeline_status.json", {"pid": os.getpid(), "stage": label,
            "status": "running", "elapsed_seconds": time.monotonic()-started})
        with (args.output / f"{label}.log").open("a") as log:
            result = subprocess.run([sys.executable, script, "--output", str(args.output), *extra],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            write_json(args.output / "pipeline_status.json", {"pid": os.getpid(), "stage": label,
                "status": "failed", "exit_code": result.returncode, "log": str(args.output / f"{label}.log")})
            raise RuntimeError(f"{label} failed; inspect its log; checkpoints retained")

    for variant in VARIANTS[start:end+1]:
        if variant == "m1":
            command("collect_paper_cbo_clearance.py", ["--workers", str(args.workers)], "clearance")
            command("benchmark_paper_cbo_clearance_cost.py", ["--workers",str(args.workers)],"recorder_cost")
        command("benchmark_paper_cbo_ablation.py", ["--variant", variant, "--workers", str(args.workers)], variant)
        command("analyze_paper_cbo_ablation.py", [], f"analysis_through_{variant}")
        if variant != "m0":
            command("verify_paper_cbo_ablation_reproducibility.py",
                    ["--experiment",str(args.output),"--variant",variant],f"audit_{variant}")
            command("analyze_paper_cbo_ablation.py", [], f"analysis_through_{variant}")
        print(json.dumps({"completed_stage": variant, "elapsed_seconds": time.monotonic()-started}), flush=True)
    write_json(args.output / "pipeline_status.json", {"status": "complete", "through": args.through,
        "elapsed_seconds": time.monotonic()-started})


if __name__ == "__main__":
    main()

"""Audit the completed paired sweep and bootstrap paired metric differences."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from benchmark_acceleration_objective_sweep import LABELS, METRICS, TASK_IDS, WEIGHTS, _digest, _dump


def paired_bootstrap(baseline, candidate, seeds, *, repetitions=10000, random_seed=20261016):
    """Resample seed clusters, preserving baseline pairing and cross-task seeds."""
    baseline, candidate = np.asarray(baseline, float), np.asarray(candidate, float)
    _, index = np.unique(seeds, return_inverse=True)
    clusters = int(index.max()) + 1
    base_sum = np.bincount(index, weights=baseline, minlength=clusters)
    candidate_sum = np.bincount(index, weights=candidate, minlength=clusters)
    count = np.bincount(index, minlength=clusters)
    draw = np.random.default_rng(random_seed).integers(0, clusters, (repetitions, clusters))
    base_draw, candidate_draw = base_sum[draw].sum(axis=1), candidate_sum[draw].sum(axis=1)
    delta_draw = (candidate_draw-base_draw)/count[draw].sum(axis=1)
    percent_draw = 100*(candidate_draw/base_draw-1)
    delta_ci = np.quantile(delta_draw, [.025, .975])
    percent_ci = np.quantile(percent_draw, [.025, .975])
    return {
        "paired_samples": len(baseline), "seed_clusters": clusters,
        "baseline_mean": float(baseline.mean()), "candidate_mean": float(candidate.mean()),
        "mean_delta": float((candidate-baseline).mean()),
        "delta_ci95_low": float(delta_ci[0]), "delta_ci95_high": float(delta_ci[1]),
        "change_percent": float(100*(candidate.mean()/baseline.mean()-1)),
        "percent_ci95_low": float(percent_ci[0]), "percent_ci95_high": float(percent_ci[1]),
        "candidate_lower": int(np.sum(candidate < baseline-1e-10)),
        "candidate_higher": int(np.sum(candidate > baseline+1e-10)),
    }


def analyze(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text())
    project = Path(__file__).resolve().parent
    source_files = [project/"benchmark_acceleration_objective_sweep.py", *sorted((project/"tasktol").rglob("*.py"))]
    fingerprint = hashlib.sha256()
    for path in source_files:
        fingerprint.update(str(path.relative_to(project)).encode())
        fingerprint.update(path.read_bytes())
    assert fingerprint.hexdigest() == manifest["source_sha256"], "Backend source changed during experiment"
    assert manifest["tasks"] == list(TASK_IDS)
    assert manifest["seeds"] == list(range(50))
    assert manifest["weights"] == list(WEIGHTS)
    assert manifest["workers"] == 10
    records = [json.loads(path.read_text()) for path in sorted((root/"raw").glob("*/seed_*/acc_*.json"))]
    lookup = {(r["task_id"], r["seed"], r["acceleration_weight"]): r for r in records}
    expected = {(t,s,w) for t in TASK_IDS for s in range(50) for w in WEIGHTS}
    assert set(lookup) == expected and len(records) == len(expected) == 1250
    statuses, failure_types = Counter(), Counter()
    release_max_deg = 0.0
    total_frames = 0
    for task in TASK_IDS:
        for seed in range(50):
            nominal_path = root/"raw"/task/f"seed_{seed:02d}"/"nominal.json"
            group = [lookup[(task,seed,w)] for w in WEIGHTS]
            if not nominal_path.exists():
                assert all(r["failure_kind"] in ("planning_failure", "setup_exception") for r in group)
                continue
            nominal = json.loads(nominal_path.read_text())
            nominal_hash = nominal.pop("sha256")
            assert _digest(nominal) == nominal_hash
            for record in group:
                assert record["nominal_sha256"] == nominal_hash
                result = record.get("result")
                if result is None:
                    continue
                spec, evaluation = result["spec"], result["evaluation"]
                assert spec["execution_mode"] == "kinematic"
                assert spec["seed"] == spec["environment_seed"] == seed
                assert spec["environment_randomization_probability"] == 1.0
                assert spec["sqp_squared_acceleration_weight"] == record["acceleration_weight"]
                assert spec["sqp_loss_weights"] == [1,0,1]
                assert spec["sqp_loss_profile"] == "delta_q_squared_only"
                assert spec["sqp_symmetric_limits_deg"] == [30,30,30]
                assert spec["sqp_max_time_s"] == 0
                assert spec["ipopt_max_iterations"] == 20
                assert spec["sqp_stage_rotation_masks"] == nominal["stage_rotation_masks"]
                assert not spec["sqp_unbounded_rotation"]
                assert not spec["kinematic_check_table_collisions"]
                assert evaluation["physics_steps"] == 0
                assert evaluation["collision_scope"] == ["robot_self"]
                assert not evaluation["task_interaction"]
                assert not evaluation["objects_considered"]
                assert evaluation["control_rate_hz"] == 10
                assert spec["maximum_frames"] >= evaluation["planned_frames"]
                assert evaluation["planned_frames"] == len(nominal["frames"])
                assert evaluation["pending_subtasks"] == 0
                assert record["trajectory_complete"] == evaluation["trajectory_complete"]
                metrics = result["trajectory_kinematics"]
                assert metrics["samples"] == evaluation["executed_frames"]
                if record["trajectory_complete"]:
                    assert metrics["samples"] == len(nominal["frames"])
                    assert not result["hard_failure_reasons"]
                assert all(v is not None and np.isfinite(v) and v >= 0 for k,v in metrics.items() if k in METRICS)
                for subtask in evaluation["sqp_subtask_stage_release_extrema_deg"]:
                    for stage in ("pregrasp", "postgrasp"):
                        for values in subtask[stage].values():
                            release_max_deg = max(release_max_deg, float(np.max(np.abs(values))))
                total_frames += evaluation["executed_frames"]
                statuses.update(evaluation["optimizer_statuses"])
    for r in records:
        if not r["trajectory_complete"]:
            failure_types[(r["acceleration_weight"], r["failure_kind"])] += 1
    # Accept only the backend's numerical feasibility tolerance at the wall.
    assert release_max_deg <= 30.00001
    rows = []
    for task in (*TASK_IDS, "overall"):
        tasks = TASK_IDS if task == "overall" else (task,)
        common = [(t,s) for t in tasks for s in range(50) if all(lookup[(t,s,w)]["trajectory_complete"] for w in WEIGHTS)]
        if not common:
            continue
        for metric in METRICS:
            baseline = [lookup[(t,s,0.0)]["result"]["trajectory_kinematics"][metric] for t,s in common]
            for weight in WEIGHTS:
                candidate = [lookup[(t,s,weight)]["result"]["trajectory_kinematics"][metric] for t,s in common]
                rows.append({"task_id": task, "metric": metric, "acceleration_weight": weight, **paired_bootstrap(baseline, candidate, [s for t,s in common])})
    with (root/"paired_bootstrap.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _dump(root/"paired_bootstrap.json", {"repetitions":10000, "random_seed":20261016, "method":"paired percentile bootstrap; cluster by seed, including across tasks for overall", "rows":rows})
    lines = ["# 配对差异与置信区间", "", "仅使用每个任务五组均完整的同 seed 交集，变化 = (候选组均值/系数0组均值−1)×100%。95% 区间采用 10,000 次配对 bootstrap；整体按 seed 成组重采样，保留同 seed 跨任务的相关性。区间未经多重比较校正。速度、加速度负值更好；mY、最小σ正值更好。", ""]
    titles = dict(zip(METRICS, ("速度", "加速度", "mY", "全轨迹最小σ")))
    for task in (*TASK_IDS, "overall"):
        lines += [f"## {LABELS.get(task, '整体')}", "", "| 系数 | 指标 | 配对样本 | 变化% | 95%区间 |", "|---|---|---:|---:|---|"]
        for row in rows:
            if row["task_id"] == task and row["acceleration_weight"] != 0:
                lines.append(f"| {row['acceleration_weight']:g} | {titles[row['metric']]} | {row['paired_samples']} | {row['change_percent']:.4f} | [{row['percent_ci95_low']:.4f}, {row['percent_ci95_high']:.4f}] |")
        lines.append("")
    (root/"paired_statistics.md").write_text("\n".join(lines))
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    with tarfile.open(root/"source_snapshot.tar.gz", "w:gz") as archive:
        for path in [*source_files, Path(__file__)]:
            archive.add(path, arcname=str(path.relative_to(project)))
    audit = {
        "complete": True, "records": len(records), "expected_records":1250,
        "complete_trajectories": sum(r["trajectory_complete"] for r in records),
        "failed_trajectories": sum(not r["trajectory_complete"] for r in records),
        "recorded_frames": total_frames, "physics_steps":0,
        "collision_scope":["robot_self"], "largest_recorded_release_deg":release_max_deg,
        "solver_status_counts":dict(statuses),
        "failure_counts":[{"acceleration_weight":w,"kind":kind,"count":count} for (w,kind),count in sorted(failure_types.items())],
        "manifest_sha256":sha(root/"manifest.json"), "summary_sha256":sha(root/"summary.json"),
        "source_snapshot_sha256":sha(root/"source_snapshot.tar.gz"),
        "raw_file_sha256":{str(path.relative_to(root)):sha(path) for path in sorted((root/"raw").rglob("*.json"))},
        "audit":"Exact 5 tasks × 50 seeds × 5 weights; matched nominal hash, DR seeds, costs, release caps, complete lengths, no physics, self-collision scope; no task-success filtering",
    }
    _dump(root/"completion.json", audit)
    print(json.dumps({key:value for key,value in audit.items() if key != "raw_file_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    analyze(parser.parse_args().output)

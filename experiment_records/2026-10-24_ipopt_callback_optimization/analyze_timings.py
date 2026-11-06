"""Trajectory-paired descriptive timing statistics; no simulation."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from benchmark_ipopt_single_step_speed import write_json


def analyze(folder):
    rows = []
    for name in ("rollouts", "ui_realtime", "cumulative"):
        path = folder / name / "summary.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for group in data["groups"]:
            pairs = [p for p in data["pairs"] if p["budget"] == group["budget"]
                     and p["condition"] == group["condition"] and not any(p["errors"])]
            reductions = [1. - p["controller_p50_ms"][1] / p["controller_p50_ms"][0] for p in pairs]
            walls, controls = [[], []], [[], []]
            for p in pairs:
                for i, variant in enumerate(("baseline", "optimized")):
                    raw = json.loads((ROOT / p["folder"] / variant / "result.json").read_text())
                    walls[i].append(raw["episode_wall_s"])
                    controls[i].append(sum(raw["controller_wall_samples_ms"]) / 1000.)
            pooled = group["controller_wall_ms"]
            rows.append(dict(matrix=name, budget=group["budget"], condition=group["condition"],
                pairs=len(pairs), controller_p50_ms=[r["p50"] for r in pooled],
                controller_p95_ms=[r["p95"] for r in pooled],
                pooled_p50_time_reduction=1. - pooled[1]["p50"] / pooled[0]["p50"],
                median_trajectory_p50_time_reduction=float(np.median(reductions)),
                trajectory_p50_reduction_min_max=[min(reductions), max(reductions)],
                controller_total_s=[sum(v) for v in controls],
                episode_total_wall_s=[sum(v) for v in walls],
                episode_wall_reduction=1. - sum(walls[1]) / sum(walls[0]),
                controller_fraction_of_episode_wall=[sum(c) / sum(w) for c, w in zip(controls, walls)]))
    write_json(folder / "timing_analysis.json", rows)
    return rows


if __name__ == "__main__":
    print(json.dumps(analyze(Path(__file__).resolve().parent), indent=2))

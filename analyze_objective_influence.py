"""Aggregate per-task conditioning occupancy and SQP objective influence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


TERMS = ("delta_q_squared", "acceleration_squared", "conditioning")
REGIONS = ("healthy", "transition", "critical")
PHASES = ("pregrasp", "grasp", "postgrasp", "release")


def _term_summary(frames: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = np.asarray([
        [frame["optimizer"][field].get(term, 0.0) for term in TERMS]
        for frame in frames
    ], dtype=float)
    if not len(values):
        return {"samples": 0}
    row_sum = values.sum(axis=1)
    shares = np.divide(
        values, row_sum[:, None], out=np.zeros_like(values),
        where=row_sum[:, None] > 1.0e-15,
    )
    total = float(values.sum())
    return {
        "mean_norm": {
            term: float(values[:, i].mean()) for i, term in enumerate(TERMS)
        },
        "aggregate_norm_share": {
            term: float(values[:, i].sum() / total) if total > 1.0e-15 else 0.0
            for i, term in enumerate(TERMS)
        },
        "mean_per_frame_norm_share": {
            term: float(shares[:, i].mean()) for i, term in enumerate(TERMS)
        },
        "nonzero_frame_fraction": {
            term: float(np.mean(values[:, i] > 1.0e-15))
            for i, term in enumerate(TERMS)
        },
    }


def _summarize(frames: list[dict[str, Any]]) -> dict[str, Any]:
    if not frames:
        return {"samples": 0}
    regions = np.asarray([
        frame["optimizer"]["conditioning"]["region"] for frame in frames
    ], dtype=object)
    activation = np.asarray([
        frame["optimizer"]["conditioning"]["activation"] for frame in frames
    ], dtype=float)
    return {
        "samples": len(frames),
        "region_fraction": {
            region: float(np.mean(regions == region)) for region in REGIONS
        },
        "mean_activation": float(activation.mean()),
        "active_fraction": float(np.mean(activation > 0.0)),
        "cost": _term_summary(frames, "task_costs"),
        "gradient": _term_summary(frames, "objective_gradient_norms"),
        "hard_constraint_tangent_gradient": _term_summary(
            frames, "objective_tangent_gradient_norms",
        ),
        "mean_gradient_cancellation_ratio": float(np.mean([
            frame["optimizer"]["objective_gradient_cancellation_ratio"]
            for frame in frames
        ])),
        "mean_tangent_gradient_cancellation_ratio": float(np.mean([
            frame["optimizer"][
                "objective_tangent_gradient_cancellation_ratio"
            ]
            for frame in frames
        ])),
    }


def _combine(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [summary for summary in summaries if summary.get("samples", 0)]
    if not summaries:
        return {"samples": 0}
    counts = np.asarray([summary["samples"] for summary in summaries], dtype=float)
    total_samples = int(np.sum(counts))
    result: dict[str, Any] = {"samples": total_samples}
    result["region_fraction"] = {
        region: float(np.average([
            summary["region_fraction"][region] for summary in summaries
        ], weights=counts))
        for region in REGIONS
    }
    result["mean_activation"] = float(np.average(
        [summary["mean_activation"] for summary in summaries], weights=counts,
    ))
    result["active_fraction"] = float(np.average(
        [summary["active_fraction"] for summary in summaries], weights=counts,
    ))

    def combine_terms(key: str) -> dict[str, Any]:
        mean_field = "mean" if key == "cost" else "mean_norm"
        mean_norm = {
            term: float(np.average([
                summary[key][mean_field][term] for summary in summaries
            ], weights=counts))
            for term in TERMS
        }
        total_norm = sum(mean_norm.values())
        if key == "cost":
            return {
                "mean": mean_norm,
                "aggregate_share": {
                    term: value / total_norm if total_norm > 1.0e-15 else 0.0
                    for term, value in mean_norm.items()
                },
            }
        mean_share = {
            term: float(np.average([
                summary[key]["mean_per_frame_norm_share"][term]
                for summary in summaries
            ], weights=counts))
            for term in TERMS
        }
        nonzero = {
            term: float(np.average([
                summary[key]["nonzero_frame_fraction"][term]
                for summary in summaries
            ], weights=counts))
            for term in TERMS
        }
        return {
            "mean_norm": mean_norm,
            "aggregate_norm_share": {
                term: value / total_norm if total_norm > 1.0e-15 else 0.0
                for term, value in mean_norm.items()
            },
            "mean_per_frame_norm_share": mean_share,
            "nonzero_frame_fraction": nonzero,
        }

    result["cost"] = combine_terms("cost")
    result["gradient"] = combine_terms("gradient")
    result["hard_constraint_tangent_gradient"] = combine_terms(
        "hard_constraint_tangent_gradient",
    )
    result["mean_gradient_cancellation_ratio"] = float(np.average(
        [summary["mean_gradient_cancellation_ratio"] for summary in summaries],
        weights=counts,
    ))
    result["mean_tangent_gradient_cancellation_ratio"] = float(np.average(
        [summary["mean_tangent_gradient_cancellation_ratio"]
         for summary in summaries],
        weights=counts,
    ))
    return result


def analyze(payload: dict[str, Any]) -> dict[str, Any]:
    objective = payload.get("configuration", {}).get("objective", {})
    conditioning = objective.get("conditioning", {})
    by_task: dict[str, list[dict[str, Any]]] = {}
    for episode in payload["episodes"]:
        by_task.setdefault(episode["dataset_task_id"], []).append(episode)
    tasks = []
    for task_id in sorted(by_task):
        episodes = by_task[task_id]
        conditions = {}
        condition_names = tuple(episodes[0]["conditions"])
        for condition in condition_names:
            summaries = [
                episode["conditions"][condition]["objective_influence"]["overall"]
                for episode in episodes
            ]
            conditions[condition] = {
                "task_success_rate": float(np.mean([
                    episode["conditions"][condition]["task_success"]
                    for episode in episodes
                ])),
                "objective_influence": _combine(summaries),
                "by_phase": {
                    phase: _combine([
                        episode["conditions"][condition]["objective_influence"]
                        ["by_phase"][phase]
                        for episode in episodes
                    ])
                    for phase in PHASES
                },
            }
        tasks.append({
            "dataset_task_id": task_id,
            "seeds": len(episodes),
            "conditions": conditions,
        })
    return {
        "objective_definition": {
            "terms": TERMS,
            "weights": {
                "delta_q_squared": float(
                    objective.get("squared_delta_q_weight", 1.0)
                ),
                "acceleration_squared": float(
                    objective.get("squared_acceleration_weight", 1.0)
                ),
                "conditioning": float(conditioning.get("weight", 1.0)),
            },
            "conditioning_regions": {
                "healthy": "eta >= eta_high (0.10)",
                "transition": "eta_low < eta < eta_high (0.05 < eta < 0.10)",
                "critical": "eta <= eta_low (0.05)",
            },
            "gradient_note": (
                "gradient shares measure local first-order influence; the two "
                "quadratic terms also contribute fixed Hessian curvature"
            ),
        },
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(json.loads(args.results.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

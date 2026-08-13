"""Extract 12-dim rotation tolerance values from all tolerance_annotation.json
files in v1 dataset and write CSV. When a single_axis_*.json file exists in the
same directory, its bounds are used preferentially."""
from __future__ import annotations

import csv
import json
from pathlib import Path

DATASET_ROOT = Path("datasets/v1")
OUTPUT_CSV = Path("datasets/v1_tolerance_summary_v2.csv")

COLUMNS = [
    "robot_uid",
    "training_scene_id",
    "training_task_id",
    "scene",
    "task",
    "pre_rx_neg",
    "pre_rx_pos",
    "pre_ry_neg",
    "pre_ry_pos",
    "pre_rz_neg",
    "pre_rz_pos",
    "post_rx_neg",
    "post_rx_pos",
    "post_ry_neg",
    "post_ry_pos",
    "post_rz_neg",
    "post_rz_pos",
    "source",
]


def _extract_bounds(data: dict, key: str) -> tuple[list[float], list[float]]:
    """Read 12-dim bounds from the preferred key, fallback to signed_boundaries_deg."""
    bounds = data.get(key)
    if bounds is not None:
        pre = list(bounds.get("pregrasp", [0.0] * 6))
        post = list(bounds.get("postgrasp", [0.0] * 6))
    else:
        sb = data.get("signed_boundaries_deg")
        if sb is not None:
            pre_raw = sb.get("pregrasp", {})
            post_raw = sb.get("postgrasp", {})
            pre = []
            post = []
            for axis in ("x", "y", "z"):
                pre.append(float(pre_raw.get(axis, {}).get("negative", 0.0)))
                pre.append(float(pre_raw.get(axis, {}).get("positive", 0.0)))
                post.append(float(post_raw.get(axis, {}).get("negative", 0.0)))
                post.append(float(post_raw.get(axis, {}).get("positive", 0.0)))
        else:
            pre = [0.0] * 6
            post = [0.0] * 6
    pre = (pre + [0.0] * 6)[:6]
    post = (post + [0.0] * 6)[:6]
    return pre, post


def main() -> None:
    # Collect all tolerance_annotation.json files
    ann_files = sorted(DATASET_ROOT.rglob("tolerance_annotation.json"))
    print(f"Found {len(ann_files)} tolerance_annotation.json files")

    rows = []
    missing = []
    for f in ann_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            missing.append((str(f), f"read error: {e}"))
            continue

        parent = f.parent
        source = "tolerance_annotation"
        single_axis_files = sorted(parent.glob("single_axis_*.json"))
        if single_axis_files:
            # Use the most recently modified single-axis file
            sa_file = max(single_axis_files, key=lambda p: p.stat().st_mtime)
            try:
                sa_data = json.loads(sa_file.read_text(encoding="utf-8"))
                pre, post = _extract_bounds(sa_data, "rotation_tolerance_bounds_deg")
                source = sa_file.name
            except Exception as e:
                pre, post = _extract_bounds(data, "rotation_tolerance_bounds_deg")
                missing.append((str(sa_file), f"fallback to main: {e}"))
        else:
            pre, post = _extract_bounds(data, "rotation_tolerance_bounds_deg")

        row = {
            "robot_uid": data.get("robot_uid", ""),
            "training_scene_id": data.get("training_scene_id", ""),
            "training_task_id": data.get("training_task_id", ""),
            "scene": data.get("scene", ""),
            "task": data.get("task", ""),
            "pre_rx_neg": pre[0],
            "pre_rx_pos": pre[1],
            "pre_ry_neg": pre[2],
            "pre_ry_pos": pre[3],
            "pre_rz_neg": pre[4],
            "pre_rz_pos": pre[5],
            "post_rx_neg": post[0],
            "post_rx_pos": post[1],
            "post_ry_neg": post[2],
            "post_ry_pos": post[3],
            "post_rz_neg": post[4],
            "post_rz_pos": post[5],
            "source": source,
        }
        rows.append(row)

    rows.sort(key=lambda r: (r["robot_uid"], r["training_scene_id"], r["training_task_id"]))

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {OUTPUT_CSV}")
    if missing:
        print(f"Skipped/fallback {len(missing)} files:")
        for p, reason in missing:
            print(f"  {p}: {reason}")


if __name__ == "__main__":
    main()

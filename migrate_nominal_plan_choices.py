"""Historical import: validated v2 mean-velocity choices into v3 tables ONLY.

The old experiment is immutable. DR routing comes from its saved backend
result, never from assumptions about the episode seed. Current v4 selection
uses absolute travel and requires new screening; this historical tool cannot
promote mean-velocity choices into v4 or verify them with the current selector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from tasktol.simulation.nominal_plan_table import (
    REPO_ROOT, digest, entry_lock, selection_cache_path, write_record,
)


def read_checked(path):
    record = json.loads(Path(path).read_text())
    clean = {k: v for k, v in record.items() if k != "content_sha256"}
    if record.get("content_sha256") != digest(clean):
        raise ValueError(f"Corrupt nominal table: {path}")
    return record


def migrate_choice(row, manifest, *, source_experiment):
    source_path = Path(row["table_path"])
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if source_sha != row["table_sha256"]:
        raise ValueError("Historical table file changed")
    source = read_checked(source_path)
    old = source["identity"]
    if old["schema_version"] != 2 or not source["complete"]:
        raise ValueError("Require a complete v2 choice table")
    if (old["scene"], old["task"], old["robot_uid"], old["episode_seed"]) != (
        manifest["scene"], manifest["task"], manifest["robot"], row["seed"]
    ) or old["backend_code_sha256"] != manifest["backend_code_sha256"]:
        raise ValueError("Historical table provenance mismatch")
    if source["entry_key"] != digest(old) or source["candidates"] != old["candidate_definitions"]:
        raise ValueError("Historical candidate identity mismatch")
    observations = source["observations"]
    if len(observations) != len(source["candidates"]) or any(
        obs["candidate_id"] != candidate["candidate_id"]
        for obs, candidate in zip(observations, source["candidates"])
    ):
        raise ValueError("Historical candidate observations incomplete")
    best = min((i for i, obs in enumerate(observations) if obs["feasible"]),
               key=lambda i: (observations[i]["velocity_rad_s"], i), default=None)
    expected_id = None if best is None else source["candidates"][best]["candidate_id"]
    if source["selected_index"] != best or source["selected_candidate_id"] != expected_id:
        raise ValueError("Historical selected candidate is not the recorded minimum")
    saved = json.loads(Path(row["raw_paths"]["new"]).read_text())["result"]
    routing = saved["domain_randomization"]["seed_routing"]
    spec = saved["spec"]
    if (spec["scene"], spec["task"], spec["robot_uid"], spec["seed"]) != (
        old["scene"], old["task"], old["robot_uid"], old["episode_seed"]
    ):
        raise ValueError("Saved backend result does not match the choice table")
    saved_table = saved["domain_randomization"]["nominal_plan_table"]
    if (Path(saved_table["path"]).resolve() != source_path.resolve()
        or saved_table["entry_key"] != source["entry_key"]
        or saved_table["selected_candidate_id"] != expected_id
        or row["selected_candidate_id"] != expected_id):
        raise ValueError("Saved backend result selected a different table/candidate")
    dr_enabled = routing["environment_randomization_enabled"]
    if type(dr_enabled) is not bool or dr_enabled != (spec["environment_seed"] != -1):
        raise ValueError("Missing/inconsistent domain-randomization routing")
    # Keep this historical migration's mean-velocity policy in schema3. These
    # records must never become current cumulative-travel selection tables.
    identity = dict(schema_version=3, scene=old["scene"], task=old["task"],
        robot_uid=old["robot_uid"], episode_seed=old["episode_seed"],
        candidate_definitions=source["candidates"], domain_randomization_enabled=dr_enabled)
    destination = selection_cache_path(identity, root=os.environ.get(
        "TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(REPO_ROOT / "analysis_results/nominal_plan_table/v3")))
    entry = dict(identity=identity, entry_key=digest(identity),
        candidates=source["candidates"], observations=observations, complete=True,
        selected_index=best, selected_candidate_id=expected_id,
        cache_payload="discrete_selection_and_validation_summaries_only",
        migration_provenance=dict(source_table_path=str(source_path.resolve()),
            source_table_sha256=source_sha, source_experiment=str(Path(source_experiment).resolve()),
            policy="Reuse recorded discrete choice; no state matching or new candidate evaluation"))
    for field in ("validation_settings", "planning_conditions", "backend_code_sha256",
                  "runtime_versions", "uv_lock_sha256"):
        entry[field] = old[field]
    with entry_lock(destination):
        if destination.exists():
            current = read_checked(destination)
            if current["identity"] != identity or current["entry_key"] != digest(identity):
                raise ValueError("Destination cache identity mismatch")
            status = "kept_existing"
            # Never overwrite an existing choice or partial screening.
            selected = current.get("selected_candidate_id")
        else:
            write_record(destination, entry)
            status = "migrated"
            selected = expected_id
    return dict(seed=row["seed"], domain_randomization_enabled=dr_enabled,
        path=str(destination.resolve()), status=status, selected_candidate_id=selected,
        source_selected_candidate_id=expected_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        parser.error("Historical v3 mean-velocity choices cannot be verified by the current v4 absolute-travel selector")
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    summary = json.loads((args.experiment / "summary.json").read_text())
    rows = summary["results"]
    if not summary["complete"] or summary["errors"] or sorted(r["seed"] for r in rows) != sorted(manifest["seeds"]):
        raise ValueError("Require a complete experiment with one result per seed")
    checks = []
    for row in rows:
        check = migrate_choice(row, manifest, source_experiment=args.experiment)
        checks.append(check)
    report = dict(source_experiment=str(args.experiment.resolve()), checks=checks,
        migrated=sum(c["status"] == "migrated" for c in checks),
        kept_existing=sum(c["status"] == "kept_existing" for c in checks),
        verified=sum(c.get("cache_reused_without_replay", False) for c in checks),
        candidate_replays=0, physics_steps=0,
        mean_cached_initialization_seconds=None,
        verification_scope="Historical v2 to v3 import only; not current v4 selection")
    write_record(args.report, report)
    print(f"Migrated {report['migrated']}, kept {report['kept_existing']}, verified {report['verified']}")


if __name__ == "__main__":
    main()

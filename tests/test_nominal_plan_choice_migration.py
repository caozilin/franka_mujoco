import hashlib
import json

import pytest

from migrate_nominal_plan_choices import migrate_choice, read_checked
from tasktol.simulation.nominal_plan_table import digest, write_record


def source_fixture(tmp_path, *, dr_enabled):
    candidates = [dict(candidate_id="a"), dict(candidate_id="b")]
    identity = dict(schema_version=2, scene="scene", task="task", robot_uid="panda",
        episode_seed=25, candidate_definitions=candidates, initial_state={"qpos": [1, 2]},
        validation_settings={"kinematic_sampling_stride": 2}, planning_conditions={},
        backend_code_sha256="old-code", runtime_versions={}, uv_lock_sha256="old-lock")
    path = tmp_path / ("dr_on.json" if dr_enabled else "dr_off.json")
    write_record(path, dict(identity=identity, entry_key=digest(identity), candidates=candidates,
        complete=True, observations=[dict(candidate_id="a", feasible=True, velocity_rad_s=.3),
                                    dict(candidate_id="b", feasible=True, velocity_rad_s=.2)],
        selected_index=1, selected_candidate_id="b"))
    saved = tmp_path / ("saved_on.json" if dr_enabled else "saved_off.json")
    saved.write_text(json.dumps(dict(result=dict(
        spec=dict(scene="scene", task="task", robot_uid="panda", seed=25,
                  environment_seed=25 if dr_enabled else -1),
        domain_randomization=dict(seed_routing=dict(environment_randomization_enabled=dr_enabled),
            nominal_plan_table=dict(path=str(path), entry_key=digest(identity), selected_candidate_id="b"))))))
    row = dict(seed=25, table_path=str(path), selected_candidate_id="b",
        table_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), raw_paths={"new": str(saved)})
    manifest = dict(scene="scene", task="task", robot="panda", backend_code_sha256="old-code")
    return row, manifest


def test_migration_dr_split_and_idempotence(tmp_path, monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "destination"))
    on_row, manifest = source_fixture(tmp_path, dr_enabled=True)
    off_row, _ = source_fixture(tmp_path, dr_enabled=False)
    on = migrate_choice(on_row, manifest, source_experiment=tmp_path)
    off = migrate_choice(off_row, manifest, source_experiment=tmp_path)
    assert on["path"] != off["path"]
    assert on["status"] == off["status"] == "migrated"
    migrated = read_checked(on["path"])
    assert migrated["selected_index"] == 1
    assert migrated["identity"]["domain_randomization_enabled"] is True
    assert migrated["identity"]["schema_version"] == 3
    assert "selection_metric" not in migrated["identity"]
    assert "initial_state" not in migrated["identity"]
    assert migrated["backend_code_sha256"] == "old-code"
    # Keep the existing destination, including a different later choice.
    migrated.update(selected_index=0, selected_candidate_id="a")
    from pathlib import Path
    write_record(Path(on["path"]), migrated)
    before = Path(on["path"]).read_bytes()
    again = migrate_choice(on_row, manifest, source_experiment=tmp_path)
    assert again["status"] == "kept_existing" and again["selected_candidate_id"] == "a"
    assert Path(on["path"]).read_bytes() == before


def test_migration_rejects_changed_source(tmp_path, monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "destination"))
    row, manifest = source_fixture(tmp_path, dr_enabled=True)
    from pathlib import Path
    Path(row["table_path"]).write_text("{}")
    with pytest.raises(ValueError, match="file changed"):
        migrate_choice(row, manifest, source_experiment=tmp_path)


def test_migration_rejects_wrong_dr_routing(tmp_path, monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "destination"))
    row, manifest = source_fixture(tmp_path, dr_enabled=True)
    from pathlib import Path
    path = Path(row["raw_paths"]["new"])
    saved = json.loads(path.read_text())
    saved["result"]["spec"]["environment_seed"] = -1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="domain-randomization routing"):
        migrate_choice(row, manifest, source_experiment=tmp_path)

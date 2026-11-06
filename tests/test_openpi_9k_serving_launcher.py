"""The evaluation launcher must not alter training config or assets implicitly."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path


def test_explicit_checkpoint_assets_and_repo_id_do_not_mutate_config():
    path = Path(__file__).resolve().parents[1] / "experiment_records/2026-10-28_openpi_9k_unseen3/serve_checkpoint.py"
    spec = importlib.util.spec_from_file_location("serve_9k", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    @dataclass(frozen=True)
    class Assets:
        asset_id: str | None = None
        assets_dir: str = "old"

    @dataclass(frozen=True)
    class Data:
        repo_id: str
        assets: Assets

    @dataclass(frozen=True)
    class Config:
        data: Data
        model: str = "unchanged"

    config = Config(Data("old", Assets()))
    result = module.serving_config(config, "user/new", Path("/checkpoint/9000"))
    assert result.data.repo_id == result.data.assets.asset_id == "user/new"
    assert result.data.assets.assets_dir == "/checkpoint/9000/assets"
    assert result.model == config.model
    assert config.data.repo_id == "old"
    assert config.data.assets.assets_dir == "old"

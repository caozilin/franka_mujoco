from pathlib import Path
import shutil
import subprocess

import pytest


def test_local_orbit_controller():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for local browser-control unit tests")
    result = subprocess.run(
        [node, "--test", str(Path(__file__).with_name("coupled_orbit_controls.test.cjs"))],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

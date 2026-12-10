"""Entry points must resolve project packages and config outside the project cwd."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("entry", ["app.py", "cli.py"])
def test_entry_point_resolves_project_from_another_directory(entry, tmp_path):
    project = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(project / entry), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout

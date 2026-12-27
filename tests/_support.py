"""Test helpers for a shared, writable sandbox temp directory."""

from __future__ import annotations

import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def project_tmp():
    """Create a throwaway directory inside the project.

    ``tempfile.TemporaryDirectory`` creates 0o700 directories that can be
    impossible to write into inside restricted Windows sandboxes; using a
    normal project-local directory works in both local and sandboxed runs.
    The directory is ignored by git and removed afterwards.
    """
    base = PROJECT_ROOT / ".test_tmp"
    base.mkdir(exist_ok=True)
    path = base / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

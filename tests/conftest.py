"""Pytest configuration ensuring repo root, tests/, scripts/, and scan models/ are importable."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (
    REPO_ROOT,
    REPO_ROOT / "tests",
    REPO_ROOT / "scripts",
    REPO_ROOT / "scan models",
):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

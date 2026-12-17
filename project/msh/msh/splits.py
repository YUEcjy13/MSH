"""Split-manifest selection for A-line (0.1.3) vs B-line (0.2.0 + extension)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from msh.config import PROJECT_ROOT


def splits_path() -> Path:
    return Path(os.environ.get("MSH_SPLITS_MANIFEST",
                               str(PROJECT_ROOT / "manifests" / "splits_manifest.json")))


def load_splits() -> dict:
    return json.loads(splits_path().read_text())

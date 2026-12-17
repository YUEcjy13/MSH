#!/usr/bin/env python3
"""Collect a reproducible B0 manifest for the isolated AppWorld dev copy.

Run with the B-line interpreter, from the B-line repo:
  APPWORLD_ROOT=$BASE/root PYTHONPATH=. $BASE/env/bin/python \
      $BASE/scripts/collect_manifest.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
from pathlib import Path

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
REPO = BASE / "repo"
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
OUT = BASE / "manifests" / "environment_manifest.json"


def run(*args: str) -> str:
    try:
        return subprocess.check_output(args, cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as error:  # pragma: no cover - diagnostic only
        return f"<unavailable: {type(error).__name__}: {error}>"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import appworld
    from appworld.common.constants import COMPATIBLE_DB_VERSIONS, DB_VERSION, DATA_VERSION
    from generate.tasks.task_generators import BaseTaskGenerator

    packages = [
        "appworld",
        "pydantic",
        "pydantic-core",
        "fastapi",
        "starlette",
        "sqlmodel",
        "sqlalchemy",
        "cryptography",
        "httpx",
        "httpx2",
        "typer",
        "libcst",
    ]
    package_versions = {}
    for package in packages:
        try:
            package_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            package_versions[package] = None

    db_dir = ROOT / "data" / "base_dbs"
    db_files = {}
    if db_dir.exists():
        for path in sorted(db_dir.glob("*.db")):
            db_files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    bundles = []
    for path in sorted(REPO.glob("**/.source/*.bundle")):
        bundles.append(
            {
                "path": str(path.relative_to(REPO)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    generators = []
    for generator_id, klass in sorted(BaseTaskGenerator.iter_registered()):
        generators.append(
            {
                "id": generator_id,
                "class": klass.__name__,
                "required_apps": list(klass.required_apps),
                "difficulty": klass.difficulty,
                "deprecated": klass.deprecated,
            }
        )

    manifest = {
        "line": "B0-isolated-appworld-0.2.0-dev",
        "isolation": {
            "base": str(BASE),
            "repo": str(REPO),
            "appworld_root": str(ROOT),
            "old_project_data": "/seu_nvme/home/yaoli/220252280/MSH_extracted/MSH/dataset/appworld",
            "note": "This environment writes only under extension/appworld-dev.",
        },
        "versions": {
            "appworld_package": appworld.__version__,
            "appworld_module": str(Path(appworld.__file__).resolve()),
            "python": run("python", "--version"),
            "git_head": run("git", "rev-parse", "HEAD"),
            "git_describe": run("git", "describe", "--always", "--dirty"),
            "data_version_constant": DATA_VERSION,
            "db_version_constant": DB_VERSION,
            "compatible_db_versions": COMPATIBLE_DB_VERSIONS,
            "base_db_version_file": (ROOT / "data" / "base_dbs" / "version.txt").read_text().strip()
            if (ROOT / "data" / "base_dbs" / "version.txt").exists()
            else None,
        },
        "packages": package_versions,
        "base_db": {"directory": str(db_dir), "files": db_files},
        "official_data_source": {
            "version": "0.2.0",
            "bundle_url": "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.2.0.bundle",
            "bundle_bytes": 34908601,
            "downloaded_root": str(BASE / "root_official"),
            "note": "Official 0.2.0 data is kept read-only as a reference; dev tasks use root/data.",
        },
        "bundles": bundles,
        "generators": generators,
        "license": {
            "code": "Apache-2.0",
            "protected_bundle_terms": (
                "Protected bundles are Apache-2.0 with the additional requirement that "
                "public redistribution of the bundle or derivatives must remain encrypted."
            ),
            "source_files": [
                str(path.relative_to(REPO))
                for path in [REPO / "LICENSE", REPO / "generate/data/LICENSE"]
                if path.exists()
            ],
        },
        "warnings": [
            "Generated tasks are development-only and are not official AppWorld benchmark tasks.",
            "Official test_normal and test_challenge must remain frozen and must not be used here.",
            "Small-scale base DB is for infrastructure validation only; not a benchmark-equivalent DB.",
            "Zero-byte app DBs are incomplete generation attempts and must not be treated as valid.",
        ],
        "incomplete_db_files": [
            name for name, info in db_files.items() if info["bytes"] == 0
        ],
        "known_partial_apps": [],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    print(json.dumps({"versions": manifest["versions"], "db_files": len(db_files),
                      "generators": len(generators)}, indent=2))


if __name__ == "__main__":
    main()

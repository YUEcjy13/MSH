"""Run/round artifact layout for the full MSH framework.

Every full experiment gets an immutable run id and a manifest.  Smoke outputs
from the exploratory phase live under ``runs/reference_smoke_*`` and are never
read here.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from msh.config import RUNS_ROOT


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _code_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def config_hash(config: dict | str | None) -> str:
    raw = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str) if isinstance(config, dict) else str(config or "")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def new_run_id(tag: str, config: dict | str | None = None) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in tag)[:40]
    return f"{stamp}-{safe}-{config_hash(config)}"


@dataclass
class RoundRecord:
    index: int
    state: str = "created"  # created | running | accepted | rolled_back | failed
    started_at: str = ""
    finished_at: str = ""
    metrics: dict = field(default_factory=dict)
    notes: str = ""


@dataclass
class RunManifest:
    run_id: str
    description: str
    config_hash: str
    code_commit: str = "unknown"
    created_at: str = field(default_factory=_utcnow)
    status: str = "created"
    rounds: list[RoundRecord] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunManifest":
        d = dict(d)
        d["rounds"] = [RoundRecord(**r) for r in d.get("rounds", [])]
        return cls(**d)


class ArtifactStore:
    """Filesystem layout for one full run.

    ``runs/full/<run_id>/round_000/{state,profile,routing,eval,...}.json``
    """

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else RUNS_ROOT / "full"
        self.root.mkdir(parents=True, exist_ok=True)

    def create_run(self, description: str, config: dict | str | None = None, tag: str = "msh") -> RunManifest:
        run_id = new_run_id(tag, config)
        manifest = RunManifest(
            run_id=run_id,
            description=description,
            config_hash=config_hash(config),
            code_commit=_code_commit(),
            meta={"config": config if isinstance(config, dict) else config},
        )
        run_dir = self.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        self.write_json(run_id, "manifest.json", manifest.to_dict())
        return manifest

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def round_dir(self, run_id: str, index: int) -> Path:
        p = self.run_dir(run_id) / f"round_{index:03d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_json(self, run_id: str, relpath: str, obj) -> Path:
        path = self.run_dir(run_id) / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))
        os.replace(tmp, path)
        return path

    def read_json(self, run_id: str, relpath: str, default=None):
        path = self.run_dir(run_id) / relpath
        if not path.exists():
            return default
        return json.loads(path.read_text())

    def write_round_json(self, run_id: str, index: int, name: str, obj) -> Path:
        return self.write_json(run_id, f"round_{index:03d}/{name}", obj)

    def update_manifest(self, manifest: RunManifest) -> None:
        self.write_json(manifest.run_id, "manifest.json", manifest.to_dict())

    def add_round(self, manifest: RunManifest, index: int) -> RoundRecord:
        rec = next((r for r in manifest.rounds if r.index == index), None)
        if rec is None:
            rec = RoundRecord(index=index, started_at=_utcnow())
            manifest.rounds.append(rec)
            self.update_manifest(manifest)
        return rec

    def finish_round(self, manifest: RunManifest, index: int, state: str, metrics: dict | None = None) -> None:
        rec = self.add_round(manifest, index)
        rec.state = state
        rec.finished_at = _utcnow()
        if metrics:
            rec.metrics.update(metrics)
        self.update_manifest(manifest)

    def list_runs(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p / "manifest.json").exists())

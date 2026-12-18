"""Paths and credentials for the MSH project.

Credentials live in the project-level `.env` (chmod 600, git-ignored) and are
never logged.
"""

from __future__ import annotations

import os
from pathlib import Path

# AppWorld freezes time with freezegun, which introspects every loaded module.
# In the 0.2.0 environment we carry transformers/tokenizers without torch, and
# transformers' lazy getattr then raises NameError while freezegun scans it.
# Skip the ML libraries during freezegun's attribute scan; they are irrelevant
# to AppWorld's clock.
def _patch_freezegun_for_transformers() -> None:
    try:
        import freezegun.api as _freezegun_api
    except Exception:
        return
    if getattr(_freezegun_api, "_msh_transformers_patch", False):
        return
    _original = _freezegun_api._get_module_attributes

    def _safe_get_module_attributes(module):
        name = str(getattr(module, "__name__", ""))
        if name.startswith(("transformers", "huggingface_hub", "tokenizers", "torch")):
            return {}
        return _original(module)

    _freezegun_api._get_module_attributes = _safe_get_module_attributes
    _freezegun_api._msh_transformers_patch = True


_patch_freezegun_for_transformers()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RSI_ROOT = PROJECT_ROOT.parent.parent
DATA_ROOT = Path(os.environ.get("APPWORLD_ROOT", str(RSI_ROOT / "dataset" / "appworld")))
MODEL_ROOT = RSI_ROOT / "model"
RUNS_ROOT = PROJECT_ROOT / "runs"
PROMPTS_ROOT = PROJECT_ROOT / "prompts"
# All environments, caches and temporary files must stay inside the project
# directory (SCU cluster rule, document/progress.md §0.0).
ENV_ROOT = RSI_ROOT / "envs"
CACHE_ROOT = ENV_ROOT / "cache"
TMP_ROOT = RSI_ROOT / "tmp"

# The only proxy that currently reaches external services (see document/progress.md §M.8).
# Override with the shell variable MSH_PROXY on another machine (read at import, not from .env);
# MSH_PROXY="" connects directly.
EXTERNAL_PROXY = os.environ.get("MSH_PROXY", "http://agent.baidu.com:8891") or None

# Student / scorer backend. `api` keeps the old DeepSeek-API student for debugging;
# `vllm` uses the local OpenAI-compatible vLLM server. Read at import time, so set
# the shell variable before importing msh.
STUDENT_BACKEND = os.environ.get("MSH_STUDENT", "api").lower()
VLLM_BASE_URL = os.environ.get("MSH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_MODEL = os.environ.get("MSH_VLLM_MODEL", str(MODEL_ROOT / "Qwen3-4B-Instruct-2507"))
VLLM_MODEL_NAME = os.environ.get("MSH_VLLM_MODEL_NAME", "qwen3-4b-msh")
VLLM_API_KEY = os.environ.get("MSH_VLLM_API_KEY", "EMPTY")
VLLM_MAX_MODEL_LEN = int(os.environ.get("MSH_VLLM_MAX_MODEL_LEN", "40960"))
VLLM_TEMPERATURE = float(os.environ.get("MSH_VLLM_TEMPERATURE", "1.0"))


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from `.env` into os.environ without overriding existing values."""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def setup_appworld_root() -> None:
    """AppWorld reads APPWORLD_ROOT to locate data/ and experiments/."""
    os.environ.setdefault("APPWORLD_ROOT", str(DATA_ROOT))
    # AppWorld 默认把缓存写到 ~/.appworld；这里改到项目目录内的 envs/cache/ 下。
    cache = Path(os.environ.setdefault("APPWORLD_CACHE", str(CACHE_ROOT / "appworld")))
    cache.mkdir(parents=True, exist_ok=True)

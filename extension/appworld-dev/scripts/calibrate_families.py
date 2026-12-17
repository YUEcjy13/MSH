#!/usr/bin/env python3
"""Small-scale student/teacher calibration on the 9-family extension pilot.

This is deliberately a *calibration* harness, not the MSH training pipeline:
it runs the official-style simplified ReAct code loop, records TGC-style task
success, step count, stop reason and verifier tests, and writes one JSON file
per task.  It never touches official test lists.

Examples:
  APPWORLD_ROOT=$BASE/root PYTHONPATH=$BASE/repo/src:$BASE/repo \
    $BASE/env/bin/python $BASE/scripts/calibrate_families.py \
    --policy vllm --out runs/ext9_calib_student --max-steps 25

  ... --policy teacher --out runs/ext9_calib_teacher
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import requests
from jinja2 import Template

BASE = Path(os.environ.get("B_LINE_BASE", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("APPWORLD_ROOT", BASE / "root"))
REPO = BASE / "repo"
PROMPT = REPO / "experiments" / "prompts" / "react_code_agent" / "instructions.txt"
FAMILIES = [
    "9a1c4e2",
    "4c8e2a7",
    "e1a7c3d",
    "7b2d9f1",
    "5e3a9d2",
    "e2f4b8a",
    "m1c9d5e",
    "h1b6e2f",
    "h2d8a4c",
]
FULL_CODE = re.compile(r"```python\n(.*?)```", re.DOTALL)
PARTIAL_CODE = re.compile(r".*```python\n(.*)", re.DOTALL)


def task_ids() -> list[str]:
    manifest = json.loads((BASE / "manifests" / "b2_task_manifest.json").read_text())
    rows = {
        row["template_family"]: row["task_id"]
        for row in manifest["tasks"]
        if row.get("validation_passed") and row["task_id"].endswith("_1")
    }
    missing = [family for family in FAMILIES if family not in rows]
    if missing:
        raise SystemExit(f"missing task ids for families: {missing}")
    return [rows[family] for family in FAMILIES]


def text_to_messages(text: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    last = 0
    for match in re.finditer(r"(USER|ASSISTANT|SYSTEM):\n", text, flags=re.IGNORECASE):
        if messages:
            messages[-1]["content"] = text[last : match.span()[0]]
        last = match.span()[1]
        messages.append({"role": match.group(1).lower(), "content": ""})
    if not messages:
        raise ValueError("prompt has no role marker")
    messages[-1]["content"] = text[last:]
    return messages


def initial_messages(world: Any) -> list[dict[str, str]]:
    template = Template(PROMPT.read_text().lstrip())
    app_descriptions = json.dumps(
        [{"name": name, "description": desc} for name, desc in world.task.app_descriptions.items()],
        indent=1,
    )
    text = template.render(
        instruction=world.task.instruction,
        main_user=world.task.supervisor,
        app_descriptions=app_descriptions,
    )
    return text_to_messages(text + "\n\n")


def extract_code(text: str) -> tuple[str, str]:
    match = FULL_CODE.search(text)
    if match:
        return match.group(1).strip(), text[: match.end()]
    partial = PARTIAL_CODE.match(text)
    if partial:
        normalized = text if text.endswith("\n") else text + "\n"
        return partial.group(1).strip(), normalized + "```"
    return "", text


def chat_vllm(messages: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    base_url = os.environ.get("CALIB_VLLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    model = os.environ.get("CALIB_VLLM_MODEL", "qwen3-4b-msh")
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": 1.0,
            "stop": ["\nOutput:", "```\n"],
            "top_k": -1,
        },
        timeout=args.timeout,
    )
    response.raise_for_status()
    payload = response.json()
    message = payload["choices"][0]["message"]
    return {
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "usage": payload.get("usage", {}),
    }


def _dotenv() -> dict[str, str]:
    path = BASE.parents[1] / "project" / "msh" / ".env"
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def chat_teacher(messages: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    env = _dotenv()
    base_url = env.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
    model = env.get("TEACHER_MODEL", "ep-20261029211152-2mbnj")
    proxy = os.environ.get("MSH_PROXY", "http://172.31.46.19:8891") or None
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "thinking": {"type": env.get("TEACHER_THINKING", "enabled")},
        "reasoning_effort": env.get("TEACHER_REASONING_EFFORT", "low"),
    }
    last_error = None
    for attempt in range(8):
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {env['ARK_API_KEY']}",
                "Content-Type": "application/json",
            },
            json=body,
            proxies={"http": proxy, "https": proxy} if proxy else None,
            timeout=args.timeout,
        )
        if response.status_code == 429:
            last_error = response
            time.sleep(min(120, 15 * (attempt + 1)))
            continue
        response.raise_for_status()
        break
    else:
        assert last_error is not None
        last_error.raise_for_status()
    payload = response.json()
    message = payload["choices"][0]["message"]
    return {
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "usage": payload.get("usage", {}),
    }


def run_one(task_id: str, args: argparse.Namespace) -> dict[str, Any]:
    from appworld import AppWorld

    experiment = f"msh_calib_{args.run_name}_{task_id}"
    started = time.perf_counter()
    result: dict[str, Any] = {
        "task_id": task_id,
        "policy": args.policy,
        "model": args.model_name,
        "success": False,
        "steps": 0,
        "stop_reason": "error",
        "seed": args.seed,
    }
    try:
        with AppWorld(task_id=task_id, experiment_name=experiment, random_seed=args.seed) as world:
            messages = initial_messages(world)
            trace = []
            for step in range(args.max_steps):
                if world.task_completed():
                    break
                response = chat_vllm(messages, args) if args.policy == "vllm" else chat_teacher(messages, args)
                content = response["content"]
                code, normalized = extract_code(content)
                messages.append({"role": "assistant", "content": normalized + "\n\n"})
                output = world.execute(code) if code else "No code was provided. Write the next step as a ```python code block."
                messages.append(
                    {
                        "role": "user",
                        "content": "Output:\n```\n" + output + ("" if output.endswith("\n") else "\n") + "```\n\n",
                    }
                )
                result["steps"] = step + 1
                trace.append(
                    {
                        "step": step + 1,
                        "code": code[:2000],
                        "output": output[:1000],
                    }
                )
                if not code:
                    result["last_output"] = output[:1000]
            tracker = world.evaluate()
            result["success"] = bool(tracker.success)
            result["tests"] = tracker.to_dict(stats_only=True)
            result["stop_reason"] = "completed" if world.task_completed() else "max_steps"
            result["trace"] = trace
    except Exception as error:  # keep the batch useful; record the failure
        result["error"] = f"{type(error).__name__}: {error}"
    result["wall_seconds"] = round(time.perf_counter() - started, 1)
    result["instruction"] = result.get("instruction", "")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["vllm", "teacher"], default="vllm")
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    args.model_name = args.model_name or (
        os.environ.get("CALIB_VLLM_MODEL", "qwen3-4b-msh")
        if args.policy == "vllm"
        else os.environ.get("TEACHER_MODEL", "deepseek-teacher")
    )
    args.run_name = Path(args.out).name
    ids = [x for x in args.task_ids.split(",") if x] or task_ids()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for task_id in ids:
        path = out / f"{task_id}.json"
        if path.exists():
            print(json.dumps({"task_id": task_id, "skipped": "exists"}), flush=True)
            continue
        result = run_one(task_id, args)
        experiment = f"msh_calib_{args.run_name}_{task_id}"
        # Add the instruction from the task spec without exposing private data.
        specs = json.loads((ROOT / "data" / "tasks" / task_id / "specs.json").read_text())
        result["instruction"] = specs["instruction"]
        result["template_family"] = task_id.rsplit("_", 1)[0]
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("task_id", "template_family", "success", "steps", "stop_reason", "wall_seconds")}), flush=True)
        shutil.rmtree(ROOT / "experiments" / "outputs" / experiment, ignore_errors=True)


if __name__ == "__main__":
    main()

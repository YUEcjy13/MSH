import json

from scripts.compare_repairs import summarize


def _write(tmp_path, task, payload):
    (tmp_path / f"{task}.repair.json").write_text(json.dumps(payload))


def test_summarize_repair_arm(tmp_path):
    _write(tmp_path, "a_1", {
        "task_id": "a_1", "status": "repaired", "chosen_level": 4,
        "levels": [{"level": 4, "kappa": {"kappa": 10.0, "mean_tokens": 2.0}}],
        "cost": {"wall_seconds": 12.0, "teacher": {"completion_tokens": 100}},
        "verify": {"replay_success": True},
    })
    _write(tmp_path, "a_2", {
        "task_id": "a_2", "status": "multi_step", "chosen_level": None, "levels": [],
        "cost": {"wall_seconds": 8.0, "teacher": {"completion_tokens": 40}},
    })
    m = summarize(str(tmp_path))
    assert m["n"] == 2
    assert m["repaired"] == 1
    assert m["repair_rate"] == 0.5
    assert m["multi_step"] == 1
    assert m["mean_level"] == 4.0
    assert m["mean_kappa_per_token"] == 5.0
    assert m["teacher_tokens"] == 140
    assert m["verify_ok"] == 1

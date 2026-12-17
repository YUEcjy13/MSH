"""TGC / SGC aggregation on synthetic trajectories."""

from scripts.evaluate import _metrics


def test_tgc_and_sgc_group_by_scenario():
    split = ["a_1", "a_2", "b_1", "b_2", "c_1"]
    recs = {
        "a_1": {"success": True, "steps": [1, 2], "stop_reason": "completed"},
        "a_2": {"success": True, "steps": [1], "stop_reason": "completed"},
        "b_1": {"success": True, "steps": [1], "stop_reason": "completed"},
        "b_2": {"success": False, "steps": [1], "stop_reason": "max_steps"},
        # c_1 missing
    }
    m = _metrics(recs, split)
    assert m["n_tasks"] == 5
    assert m["n_scenarios"] == 3
    assert m["tgc"] == 3 / 5
    # a is complete, b is not, c is missing -> only a counts
    assert m["sgc"] == 1 / 3
    assert m["n_loaded"] == 4
    assert m["loaded_task_ids"] == ["a_1", "a_2", "b_1", "b_2"]
    # c_1 was never run: it must not be counted as an evaluated scenario.
    assert m["n_scenarios_evaluated"] == 2
    assert m["sgc_evaluated"] == 1 / 2

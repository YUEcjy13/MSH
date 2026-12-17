from scripts.rollout import select_ids


def test_first_n_default():
    ids = ["a_1", "a_2", "a_3", "b_1", "b_2"]
    assert select_ids(ids, 4) == ["a_1", "a_2", "a_3", "b_1"]


def test_per_scenario_spreads_across_scenarios():
    ids = ["a_1", "a_2", "a_3", "b_1", "b_2", "b_3", "c_1", "c_2", "c_3"]
    assert select_ids(ids, 3, per_scenario=1) == ["a_1", "b_1", "c_1"]
    assert select_ids(ids, 4, per_scenario=2) == ["a_1", "a_2", "b_1", "b_2"]


def test_per_scenario_caps_at_available():
    ids = ["a_1", "b_1", "b_2"]
    assert select_ids(ids, 10, per_scenario=2) == ["a_1", "b_1", "b_2"]


def test_rotate_tasks_spreads_task_indices():
    ids = ["a_1", "a_2", "a_3", "b_1", "b_2", "b_3", "c_1", "c_2", "c_3", "d_1", "d_2", "d_3"]
    got = select_ids(ids, 4, per_scenario=1, rotate_tasks=True)
    assert got == ["a_1", "b_2", "c_3", "d_1"]

#!/usr/bin/env python3
"""Negative/alternative checks for the Todoist overdue rollover family."""

from __future__ import annotations

from appworld.task import Task
from appworld.common.datetime import DateTime

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="t1a4c7e_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_task_ids)
    expected_date = DateTime.from_date_string(public.today)

    def update(models, ids, due_date, priority="high"):
        for task_id in ids:
            todoist_task = models.todoist.Task.by_id(task_id)
            todoist_task.due_date = due_date
            todoist_task.priority = priority
            todoist_task.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        update(models, target_ids[:1], expected_date)

    def wrong_date(models, main_user, private_data, public_data):
        update(models, target_ids, DateTime.from_date_string("2000-01-01"))

    def extra_task(models, main_user, private_data, public_data):
        update(models, target_ids, expected_date)
        decoy = next(task for task in models.todoist.Task.all() if task.id not in set(target_ids))
        decoy.title = decoy.title + " [wrong]"
        decoy.save()

    def extra_field(models, main_user, private_data, public_data):
        update(models, target_ids, expected_date)
        decoy = models.todoist.Task.by_id(target_ids[0])
        decoy.description = "unexpected"
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        update(models, list(reversed(target_ids)), expected_date)
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_date": wrong_date,
        "extra_task": extra_task,
        "extra_field": extra_field,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL TODOIST-OVERDUE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

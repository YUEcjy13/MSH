#!/usr/bin/env python3
"""Negative/alternative checks for multi-project Todoist overdue triage."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="t3e8b5a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_task_ids)

    def update_priority(models, ids, priority="high"):
        for task_id in ids:
            todoist_task = models.todoist.Task.by_id(task_id)
            todoist_task.priority = priority
            todoist_task.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        update_priority(models, target_ids[:1])

    def wrong_priority(models, main_user, private_data, public_data):
        update_priority(models, target_ids, "low")

    def extra_future(models, main_user, private_data, public_data):
        update_priority(models, target_ids)
        decoy = next(task for task in models.todoist.Task.all() if task.id not in set(target_ids))
        decoy.priority = "high"
        decoy.save()

    def change_due(models, main_user, private_data, public_data):
        update_priority(models, target_ids)
        decoy = models.todoist.Task.by_id(target_ids[0])
        decoy.due_date = None
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        update_priority(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_priority": wrong_priority,
        "extra_future": extra_future,
        "change_due": change_due,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL MULTIPROJECT-TRIAGE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

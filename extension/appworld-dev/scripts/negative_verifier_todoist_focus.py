#!/usr/bin/env python3
"""Negative and alternative checks for the conditional Todoist label family."""

from __future__ import annotations

from appworld.apps.lib.models.db import CachedDBHandler, get_db_home_path
from appworld.collections.models import ModelCollection, ModelCollectionPair
from appworld.evaluator import TestTracker
from appworld.task import Task


def run_case(task: Task, case_name: str, mutate) -> tuple[bool, list[str]]:
    start = task.model_collection
    end_path = get_db_home_path(
        storage_type="memory", type="task_output", task_id=f"{task.id}_{case_name}"
    )
    end = ModelCollection.load(
        to_db_home_path=end_path,
        from_db_home_path=start.from_db_home_path,
        load_apps=task.allowed_apps,
    )
    main_user = start.admin.MainUser.find_one(**task.supervisor)
    assert main_user is not None
    mutate(end, main_user, task.ground_truth.private_data, task.ground_truth.public_data)
    pair = ModelCollectionPair(
        start_db_home_path=start.from_db_home_path,
        start_model_collection=start,
        end_db_home_path=end_path,
        end_model_collection=end,
    )
    tracker = TestTracker(
        test_data=task.ground_truth.test_data,
        difficulty=task.ground_truth.metadata["difficulty"],
        suppress_errors=True,
    )
    task.ground_truth.evaluation_module().evaluate(
        test=tracker,
        public_data=task.ground_truth.public_data,
        private_data=task.ground_truth.private_data,
        main_user=main_user,
        models=pair,
        ground_truth_answer=task.ground_truth.answer,
    )
    failed = [failure["requirement"] for failure in tracker.failures]
    CachedDBHandler.reset()
    return tracker.success, failed


def main() -> None:
    task = Task.load(task_id="m1c9d5e_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_task_ids)

    def create_label(models, main_user, name):
        todoist_user = models.todoist.User.find_from(main_user)
        label = models.todoist.Label.create_save(user_id=todoist_user.id, name=name)
        return label

    def add_links(models, task_ids, label_id):
        for task_id in task_ids:
            models.todoist.TaskLabelLink.create_save(task_id=task_id, label_id=label_id)

    def set_high(models, task_ids):
        for task_id in task_ids:
            todoist_task = models.todoist.Task.by_id(task_id)
            todoist_task.priority = "high"
            todoist_task.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial_targets(models, main_user, private_data, public_data):
        label = create_label(models, main_user, public_data.new_label)
        add_links(models, target_ids[:1], label.id)
        set_high(models, target_ids[:1])

    def wrong_label(models, main_user, private_data, public_data):
        label = create_label(models, main_user, "wrong-label")
        add_links(models, target_ids, label.id)
        set_high(models, target_ids)

    def missing_priority(models, main_user, private_data, public_data):
        label = create_label(models, main_user, public_data.new_label)
        add_links(models, target_ids, label.id)

    def extra_decoy(models, main_user, private_data, public_data):
        label = create_label(models, main_user, public_data.new_label)
        add_links(models, target_ids, label.id)
        set_high(models, target_ids)
        decoy = next(
            task for task in models.todoist.Task.all() if task.id not in set(target_ids)
        )
        decoy.priority = "low" if decoy.priority != "low" else "medium"
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        label = create_label(models, main_user, public_data.new_label)
        add_links(models, list(reversed(target_ids)), label.id)
        set_high(models, list(reversed(target_ids)))
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "partial_targets": partial_targets,
        "wrong_label": wrong_label,
        "missing_priority": missing_priority,
        "extra_decoy": extra_decoy,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL TODOIST-FOCUS NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

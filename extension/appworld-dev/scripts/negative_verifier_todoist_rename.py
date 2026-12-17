#!/usr/bin/env python3
"""Negative and alternative checks for the Todoist section-rename family."""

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
    task = Task.load(task_id="e1a7c3d_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_task_ids)
    target_titles = list(private.target_titles)

    def update_titles(models, ids, titles):
        for task_id, title in zip(ids, titles, strict=True):
            todoist_task = models.todoist.Task.by_id(task_id)
            todoist_task.title = title
            todoist_task.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial_targets(models, main_user, private_data, public_data):
        update_titles(models, target_ids[:1], target_titles[:1])

    def wrong_suffix(models, main_user, private_data, public_data):
        update_titles(models, target_ids, [title + " [wrong]" for title in target_titles])

    def extra_decoy(models, main_user, private_data, public_data):
        update_titles(models, target_ids, target_titles)
        decoy = next(task for task in models.todoist.Task.all() if task.id not in set(target_ids))
        decoy.title = decoy.title + " [decoy]"
        decoy.save()

    def extra_field(models, main_user, private_data, public_data):
        update_titles(models, target_ids, target_titles)
        todoist_task = models.todoist.Task.by_id(target_ids[0])
        todoist_task.description = "unexpected edit"
        todoist_task.save()

    def alternative_valid(models, main_user, private_data, public_data):
        update_titles(models, list(reversed(target_ids)), list(reversed(target_titles)))
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "partial_targets": partial_targets,
        "wrong_suffix": wrong_suffix,
        "extra_decoy": extra_decoy,
        "extra_field": extra_field,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL TODOIST-RENAME NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

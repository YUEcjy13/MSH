#!/usr/bin/env python3
"""Negative and alternative checks for the Todoist-to-Simple-Note checklist family."""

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
    task = Task.load(task_id="h1b6e2f_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_task_ids)

    def create_note(models, main_user, content):
        simple_note_user = models.simple_note.User.find_from(main_user)
        models.simple_note.Note.create_save(
            user_id=simple_note_user.id,
            title=public.note_title,
            content=content,
            tags=[],
            pinned=False,
        )

    def complete_tasks(models, task_ids):
        for task_id in task_ids:
            todoist_task = models.todoist.Task.by_id(task_id)
            todoist_task.is_completed = True
            todoist_task.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def missing_note(models, main_user, private_data, public_data):
        complete_tasks(models, target_ids)

    def wrong_content(models, main_user, private_data, public_data):
        create_note(models, main_user, "wrong content")
        complete_tasks(models, target_ids)

    def missing_completion(models, main_user, private_data, public_data):
        create_note(models, main_user, private.expected_content)

    def extra_task(models, main_user, private_data, public_data):
        create_note(models, main_user, private.expected_content)
        complete_tasks(models, target_ids)
        decoy = next(
            task for task in models.todoist.Task.all() if task.id not in set(target_ids)
        )
        decoy.is_completed = not bool(decoy.is_completed)
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        create_note(models, main_user, private.expected_content)
        complete_tasks(models, list(reversed(target_ids)))
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "missing_note": missing_note,
        "wrong_content": wrong_content,
        "missing_completion": missing_completion,
        "extra_task": extra_task,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL TODOIST-EXPORT NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

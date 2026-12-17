#!/usr/bin/env python3
"""Negative and alternative checks for the multi-stage note archive family."""

from __future__ import annotations

from appworld.apps.lib.models.db import CachedDBHandler, get_db_home_path
from appworld.collections.models import ModelCollection, ModelCollectionPair
from appworld.common.datetime import DateTime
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
    task = Task.load(task_id="5e3a9d2_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_note_ids)
    expected = list(private.expected_contents)

    def update_targets(models, contents):
        for note_id, content in zip(target_ids, contents, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.content = content
            note.updated_at = DateTime.now()
            note.save()

    def create_index(models, main_user, content):
        sn_user = models.simple_note.User.find_from(main_user)
        models.simple_note.Note.create_save(
            user_id=sn_user.id,
            title=public.archive_title,
            content=content,
            tags=[],
            pinned=False,
        )

    def no_op(models, main_user, private_data, public_data):
        return None

    def missing_index(models, main_user, private_data, public_data):
        update_targets(models, expected)

    def wrong_index_content(models, main_user, private_data, public_data):
        update_targets(models, expected)
        create_index(models, main_user, "wrong index")

    def missing_target_update(models, main_user, private_data, public_data):
        create_index(models, main_user, private_data.archive_content)

    def wrong_archived_line(models, main_user, private_data, public_data):
        update_targets(models, [content + " [wrong]" for content in expected])
        create_index(models, main_user, private_data.archive_content)

    def extra_note_edit(models, main_user, private_data, public_data):
        update_targets(models, expected)
        create_index(models, main_user, private_data.archive_content)
        sn_user = models.simple_note.User.find_from(main_user)
        decoy = [note for note in sn_user.notes if note.id not in set(target_ids)][0]
        decoy.pinned = not bool(decoy.pinned)
        decoy.updated_at = DateTime.now()
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        for note_id, content in reversed(list(zip(target_ids, expected, strict=True))):
            note = models.simple_note.Note.by_id(note_id)
            note.content = content
            note.updated_at = DateTime.now()
            note.save()
        create_index(models, main_user, private_data.archive_content)
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "missing_index": missing_index,
        "wrong_index_content": wrong_index_content,
        "missing_target_update": missing_target_update,
        "wrong_archived_line": wrong_archived_line,
        "extra_note_edit": extra_note_edit,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL NOTE-ARCHIVE NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

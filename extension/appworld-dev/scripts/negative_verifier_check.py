#!/usr/bin/env python3
"""Exercise B2 negative cases against a generated development task.

The check mutates a copy of the task's start state directly (no LLM, no API
rollout) and runs the generated verifier.  A correct verifier must reject
every intentionally bad end state below.
"""

from __future__ import annotations

import copy
import sys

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
    mutate(end, main_user, task.ground_truth.private_data)
    models = ModelCollectionPair(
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
        models=models,
        ground_truth_answer=task.ground_truth.answer,
    )
    failed = [failure["requirement"] for failure in tracker.failures]
    CachedDBHandler.reset()
    return tracker.success, failed


def main() -> None:
    task_id = sys.argv[1] if len(sys.argv) > 1 else "9a1c4e2_1"
    task = Task.load(task_id=task_id, storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_note_ids)
    target_tags = copy.deepcopy(private.target_tags)

    def simple_note_user(models, main_user):
        return models.simple_note.User.find_from(main_user)

    def no_op(models, main_user, private_data):
        return None

    def wrong_target_only(models, main_user, private_data):
        user = simple_note_user(models, main_user)
        notes = [note for note in user.notes if note.id not in set(target_ids)]
        notes[0].pinned = not bool(notes[0].pinned)
        notes[0].save()

    def partial_targets(models, main_user, private_data):
        user = simple_note_user(models, main_user)
        note = models.simple_note.Note.by_id(target_ids[0])
        note.tags = target_tags[0]
        note.pinned = False
        note.save()

    def wrong_tag_value(models, main_user, private_data):
        for note_id, tags in zip(target_ids, target_tags, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.tags = tags[:-1] + ["wrong-tag"]
            note.pinned = False
            note.save()

    def wrong_pinned(models, main_user, private_data):
        for note_id, tags in zip(target_ids, target_tags, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.tags = tags
            note.pinned = True
            note.save()

    def extra_target_edit(models, main_user, private_data):
        for note_id, tags in zip(target_ids, target_tags, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.tags = tags
            note.pinned = False
            note.save()
        user = simple_note_user(models, main_user)
        decoy = [note for note in user.notes if note.id not in set(target_ids)][0]
        decoy.pinned = not bool(decoy.pinned)
        decoy.save()

    def alternative_valid(models, main_user, private_data):
        for note_id, tags in zip(target_ids, target_tags, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.tags = [tags[-1], *tags[:-1]]
            note.pinned = False
            note.save()
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "wrong_target_only": wrong_target_only,
        "partial_targets": partial_targets,
        "wrong_tag_value": wrong_tag_value,
        "wrong_pinned": wrong_pinned,
        "extra_target_edit": extra_target_edit,
    }
    results = {}
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        results[name] = {"success": success, "failed_requirements": failed}
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected an order-only alternative solution")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Negative and alternative-solution checks for the conditional quote family."""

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
    mutate(end, main_user, task.ground_truth.private_data)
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
    task = Task.load(task_id="4c8e2a7_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_note_ids)
    target_tags = [list(tags) for tags in private.target_tags]

    def update_targets(models, ids, tags, pinned=False):
        for note_id, note_tags in zip(ids, tags, strict=True):
            note = models.simple_note.Note.by_id(note_id)
            note.tags = note_tags
            note.pinned = pinned
            note.updated_at = DateTime.now()
            note.save()

    def no_op(models, main_user, private_data):
        return None

    def partial_targets(models, main_user, private_data):
        update_targets(models, target_ids[:1], target_tags[:1])

    def wrong_tag_value(models, main_user, private_data):
        bad_tags = [[tag.replace("quotes-archived", "wrong-tag").replace("quotes-archive", "wrong-tag") for tag in tags] for tags in target_tags]
        update_targets(models, target_ids, bad_tags)

    def still_pinned(models, main_user, private_data):
        update_targets(models, target_ids, target_tags, pinned=True)

    def edit_unpinned_decoy(models, main_user, private_data):
        update_targets(models, target_ids, target_tags)
        sn_user = models.simple_note.User.find_from(main_user)
        decoy = [
            note
            for note in sn_user.notes
            if note.id not in set(target_ids) and "quotes" in {tag.lower() for tag in (note.tags or [])}
        ][0]
        decoy.pinned = not bool(decoy.pinned)
        decoy.updated_at = DateTime.now()
        decoy.save()

    def extra_note_edit(models, main_user, private_data):
        update_targets(models, target_ids, target_tags)
        sn_user = models.simple_note.User.find_from(main_user)
        decoy = [note for note in sn_user.notes if note.id not in set(target_ids)][0]
        decoy.pinned = not bool(decoy.pinned)
        decoy.updated_at = DateTime.now()
        decoy.save()

    def alternative_valid(models, main_user, private_data):
        update_targets(models, list(reversed(target_ids)), list(reversed(target_tags)))
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "partial_targets": partial_targets,
        "wrong_tag_value": wrong_tag_value,
        "still_pinned": still_pinned,
        "edit_unpinned_decoy": edit_unpinned_decoy,
        "extra_note_edit": extra_note_edit,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL QUOTE-ARCHIVE NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

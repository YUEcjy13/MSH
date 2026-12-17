#!/usr/bin/env python3
"""Negative and alternative-solution checks for the cross-app B2 task."""

from __future__ import annotations

from appworld.apps.lib.models.db import CachedDBHandler, get_db_home_path
from appworld.common.datetime import DateTime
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
    task = Task.load(task_id="7b2d9f1_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_note_ids)
    target_tags = [list(tags) for tags in private.target_tags]
    paths = list(private.backup_file_paths)
    contents = list(private.backup_contents)

    def file_system_user(models, main_user):
        return models.file_system.User.find_from(main_user)

    def create_backups(models, main_user, selected_paths, selected_contents, names):
        user = file_system_user(models, main_user)
        home = user.home_directory_path
        backup_directory = home + "note_backups/"
        models.file_system.Directory.create_save(path=backup_directory, user_id=user.id)
        for tilde_path, content, name in zip(selected_paths, selected_contents, names, strict=True):
            absolute_path = tilde_path.replace("~/", home)
            models.file_system.File.create_save(
                path=absolute_path, user_id=user.id, content=content
            )

    def unpin_targets(models, main_user):
        for note_id in target_ids:
            note = models.simple_note.Note.by_id(note_id)
            note.pinned = False
            note.updated_at = DateTime.now()
            note.save()

    def no_op(models, main_user, private_data):
        return None

    def missing_file(models, main_user, private_data):
        create_backups(models, main_user, paths[:-1], contents[:-1], paths[:-1])
        unpin_targets(models, main_user)

    def wrong_content(models, main_user, private_data):
        bad_contents = [*contents[:-1], contents[-1] + "\nCORRUPTED"]
        create_backups(models, main_user, paths, bad_contents, paths)
        unpin_targets(models, main_user)

    def extra_file(models, main_user, private_data):
        create_backups(models, main_user, paths, contents, paths)
        user = file_system_user(models, main_user)
        home = user.home_directory_path
        models.file_system.File.create_save(
            path=home + private.backup_file_paths[0].removeprefix("~/").rsplit("/", 1)[0] + "/extra.txt", user_id=user.id, content="extra"
        )
        unpin_targets(models, main_user)

    def missing_unpin(models, main_user, private_data):
        create_backups(models, main_user, paths, contents, paths)

    def extra_note_edit(models, main_user, private_data):
        create_backups(models, main_user, paths, contents, paths)
        unpin_targets(models, main_user)
        sn_user = models.simple_note.User.find_from(main_user)
        decoy = [note for note in sn_user.notes if note.id not in set(target_ids)][0]
        decoy.pinned = not bool(decoy.pinned)
        decoy.save()

    def alternative_valid(models, main_user, private_data):
        create_backups(
            models,
            main_user,
            list(reversed(paths)),
            [content + "\n" for content in reversed(contents)],
            list(reversed(paths)),
        )
        unpin_targets(models, main_user)
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "missing_file": missing_file,
        "wrong_content": wrong_content,
        "extra_file": extra_file,
        "missing_unpin": missing_unpin,
        "extra_note_edit": extra_note_edit,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL CROSS-APP NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(
        f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}"
    )
    if not success:
        raise SystemExit("FALSE REJECT: cross-app verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

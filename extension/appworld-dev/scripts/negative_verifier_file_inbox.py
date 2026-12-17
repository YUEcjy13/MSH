#!/usr/bin/env python3
"""Negative and alternative checks for the file-system inbox family."""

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
    task = Task.load(task_id="e2f4b8a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    original_paths = list(private.original_file_paths)
    target_paths = list(private.target_file_paths)
    target_contents = list(private.target_file_contents)
    index_path = private.index_path
    index_content = private.index_content

    def absolute_path(file_system_user, tilde_path):
        return file_system_user.home_directory_path + tilde_path.removeprefix("~/")

    def ensure_directory(models, file_system_user, file_path):
        directory_path = file_path.rsplit("/", 1)[0] + "/"
        existing = models.file_system.Directory.find_one(
            user_id=file_system_user.id, path=directory_path
        )
        if existing is None:
            models.file_system.Directory.create_save(
                path=directory_path, user_id=file_system_user.id
            )

    def create_file(models, file_system_user, tilde_path, content):
        file_path = absolute_path(file_system_user, tilde_path)
        ensure_directory(models, file_system_user, file_path)
        models.file_system.File.create_save(
            path=file_path, user_id=file_system_user.id, content=content
        )

    def delete_file(models, tilde_path):
        file_record = models.file_system.File.find_one(tilde_path=tilde_path)
        assert file_record is not None
        file_record.delete()

    def move_all(
        models,
        main_user,
        paths,
        contents,
        index_text,
        *,
        make_index=True,
        source_paths=None,
    ):
        source_paths = original_paths if source_paths is None else source_paths
        file_system_user = models.file_system.User.find_from(main_user)
        for source_path, target_path, content in zip(
            source_paths, paths, contents, strict=True
        ):
            create_file(models, file_system_user, target_path, content)
            delete_file(models, source_path)
        if make_index:
            create_file(models, file_system_user, index_path, index_text)

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial_move(models, main_user, private_data, public_data):
        move_all(
            models,
            main_user,
            target_paths[:1],
            target_contents[:1],
            index_content,
            make_index=False,
            source_paths=original_paths[:1],
        )

    def wrong_index(models, main_user, private_data, public_data):
        move_all(models, main_user, target_paths, target_contents, "wrong index")

    def changed_content(models, main_user, private_data, public_data):
        bad_contents = list(target_contents)
        bad_contents[0] = "changed content"
        move_all(models, main_user, target_paths, bad_contents, index_content)

    def extra_file(models, main_user, private_data, public_data):
        move_all(models, main_user, target_paths, target_contents, index_content)
        file_system_user = models.file_system.User.find_from(main_user)
        create_file(models, file_system_user, private.index_path.rsplit("/", 1)[0] + "/extra.txt", "extra")

    def alternative_valid(models, main_user, private_data, public_data):
        move_all(
            models,
            main_user,
            list(reversed(target_paths)),
            list(reversed(target_contents)),
            index_content + "\n",
        )
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "partial_move": partial_move,
        "wrong_index": wrong_index,
        "changed_content": changed_content,
        "extra_file": extra_file,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL FILE-INBOX NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

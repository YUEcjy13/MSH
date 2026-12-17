#!/usr/bin/env python3
"""Negative/alternative checks for the dated file archive family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="f3b7d2a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data

    def abs_path(fs_user, tilde_path):
        return fs_user.home_directory_path + tilde_path.removeprefix("~/")

    def ensure_dir(models, fs_user, file_path):
        directory = file_path.rsplit("/", 1)[0] + "/"
        if models.file_system.Directory.find_one(user_id=fs_user.id, path=directory) is None:
            models.file_system.Directory.create_save(path=directory, user_id=fs_user.id)

    def create(models, fs_user, tilde_path, content):
        path = abs_path(fs_user, tilde_path)
        ensure_dir(models, fs_user, path)
        models.file_system.File.create_save(path=path, user_id=fs_user.id, content=content)

    def delete(models, tilde_path):
        rec = models.file_system.File.find_one(tilde_path=tilde_path)
        assert rec is not None
        rec.delete()

    def move_all(models, main_user, targets, contents, index, make_index=True, sources=None):
        fs_user = models.file_system.User.find_from(main_user)
        sources = private.original_paths if sources is None else sources
        for source, target, content in zip(sources, targets, contents, strict=True):
            create(models, fs_user, target, content)
            delete(models, source)
        if make_index:
            create(models, fs_user, private.index_path, index)

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        move_all(
            models,
            main_user,
            private.target_paths[:1],
            private.target_contents[:1],
            private.index_content,
            False,
            sources=private.original_paths[:1],
        )

    def wrong_index(models, main_user, private_data, public_data):
        move_all(models, main_user, private.target_paths, private.target_contents, "wrong")

    def changed_content(models, main_user, private_data, public_data):
        contents = list(private.target_contents)
        contents[0] = "changed"
        move_all(models, main_user, private.target_paths, contents, private.index_content)

    def extra_file(models, main_user, private_data, public_data):
        move_all(models, main_user, private.target_paths, private.target_contents, private.index_content)
        fs_user = models.file_system.User.find_from(main_user)
        create(models, fs_user, f"{public_data.log_directory}extra.txt", "extra")

    def alternative_valid(models, main_user, private_data, public_data):
        move_all(
            models, main_user,
            list(reversed(private.target_paths)),
            list(reversed(private.target_contents)),
            private.index_content,
        )
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_index": wrong_index,
        "changed_content": changed_content,
        "extra_file": extra_file,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL FILE-DATED NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

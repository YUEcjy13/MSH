#!/usr/bin/env python3
"""Negative/alternative checks for the file CSV split family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="f5c8a3d_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data

    def create(models, fs_user, tilde_path, content):
        path = fs_user.home_directory_path + tilde_path.removeprefix("~/")
        directory = path.rsplit("/", 1)[0] + "/"
        if models.file_system.Directory.find_one(user_id=fs_user.id, path=directory) is None:
            models.file_system.Directory.create_save(path=directory, user_id=fs_user.id)
        models.file_system.File.create_save(path=path, user_id=fs_user.id, content=content)

    def finish(models, main_user, targets, contents, totals):
        fs_user = models.file_system.User.find_from(main_user)
        for target, content in zip(targets, contents, strict=True):
            create(models, fs_user, target, content)
        create(models, fs_user, private.totals_path, totals)

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        finish(
            models, main_user,
            private.target_paths[:1], private.target_contents[:1],
            private.totals_content,
        )

    def wrong_total(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_paths, private.target_contents, "wrong")

    def changed_source(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_paths, private.target_contents, private.totals_content)
        source = models.file_system.File.find_one(tilde_path=private.source_path)
        source.content += "\nNorth,Widget,99"
        source.save()

    def extra_file(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_paths, private.target_contents, private.totals_content)
        fs_user = models.file_system.User.find_from(main_user)
        create(models, fs_user, private.source_path.rsplit("/", 1)[0] + "/extra.csv", "extra")

    def alternative_valid(models, main_user, private_data, public_data):
        finish(
            models, main_user,
            list(reversed(private.target_paths)),
            [content + "\n" for content in reversed(private.target_contents)],
            private.totals_content + "\n",
        )
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_total": wrong_total,
        "changed_source": changed_source,
        "extra_file": extra_file,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL FILE-CSV NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

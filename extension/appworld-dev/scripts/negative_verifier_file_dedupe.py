#!/usr/bin/env python3
"""Negative/alternative checks for the duplicate-file cleanup family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="f4a7c2d_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data

    def delete(models, tilde_path):
        record = models.file_system.File.find_one(tilde_path=tilde_path)
        assert record is not None
        record.delete()

    def create_report(models, main_user, content):
        fs_user = models.file_system.User.find_from(main_user)
        path = fs_user.home_directory_path + private.report_path.removeprefix("~/")
        models.file_system.File.create_save(
            path=path, user_id=fs_user.id, content=content
        )

    def finish(models, main_user, removed, report):
        for path in removed:
            delete(models, path)
        create_report(models, main_user, report)

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        finish(models, main_user, private.removed_paths[:1], private.report_content)

    def wrong_keep(models, main_user, private_data, public_data):
        finish(
            models,
            main_user,
            [private.kept_paths[0], private.removed_paths[0]],
            private.report_content,
        )

    def extra_delete(models, main_user, private_data, public_data):
        finish(models, main_user, private.removed_paths, private.report_content)
        delete(models, private.unique_path)

    def wrong_report(models, main_user, private_data, public_data):
        finish(models, main_user, private.removed_paths, "wrong report")

    def alternative_valid(models, main_user, private_data, public_data):
        finish(
            models,
            main_user,
            list(reversed(private.removed_paths)),
            private.report_content + "\n",
        )
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_keep": wrong_keep,
        "extra_delete": extra_delete,
        "wrong_report": wrong_report,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL FILE-DEDUPE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

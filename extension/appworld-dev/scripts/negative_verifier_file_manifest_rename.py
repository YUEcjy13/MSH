#!/usr/bin/env python3
"""Negative/alternative checks for the manifest rename family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="f6d9b4e_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data

    def rename(models, source, target, content):
        fs_user = models.file_system.User.find_from(models.admin.MainUser.find_one(id=1)) if False else None
        # Paths are already absolute in the task model; use existing files and
        # create destination records directly through the file model.
        source_record = models.file_system.File.find_one(tilde_path=source)
        assert source_record is not None
        fs_user = source_record.user
        path = fs_user.home_directory_path + target.removeprefix("~/")
        models.file_system.File.create_save(path=path, user_id=fs_user.id, content=content)
        source_record.delete()

    def finish(models, main_user, reverse=False):
        pairs = list(zip(
            private.source_paths, private.target_paths, private.target_contents, strict=True
        ))
        if reverse:
            pairs = list(reversed(pairs))
        for source, target, content in pairs:
            rename(models, source, target, content)

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        rename(models, private.source_paths[0], private.target_paths[0], private.target_contents[0])

    def wrong_target(models, main_user, private_data, public_data):
        finish(models, main_user)
        source = models.file_system.File.find_one(tilde_path=private.decoy_path)
        source.delete()
        fs_user = models.file_system.User.find_from(main_user)
        path = fs_user.home_directory_path + public_data.directory.removeprefix("~/") + "wrong.txt"
        models.file_system.File.create_save(path=path, user_id=fs_user.id, content="wrong")

    def rename_decoy(models, main_user, private_data, public_data):
        finish(models, main_user)
        source = models.file_system.File.find_one(tilde_path=private.decoy_path)
        assert source is not None
        fs_user = source.user
        path = fs_user.home_directory_path + public_data.directory.removeprefix("~/") + "keep_me_renamed.txt"
        models.file_system.File.create_save(path=path, user_id=fs_user.id, content=private.decoy_content)
        source.delete()

    def change_manifest(models, main_user, private_data, public_data):
        finish(models, main_user)
        manifest = models.file_system.File.find_one(tilde_path=private.manifest_path)
        manifest.content = "changed"
        manifest.save()

    def alternative_valid(models, main_user, private_data, public_data):
        finish(models, main_user, reverse=True)
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_target": wrong_target,
        "rename_decoy": rename_decoy,
        "change_manifest": change_manifest,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL MANIFEST-RENAME NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

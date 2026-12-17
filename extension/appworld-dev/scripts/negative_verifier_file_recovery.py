#!/usr/bin/env python3
"""Negative/alternative checks for the interrupted file archive family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="f8c2e5b_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data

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

    def finish(models, main_user, contents, manifest, remove_staging=True, reverse=False):
        fs_user = models.file_system.User.find_from(main_user)
        items = list(zip(private.original_paths, private.target_paths, contents, strict=True))
        if reverse:
            items = list(reversed(items))
        for source, target, content in items:
            create(models, fs_user, target, content)
            delete(models, source)
        create(models, fs_user, private.manifest_path, manifest)
        if remove_staging:
            delete(models, public.staging_directory + "draft.txt")
            staging = models.file_system.Directory.find_one(
                tilde_path=public.staging_directory
            )
            assert staging is not None
            staging.delete()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        fs_user = models.file_system.User.find_from(main_user)
        create(models, fs_user, private.target_paths[0], private.target_contents[0])
        delete(models, private.original_paths[0])

    def wrong_manifest(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_contents, "wrong", remove_staging=False)

    def staging_remains(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_contents, private.manifest_content, remove_staging=False)

    def extra_file(models, main_user, private_data, public_data):
        finish(models, main_user, private.target_contents, private.manifest_content)
        fs_user = models.file_system.User.find_from(main_user)
        create(models, fs_user, public_data.archive_directory + "extra.txt", "extra")

    def alternative_valid(models, main_user, private_data, public_data):
        finish(
            models,
            main_user,
            private.target_contents,
            private.manifest_content,
            reverse=True,
        )
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_manifest": wrong_manifest,
        "staging_remains": staging_remains,
        "extra_file": extra_file,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL FILE-RECOVERY NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Negative/alternative checks for labeled Todoist task comments."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="t4f9c6b_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    target_ids = list(private.target_task_ids)

    def comment(models, main_user, ids, content=None):
        todoist_user = models.todoist.User.find_from(main_user)
        for task_id in ids:
            models.todoist.TaskComment.create_save(
                task_id=task_id,
                user_id=todoist_user.id,
                content=content or public.comment_text,
            )

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        comment(models, main_user, target_ids[:1])

    def wrong_content(models, main_user, private_data, public_data):
        comment(models, main_user, target_ids, "wrong")

    def extra_comment(models, main_user, private_data, public_data):
        comment(models, main_user, target_ids)
        decoy = next(task for task in models.todoist.Task.all() if task.id not in set(target_ids))
        comment(models, main_user, [decoy.id])

    def edit_task(models, main_user, private_data, public_data):
        comment(models, main_user, target_ids)
        decoy = models.todoist.Task.by_id(target_ids[0])
        decoy.priority = "high"
        decoy.save()

    def alternative_valid(models, main_user, private_data, public_data):
        comment(models, main_user, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_content": wrong_content,
        "extra_comment": extra_comment,
        "edit_task": edit_task,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL TODOIST-COMMENT NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

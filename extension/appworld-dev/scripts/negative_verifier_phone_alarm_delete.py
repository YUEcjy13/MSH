#!/usr/bin/env python3
"""Negative/alternative checks for labeled phone-alarm deletion."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="p6b3d8f_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_alarm_ids)

    def delete(models, ids):
        for alarm_id in ids:
            models.phone.Alarm.by_id(alarm_id).delete()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        delete(models, target_ids[:1])

    def delete_decoy(models, main_user, private_data, public_data):
        delete(models, target_ids)
        models.phone.Alarm.by_id(private.decoy_alarm_id).delete()

    def edit_target(models, main_user, private_data, public_data):
        alarm = models.phone.Alarm.by_id(target_ids[0])
        alarm.label = "changed"
        alarm.save()
        delete(models, target_ids[1:])

    def relabel_decoy(models, main_user, private_data, public_data):
        delete(models, target_ids)
        alarm = models.phone.Alarm.by_id(private.decoy_alarm_id)
        alarm.label = public_data.alarm_label
        alarm.save()

    def alternative_valid(models, main_user, private_data, public_data):
        delete(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "delete_decoy": delete_decoy,
        "edit_target": edit_target,
        "relabel_decoy": relabel_decoy,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL PHONE-ALARM-DELETE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

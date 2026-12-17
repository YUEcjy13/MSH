#!/usr/bin/env python3
"""Negative/alternative checks for the phone alarm conflict family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="p3c6e9a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_alarm_ids)

    def disable(models, ids):
        for alarm_id in ids:
            alarm = models.phone.Alarm.by_id(alarm_id)
            alarm.enabled = False
            alarm.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        disable(models, target_ids[:1])

    def disable_earliest(models, main_user, private_data, public_data):
        disable(models, target_ids)
        alarm = models.phone.Alarm.by_id(private.cluster_earliest_ids[0])
        alarm.enabled = False
        alarm.save()

    def disable_isolated(models, main_user, private_data, public_data):
        disable(models, target_ids)
        alarm = models.phone.Alarm.by_id(private.isolated_alarm_id)
        alarm.enabled = False
        alarm.save()

    def extra_field(models, main_user, private_data, public_data):
        disable(models, target_ids)
        alarm = models.phone.Alarm.by_id(target_ids[0])
        alarm.label = "changed"
        alarm.save()

    def alternative_valid(models, main_user, private_data, public_data):
        disable(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "disable_earliest": disable_earliest,
        "disable_isolated": disable_isolated,
        "extra_field": extra_field,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL PHONE-ALARM NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

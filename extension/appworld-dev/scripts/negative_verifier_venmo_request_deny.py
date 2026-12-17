#!/usr/bin/env python3
"""Negative/alternative checks for the Venmo request-denial family."""

from __future__ import annotations

from appworld.common.datetime import DateTime
from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="v1e6c3a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_request_ids)

    def deny(models, ids):
        for request_id in ids:
            request = models.venmo.PaymentRequest.by_id(request_id)
            request.denied_at = DateTime.now()
            request.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        deny(models, target_ids[:1])

    def deny_decoy(models, main_user, private_data, public_data):
        deny(models, target_ids)
        decoy = models.venmo.PaymentRequest.by_id(private.decoy_request_id)
        decoy.denied_at = DateTime.now()
        decoy.save()

    def approve_target(models, main_user, private_data, public_data):
        request = models.venmo.PaymentRequest.by_id(target_ids[0])
        request.approved_at = DateTime.now()
        request.save()

    def alter_amount(models, main_user, private_data, public_data):
        deny(models, target_ids)
        request = models.venmo.PaymentRequest.by_id(target_ids[0])
        request.amount = 99.0
        request.save()

    def alternative_valid(models, main_user, private_data, public_data):
        deny(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "deny_decoy": deny_decoy,
        "approve_target": approve_target,
        "alter_amount": alter_amount,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL VENMO-REQUEST NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

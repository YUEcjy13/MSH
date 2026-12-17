#!/usr/bin/env python3
"""Negative/alternative checks for the Venmo request-approval family."""

from __future__ import annotations

from appworld.common.datetime import DateTime
from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="v2f7a2d_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.target_request_ids)

    def approve(models, ids, make_transaction=True):
        for request_id in ids:
            request = models.venmo.PaymentRequest.by_id(request_id)
            request.approved_at = DateTime.now()
            request.save()
            if make_transaction:
                sender = models.venmo.User.by_id(request.sender_id)
                receiver = models.venmo.User.by_id(request.receiver_id)
                models.venmo.Transaction.create_save(
                    sender_id=receiver.id,
                    receiver_id=sender.id,
                    amount=request.amount,
                    description=request.description,
                    private=request.private,
                )
                receiver.venmo_balance -= request.amount
                sender.venmo_balance += request.amount
                receiver.save()
                sender.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        approve(models, target_ids[:1])

    def approve_decoy(models, main_user, private_data, public_data):
        approve(models, target_ids)
        approve(models, [private.decoy_request_id])

    def deny_target(models, main_user, private_data, public_data):
        for request_id in target_ids:
            request = models.venmo.PaymentRequest.by_id(request_id)
            request.denied_at = DateTime.now()
            request.save()

    def alternative_valid(models, main_user, private_data, public_data):
        approve(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "approve_decoy": approve_decoy,
        "deny_target": deny_target,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL VENMO-APPROVE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

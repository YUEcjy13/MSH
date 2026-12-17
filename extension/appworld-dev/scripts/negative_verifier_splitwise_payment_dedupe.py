#!/usr/bin/env python3
"""Negative/alternative checks for the Splitwise duplicate-payment family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="s7b3d6e_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    target_ids = list(private.duplicate_payment_ids)

    def mark_deleted(models, ids):
        for payment_id in ids:
            payment = models.splitwise.Payment.by_id(payment_id)
            payment.deleted = True
            payment.save()

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        mark_deleted(models, target_ids[:1])

    def delete_earliest(models, main_user, private_data, public_data):
        mark_deleted(models, target_ids)
        # The kept payment is the one immediately before its duplicate.
        first_kept = models.splitwise.Payment.by_id(target_ids[0] - 1)
        first_kept.deleted = True
        first_kept.save()

    def delete_decoy(models, main_user, private_data, public_data):
        mark_deleted(models, target_ids)
        decoy = models.splitwise.Payment.by_id(private.decoy_payment_id)
        decoy.deleted = True
        decoy.save()

    def alter_amount(models, main_user, private_data, public_data):
        mark_deleted(models, target_ids)
        payment = models.splitwise.Payment.by_id(target_ids[0])
        payment.amount = 99.0
        payment.save()

    def alternative_valid(models, main_user, private_data, public_data):
        mark_deleted(models, list(reversed(target_ids)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "delete_earliest": delete_earliest,
        "delete_decoy": delete_decoy,
        "alter_amount": alter_amount,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPLITWISE-PAYMENT-DEDUPE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

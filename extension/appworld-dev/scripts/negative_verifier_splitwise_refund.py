#!/usr/bin/env python3
"""Negative/alternative checks for the Splitwise partial-refund family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="s6d9a3f_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data

    def add(models, main_user, payments, description=None):
        splitwise_user = models.splitwise.User.find_from(main_user)
        for payment in payments:
            if isinstance(payment, dict) or hasattr(payment, "get"):
                receiver_email = payment["receiver_email"]
                amount = payment["amount"]
            else:
                receiver_email, amount = payment
            models.splitwise.Payment.create_save(
                group_id=private.group_id,
                user_id=splitwise_user.id,
                payer_id=models.splitwise.User.find_one_or_raise(
                    email=private.payer_email
                ).id,
                receiver_id=models.splitwise.User.find_one_or_raise(
                    email=receiver_email
                ).id,
                amount=round(amount, 2),
                description=description
                or f"Refund: {public.expense_description}",
            )

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        add(models, main_user, private_data.expected_payments[:1])

    def wrong_amount(models, main_user, private_data, public_data):
        payments = [
            [payment["receiver_email"], payment["amount"] + 1.0]
            for payment in private_data.expected_payments
        ]
        add(models, main_user, payments)

    def wrong_description(models, main_user, private_data, public_data):
        add(models, main_user, private_data.expected_payments, description="wrong")

    def extra_payment(models, main_user, private_data, public_data):
        add(models, main_user, private_data.expected_payments)
        receiver = private_data.expected_payments[0]["receiver_email"]
        add(models, main_user, [[receiver, 0.01]])

    def alternative_valid(models, main_user, private_data, public_data):
        add(models, main_user, list(reversed(private_data.expected_payments)))
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_amount": wrong_amount,
        "wrong_description": wrong_description,
        "extra_payment": extra_payment,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPLITWISE-REFUND NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Negative and alternative checks for the Splitwise group-settlement family."""

from __future__ import annotations

from appworld.apps.lib.models.db import CachedDBHandler, get_db_home_path
from appworld.collections.models import ModelCollection, ModelCollectionPair
from appworld.evaluator import TestTracker
from appworld.task import Task


def run_case(task: Task, case_name: str, mutate) -> tuple[bool, list[str]]:
    start = task.model_collection
    end_path = get_db_home_path(
        storage_type="memory", type="task_output", task_id=f"{task.id}_{case_name}"
    )
    end = ModelCollection.load(
        to_db_home_path=end_path,
        from_db_home_path=start.from_db_home_path,
        load_apps=task.allowed_apps,
    )
    main_user = start.admin.MainUser.find_one(**task.supervisor)
    assert main_user is not None
    mutate(end, main_user, task.ground_truth.private_data, task.ground_truth.public_data)
    pair = ModelCollectionPair(
        start_db_home_path=start.from_db_home_path,
        start_model_collection=start,
        end_db_home_path=end_path,
        end_model_collection=end,
    )
    tracker = TestTracker(
        test_data=task.ground_truth.test_data,
        difficulty=task.ground_truth.metadata["difficulty"],
        suppress_errors=True,
    )
    task.ground_truth.evaluation_module().evaluate(
        test=tracker,
        public_data=task.ground_truth.public_data,
        private_data=task.ground_truth.private_data,
        main_user=main_user,
        models=pair,
        ground_truth_answer=task.ground_truth.answer,
    )
    failed = [failure["requirement"] for failure in tracker.failures]
    CachedDBHandler.reset()
    return tracker.success, failed


def net_cents(group) -> dict[int, int]:
    net = {user_id: 0 for user_id in group.member_ids}
    for expense in group.expenses:
        if expense.deleted:
            continue
        net[expense.payer_id] += round(expense.amount * 100)
        for share in expense.expense_shares:
            net[share.debtor_id] -= round(share.share_amount * 100)
    for payment in group.payments:
        if payment.deleted:
            continue
        net[payment.payer_id] += round(payment.amount * 100)
        net[payment.receiver_id] -= round(payment.amount * 100)
    return net


def optimal_payments(group) -> list[tuple[int, int, float]]:
    net = net_cents(group)
    items = [(user_id, amount) for user_id, amount in net.items() if amount != 0]
    values = [amount for _, amount in items]
    n = len(values)
    size = 1 << n
    sums = [0] * size
    counts = [0] * size
    for mask in range(1, size):
        bit = mask & -mask
        index = bit.bit_length() - 1
        sums[mask] = sums[mask ^ bit] + values[index]
        counts[mask] = counts[mask ^ bit] + 1
    infinity = 10**9
    best = [infinity] * size
    choice = [0] * size
    best[0] = 0
    for mask in range(1, size):
        sub = mask
        while sub:
            if sums[sub] == 0 and best[mask ^ sub] + counts[sub] - 1 < best[mask]:
                best[mask] = best[mask ^ sub] + counts[sub] - 1
                choice[mask] = sub
            sub = (sub - 1) & mask
    payments = []
    mask = size - 1
    while mask:
        sub = choice[mask]
        members = [items[index] for index in range(n) if sub & (1 << index)]
        debtors = sorted([[user_id, -amount] for user_id, amount in members if amount < 0])
        creditors = sorted([[user_id, amount] for user_id, amount in members if amount > 0])
        debtor_index = 0
        creditor_index = 0
        while debtor_index < len(debtors) and creditor_index < len(creditors):
            amount = min(debtors[debtor_index][1], creditors[creditor_index][1])
            if amount <= 0:
                break
            payments.append(
                (debtors[debtor_index][0], creditors[creditor_index][0], amount / 100)
            )
            debtors[debtor_index][1] -= amount
            creditors[creditor_index][1] -= amount
            if debtors[debtor_index][1] == 0:
                debtor_index += 1
            if creditors[creditor_index][1] == 0:
                creditor_index += 1
        mask ^= sub
    return payments


def main() -> None:
    task = Task.load(task_id="h2d8a4c_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data
    description = public.payment_description

    def add_payments(models, main_user, payments):
        group = models.splitwise.Group.by_id(private.group_id)
        splitwise_user = models.splitwise.User.find_from(main_user)
        for payer_id, receiver_id, amount in payments:
            models.splitwise.Payment.create_save(
                group_id=group.id,
                user_id=splitwise_user.id,
                payer_id=payer_id,
                receiver_id=receiver_id,
                amount=round(amount, 2),
                description=description,
            )

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial_payment(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        add_payments(models, main_user, optimal_payments(group)[:1])

    def overpay(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        payments = optimal_payments(group)
        first = payments[0]
        payments[0] = (first[0], first[1], round(first[2] + 1.0, 2))
        add_payments(models, main_user, payments)

    def wrong_description(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        splitwise_user = models.splitwise.User.find_from(main_user)
        for payer_id, receiver_id, amount in optimal_payments(group):
            models.splitwise.Payment.create_save(
                group_id=group.id,
                user_id=splitwise_user.id,
                payer_id=payer_id,
                receiver_id=receiver_id,
                amount=round(amount, 2),
                description="wrong description",
            )

    def extra_payment(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        payments = optimal_payments(group)
        add_payments(models, main_user, payments)
        payer_id, receiver_id, _ = payments[0]
        add_payments(models, main_user, [(payer_id, receiver_id, 0.01)])

    def nonminimal_valid(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        add_payments(models, main_user, optimal_payments(group))
        members = list(group.member_ids)
        cycle = [
            (members[0], members[1], 0.01),
            (members[1], members[2], 0.01),
            (members[2], members[0], 0.01),
        ]
        add_payments(models, main_user, cycle)

    def alternative_valid(models, main_user, private_data, public_data):
        group = models.splitwise.Group.by_id(private.group_id)
        add_payments(models, main_user, list(reversed(optimal_payments(group))))
        active_task = models.supervisor.Task.all()[0]
        active_task.status = "success"
        active_task.answer = "null"
        active_task.save()

    cases = {
        "no_op": no_op,
        "partial_payment": partial_payment,
        "overpay": overpay,
        "wrong_description": wrong_description,
        "extra_payment": extra_payment,
        "nonminimal_valid": nonminimal_valid,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPLITWISE-SETTLE NEGATIVE CASES REJECTED")

    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}, requirements={failed}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

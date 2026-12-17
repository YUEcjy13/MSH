#!/usr/bin/env python3
"""Negative/alternative checks for the Splitwise expense correction family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="s8e1f6a_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    public = task.ground_truth.public_data

    def update(models, payer_email=None, debtors=None, amount=None):
        expense = models.splitwise.Expense.by_id(private.expense_id)
        if payer_email is not None:
            expense.payer_id = models.splitwise.User.find_one_or_raise(email=payer_email).id
        if amount is not None:
            expense.amount = amount
        expense.save()
        if debtors is not None:
            expense.delete_all("expense_shares")
            share = round(expense.amount / len(debtors), 2)
            for email in debtors:
                debtor = models.splitwise.User.find_one_or_raise(email=email)
                models.splitwise.ExpenseShare.create_save(
                    expense_id=expense.id,
                    group_id=expense.group_id,
                    debtor_id=debtor.id,
                    share_amount=share,
                )

    def no_op(models, main_user, private_data, public_data):
        return None

    def wrong_payer(models, main_user, private_data, public_data):
        update(models, payer_email=public.debtor_emails[0], debtors=public.debtor_emails)

    def partial_debtors(models, main_user, private_data, public_data):
        update(models, payer_email=public.new_payer_email, debtors=public.debtor_emails[:1])

    def wrong_amount(models, main_user, private_data, public_data):
        update(
            models,
            payer_email=public.new_payer_email,
            debtors=public.debtor_emails,
            amount=private.amount + 1.0,
        )

    def extra_expense_edit(models, main_user, private_data, public_data):
        update(models, payer_email=public.new_payer_email, debtors=public.debtor_emails)
        other = next(
            expense
            for expense in models.splitwise.Expense.all()
            if expense.id != private.expense_id
        )
        other.description = "unexpected"
        other.save()

    def alternative_valid(models, main_user, private_data, public_data):
        update(models, payer_email=public.new_payer_email, debtors=public.debtor_emails)
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "wrong_payer": wrong_payer,
        "partial_debtors": partial_debtors,
        "wrong_amount": wrong_amount,
        "extra_expense_edit": extra_expense_edit,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL SPLITWISE-EXPENSE NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

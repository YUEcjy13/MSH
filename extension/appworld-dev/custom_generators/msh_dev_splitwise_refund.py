# ruff: noqa: F403, F405
"""B2 15-family pilot: record a proportional partial refund in Splitwise.

Numerical/accounting family.  The agent must find one expense, read each
debtor's share, and record payments from the payer back to every debtor for
half of that share, without editing the expense itself.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("s6d9a3f")
class Ls6d9a3f(BaseTaskGenerator):
    """In my Splitwise group "{group_name}", find the expense "{expense_description}" and record a 50% refund by paying each debtor back half of their share. Use "Refund: {expense_description}" as the payment description. Do not add, edit, or delete expenses."""

    required_apps: tuple[str, ...] = ("splitwise",)
    allowed_apps: tuple[str, ...] = ("splitwise", "supervisor", "api_docs")
    idea_by: tuple[AUTHOR] = ("harsh",)
    config_by: tuple[AUTHOR] = ("harsh",)
    code_by: tuple[AUTHOR] = ("harsh",)
    config_complete: bool = True
    code_complete: bool = True
    review_complete: bool = True
    difficulty: int = 3
    deprecated: bool = False
    return_on_yield: bool = False
    parameters: Munch[str, list[Any]] = Munch()

    def _setup(
        self,
        main_user: MainUser,
        models: ModelCollection,
        apis: ApiCollection,
        create: Creator,
        pm: Munch[str, SearchParameter],
        data: TaskData,
    ) -> Iterator[SetupResult]:
        """Select a group expense with multiple positive shares."""
        splitwise_user = models.splitwise.User.find_from(main_user)
        if splitwise_user is None:
            yield Fail(1)
            return
        group_ids = unique_list_of(splitwise_user.group_members, "group_id")
        groups = [models.splitwise.Group.by_id(group_id) for group_id in group_ids]
        groups = [group for group in groups if group is not None and not group.deleted]
        random.shuffle(groups)
        for group in groups:
            if not 3 <= len(group.member_ids) <= 4:
                continue
            if sum(other.name == group.name for other in groups) > 1:
                continue
            expenses = [
                expense
                for expense in group.expenses
                if not expense.deleted and len(expense.expense_shares) >= 2
            ]
            random.shuffle(expenses)
            for expense in expenses:
                description = expense.description or ""
                if not description or description.startswith("Refund:"):
                    continue
                if any(
                    other.description == description
                    for other in group.expenses
                    if other.id != expense.id and not other.deleted
                ):
                    continue
                shares = [
                    (share.debtor_id, round(share.share_amount * 0.5, 2))
                    for share in expense.expense_shares
                ]
                if any(amount <= 0 for _, amount in shares):
                    continue
                member_emails = {
                    member.user_id: models.splitwise.User.by_id(member.user_id).email for member in group.group_members
                }
                if expense.payer_id not in member_emails:
                    continue
                data.public = Munch(
                    group_name=group.name,
                    expense_description=description,
                )
                data.private = Munch(
                    group_id=group.id,
                    payer_email=member_emails[expense.payer_id],
                    expected_payments=[
                        {
                            "receiver_email": member_emails[debtor_id],
                            "amount": amount,
                        }
                        for debtor_id, amount in shares
                    ],
                )
                data.instruction_template = (
                    'In my Splitwise group "{group_name}", find the expense '
                    '"{expense_description}" and record a 50% refund by paying each '
                    'debtor back half of their share, rounded to the nearest cent. Use "Refund: '
                    '{expense_description}" as the payment description. Do not add, '
                    "edit, or delete expenses."
                )
                yield Pass()
                return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the expense, compute half-shares, and record payer refunds."""
        access_token = apis.splitwise.access_token_from(main_user)
        groups = find_all_from_pages(
            apis.splitwise.show_groups,
            page_limit=20,
            access_token=access_token,
        )
        group = next(group for group in groups if group.name == public_data.group_name)
        expenses = find_all_from_pages(
            apis.splitwise.show_group_expenses,
            group_id=group.group_id,
            page_limit=20,
            access_token=access_token,
        )
        expense = next(
            expense
            for expense in expenses
            if expense["description"] == public_data.expense_description
            and not expense.get("deleted", False)
        )
        for share in expense["shares"]:
            amount = round(share["debt_amount"] * 0.5, 2)
            apis.splitwise.record_payment(
                group_id=group.group_id,
                payer_email=expense["payer"]["email"],
                receiver_email=share["debtor"]["email"],
                amount=amount,
                description=f"Refund: {public_data.expense_description}",
                access_token=access_token,
            )
        return None

    def evaluation(
        self,
        test: TestTracker,
        public_data: Munch,
        private_data: Munch,
        main_user: MainUser,
        models: ModelCollectionPair,
        ground_truth_answer: AnswerType,
        predicted_answer: AnswerType,
    ) -> None:
        # assert only payments and their notifications changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["splitwise.Payment", "splitwise.Notification"],
        )
        # assert expenses and groups were not edited.
        for model_name in ("splitwise.Expense", "splitwise.Group"):
            added, updated, removed = models.changed_records(model_name)
            test.case(len(added), "==", 0)
            test.case(len(updated), "==", 0)
            test.case(len(removed), "==", 0)
        # assert the exact payer-to-debtor refund set.
        added_payments, updated_payments, removed_payments = models.changed_records(
            "splitwise.Payment"
        )
        test.case(len(updated_payments), "==", 0)
        test.case(len(removed_payments), "==", 0)
        test.case(len(added_payments), "==", len(private_data.expected_payments))
        actual = {
            (payment.receiver_email, round(payment.amount, 2))
            for payment in added_payments
            if payment.group_id == private_data.group_id
        }
        expected = {
            (payment["receiver_email"], round(payment["amount"], 2))
            for payment in private_data.expected_payments
        }
        test.case(actual, "==", expected)
        test.case(
            all(payment.payer_email == private_data.payer_email for payment in added_payments),
            "is_truthy",
        )
        test.case(
            all(
                payment.description == f"Refund: {public_data.expense_description}"
                for payment in added_payments
            ),
            "is_truthy",
        )

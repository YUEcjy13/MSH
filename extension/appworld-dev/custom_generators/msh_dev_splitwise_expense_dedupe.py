# ruff: noqa: F403, F405
"""B2 30-family expansion: remove duplicate Splitwise expenses.

Entity/dedup family.  Expenses are grouped by description, amount, payer, and
debtor set; later duplicates are soft-deleted.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("s9c2f7d")
class Ls9c2f7d(BaseTaskGenerator):
    """In my Splitwise group "{group_name}", for every set of expenses with the same description, amount, payer, and debtor set, keep the earliest expense and mark the later duplicates as deleted. Do not change payments or any other expense fields."""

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
        """Create duplicate expense groups in a 3-member group."""
        splitwise_user = models.splitwise.User.find_from(main_user)
        if splitwise_user is None:
            yield Fail(1)
            return
        group_ids = unique_list_of(splitwise_user.group_members, "group_id")
        groups = [models.splitwise.Group.by_id(group_id) for group_id in group_ids]
        groups = [group for group in groups if group is not None and not group.deleted]
        random.shuffle(groups)
        for group in groups:
            if len(group.member_ids) != 3:
                continue
            if sum(other.name == group.name for other in groups) > 1:
                continue
            payer_id, debtor1, debtor2 = group.member_ids
            base = DateTime.now()
            duplicate_ids = []
            for index, (amount, description) in enumerate(
                [(24.0, "duplicate dinner"), (18.0, "duplicate taxi")]
            ):
                for copy in range(2):
                    expense = models.splitwise.Expense.create_save(
                        user_id=splitwise_user.id,
                        group_id=group.id,
                        payer_id=payer_id,
                        description=description,
                        amount=amount,
                        created_at=base.add(minutes=index * 10 + copy),
                    )
                    for debtor_id in [debtor1, debtor2]:
                        models.splitwise.ExpenseShare.create_save(
                            expense_id=expense.id,
                            group_id=group.id,
                            debtor_id=debtor_id,
                            share_amount=round(amount / 2, 2),
                        )
                    if copy == 1:
                        duplicate_ids.append(expense.id)
            decoy = models.splitwise.Expense.create_save(
                user_id=splitwise_user.id,
                group_id=group.id,
                payer_id=debtor1,
                description="unique expense",
                amount=9.0,
                created_at=base.add(minutes=60),
            )
            models.splitwise.ExpenseShare.create_save(
                expense_id=decoy.id,
                group_id=group.id,
                debtor_id=payer_id,
                share_amount=9.0,
            )
            data.public = Munch(group_name=group.name)
            data.private = Munch(
                group_id=group.id,
                duplicate_expense_ids=duplicate_ids,
                decoy_expense_id=decoy.id,
            )
            data.instruction_template = (
                'In my Splitwise group "{group_name}", for every set of expenses with '
                "the same description, amount, payer, and debtor set, keep the earliest "
                "expense and mark the later duplicates as deleted. Do not change "
                "payments or any other expense fields."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Group expenses by identity fields and delete later duplicates."""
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
        grouped: dict[tuple, list[dict]] = {}
        for expense in expenses:
            if expense.get("deleted", False):
                continue
            debtor_emails = tuple(
                sorted(share["debtor"]["email"] for share in expense["shares"])
            )
            key = (
                expense["description"],
                round(expense["paid_amount"], 2),
                expense["payer"]["email"],
                debtor_emails,
            )
            grouped.setdefault(key, []).append(expense)
        for records in grouped.values():
            if len(records) < 2:
                continue
            records = sorted(records, key=lambda record: (record["created_at"], record["expense_id"]))
            for duplicate in records[1:]:
                apis.splitwise.delete_expense(
                    expense_id=duplicate["expense_id"],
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
        # assert only expenses and notifications changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["splitwise.Expense", "splitwise.Notification"],
        )
        added, updated, removed = models.changed_records("splitwise.Expense")
        test.case(len(added), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.duplicate_expense_ids))
        test.case(
            all(expense.group_id == private_data.group_id for expense in updated),
            "is_truthy",
        )
        test.case(
            {expense.id: expense.deleted for expense in updated},
            "==",
            {expense_id: True for expense_id in private_data.duplicate_expense_ids},
        )
        changed_fields = set().union(
            *[
                (
                    models.changed_field_names("splitwise.Expense", expense_id)
                    or set()
                )
                for expense_id in private_data.duplicate_expense_ids
            ]
        )
        test.case(changed_fields, "all in", ["deleted"], allow_left_empty=True)
        # assert decoy expense remains active.
        test.case(
            models.end.splitwise.Expense.by_id(private_data.decoy_expense_id).deleted,
            "==",
            False,
        )
        # payments untouched.
        added_payments, updated_payments, removed_payments = models.changed_records(
            "splitwise.Payment"
        )
        test.case(len(added_payments), "==", 0)
        test.case(len(updated_payments), "==", 0)
        test.case(len(removed_payments), "==", 0)

# ruff: noqa: F403, F405
"""B2 30-family expansion: correct the payer and split of one expense.

Accounting/state family.  Only one named expense is rewritten; its amount and
all other expenses stay fixed.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("s8e1f6a")
class Ls8e1f6a(BaseTaskGenerator):
    """In my Splitwise group "{group_name}", update the expense "{expense_description}" so that "{new_payer_email}" is the payer and the expense is split equally among {debtor_emails}. Keep the total amount unchanged and do not modify any other expense."""

    required_apps: tuple[str, ...] = ("splitwise",)
    allowed_apps: tuple[str, ...] = ("splitwise", "supervisor", "api_docs")
    idea_by: tuple[AUTHOR] = ("harsh",)
    config_by: tuple[AUTHOR] = ("harsh",)
    code_by: tuple[AUTHOR] = ("harsh",)
    config_complete: bool = True
    code_complete: bool = True
    review_complete: bool = True
    difficulty: int = 2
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
        """Create a controlled expense in a 3-4 member group."""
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
            emails = [
                models.splitwise.User.by_id(member_id).email
                for member_id in group.member_ids
            ]
            if len(emails) < 3:
                continue
            access_token = apis.splitwise.access_token_from(splitwise_user)
            description = f"Corrected team dinner {random.randint(1000, 9999)}"
            amount = 30.0
            response = apis.splitwise.record_expense(
                description=description,
                paid_amount=amount,
                payer_email=emails[0],
                debtor_emails=emails[1:],
                group_id=group.id,
                access_token=access_token,
            )
            new_payer_email = emails[1]
            debtor_emails = [emails[0], *emails[2:]]
            data.public = Munch(
                group_name=group.name,
                expense_description=description,
                new_payer_email=new_payer_email,
                debtor_emails=debtor_emails,
            )
            data.private = Munch(
                expense_id=response["expense_id"],
                amount=amount,
                share_amount=round(amount / len(debtor_emails), 2),
                debtor_count=len(debtor_emails),
            )
            data.instruction_template = (
                'In my Splitwise group "{group_name}", update the expense '
                '"{expense_description}" so that "{new_payer_email}" is the payer '
                "and the expense is split equally among {debtor_emails}. Keep the "
                "total amount unchanged and do not modify any other expense."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the expense and update payer and equal debtors."""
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
        apis.splitwise.update_expense(
            expense_id=expense["expense_id"],
            payer_email=public_data.new_payer_email,
            debtor_emails=public_data.debtor_emails,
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
        # assert only the target expense and its shares changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["splitwise.Expense", "splitwise.ExpenseShare", "splitwise.Notification"],
        )
        added_expenses, updated_expenses, removed_expenses = models.changed_records(
            "splitwise.Expense"
        )
        test.case(len(added_expenses), "==", 0)
        test.case(len(removed_expenses), "==", 0)
        test.case(set_of(updated_expenses, "id"), "==", {private_data.expense_id})
        # assert payer and equal share amounts.
        expense = models.end.splitwise.Expense.by_id(private_data.expense_id)
        test.case(expense.amount, "==", private_data.amount)
        test.case(
            expense.payer.email,
            "==",
            public_data.new_payer_email,
        )
        test.case(
            sorted((share.debtor.email, round(share.share_amount, 2)) for share in expense.expense_shares),
            "==",
            sorted(
                (email, private_data.share_amount)
                for email in public_data.debtor_emails
            ),
        )
        test.case(
            len(expense.expense_shares),
            "==",
            private_data.debtor_count,
        )

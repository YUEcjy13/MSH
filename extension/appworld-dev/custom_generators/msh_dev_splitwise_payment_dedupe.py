# ruff: noqa: F403, F405
"""B2 30-family expansion: remove duplicate Splitwise payments.

Entity/dedup family.  Payments are grouped by payer, receiver, amount, and
description; only the earliest record in each group stays active.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("s7b3d6e")
class Ls7b3d6e(BaseTaskGenerator):
    """In my Splitwise group "{group_name}", for every set of payments with the same payer, receiver, amount, and description, keep the earliest payment and mark the later duplicates as deleted. Do not add or edit any payment fields other than the deleted flag, and do not change expenses."""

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
        """Create two duplicate payment groups and one unique decoy."""
        splitwise_user = models.splitwise.User.find_from(main_user)
        if splitwise_user is None:
            yield Fail(1)
            return
        group_ids = unique_list_of(splitwise_user.group_members, "group_id")
        groups = [models.splitwise.Group.by_id(group_id) for group_id in group_ids]
        groups = [group for group in groups if group is not None and not group.deleted]
        random.shuffle(groups)
        for group in groups:
            members = list(group.group_members)
            if len(members) < 3:
                continue
            member_ids = [member.user_id for member in members]
            if len(member_ids) < 3:
                continue
            payer_id, receiver_id = member_ids[0], member_ids[1]
            base = DateTime.now()
            duplicate_ids = []
            for index, (amount, description) in enumerate(
                [(10.0, "shared ride"), (15.0, "subscription")]
            ):
                for copy in range(2):
                    payment = models.splitwise.Payment.create_save(
                        group_id=group.id,
                        user_id=splitwise_user.id,
                        payer_id=payer_id,
                        receiver_id=receiver_id,
                        amount=amount,
                        description=description,
                        created_at=base.add(minutes=index * 10 + copy),
                    )
                    if copy == 1:
                        duplicate_ids.append(payment.id)
            decoy = models.splitwise.Payment.create_save(
                group_id=group.id,
                user_id=splitwise_user.id,
                payer_id=receiver_id,
                receiver_id=payer_id,
                amount=7.5,
                description="unique payment",
                created_at=base.add(minutes=60),
            )
            data.public = Munch(group_name=group.name)
            data.private = Munch(
                group_id=group.id,
                duplicate_payment_ids=duplicate_ids,
                decoy_payment_id=decoy.id,
            )
            data.instruction_template = (
                'In my Splitwise group "{group_name}", for every set of payments '
                "with the same payer, receiver, amount, and description, keep the "
                "earliest payment and mark the later duplicates as deleted. Do not "
                "add or edit any payment fields other than the deleted flag, and do "
                "not change expenses."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Group payments by identity fields and delete later duplicates."""
        access_token = apis.splitwise.access_token_from(main_user)
        groups = find_all_from_pages(
            apis.splitwise.show_groups,
            page_limit=20,
            access_token=access_token,
        )
        group = next(group for group in groups if group.name == public_data.group_name)
        payments = find_all_from_pages(
            apis.splitwise.show_group_payments,
            group_id=group.group_id,
            page_limit=20,
            access_token=access_token,
        )
        grouped: dict[tuple, list[dict]] = {}
        for payment in payments:
            if payment.get("deleted", False):
                continue
            key = (
                payment["payer"]["email"],
                payment["receiver"]["email"],
                round(payment["paid_amount"], 2),
                payment.get("description") or "",
            )
            grouped.setdefault(key, []).append(payment)
        for records in grouped.values():
            if len(records) < 2:
                continue
            records = sorted(records, key=lambda record: (record["created_at"], record["payment_id"]))
            for duplicate in records[1:]:
                apis.splitwise.delete_payment(
                    payment_id=duplicate["payment_id"],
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
        # assert only payments/notifications changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["splitwise.Payment", "splitwise.Notification"],
        )
        for model_name in ("splitwise.Expense", "splitwise.Group"):
            added, updated, removed = models.changed_records(model_name)
            test.case(len(added), "==", 0)
            test.case(len(updated), "==", 0)
            test.case(len(removed), "==", 0)
        # assert all changed payments belong to the target group.
        added, updated, removed = models.changed_records("splitwise.Payment")
        test.case(
            all(payment.group_id == private_data.group_id for payment in updated),
            "is_truthy",
        )
        # assert exactly later duplicates were marked deleted.
        added, updated, removed = models.changed_records("splitwise.Payment")
        test.case(len(added), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.duplicate_payment_ids))
        test.case(
            {payment.id: payment.deleted for payment in updated},
            "==",
            {payment_id: True for payment_id in private_data.duplicate_payment_ids},
        )
        changed_fields = set().union(
            *[
                (models.changed_field_names("splitwise.Payment", payment_id) or set())
                for payment_id in private_data.duplicate_payment_ids
            ]
        )
        test.case(changed_fields, "all in", ["deleted"], allow_left_empty=True)
        # assert the unique decoy remains active and untouched.
        test.case(models.end.splitwise.Payment.by_id(private_data.decoy_payment_id).deleted, "==", False)

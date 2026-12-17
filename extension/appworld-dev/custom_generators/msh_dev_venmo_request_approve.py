# ruff: noqa: F403, F405
"""B2 30-family expansion: approve conditional Venmo payment requests.

State-transition family.  Only a marked subset of pending requests is approved;
approval creates transactions and changes balances, so negative effects matter.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("v2f7a2d")
class Lv2f7a2d(BaseTaskGenerator):
    """In my Venmo account, approve every pending payment request from "{sender_email}" whose description contains "{marker}", and leave all other payment requests unchanged."""

    required_apps: tuple[str, ...] = ("venmo",)
    allowed_apps: tuple[str, ...] = ("venmo", "supervisor", "api_docs")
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
        """Create targeted and decoy pending requests from one sender."""
        venmo_user = models.venmo.User.find_from(main_user)
        if venmo_user is None:
            yield Fail(1)
            return
        others = [user for user in models.venmo.User.all() if user.id != venmo_user.id]
        if not others:
            yield Fail(2)
            return
        sender = others[0]
        marker = f"reimburse-{random.randint(1000, 9999)}"
        target_ids = []
        for amount in [1.0, 2.0]:
            request = models.venmo.PaymentRequest.create_save(
                sender_id=sender.id,
                receiver_id=venmo_user.id,
                amount=amount,
                description=f"{marker} lunch",
                private=False,
            )
            target_ids.append(request.id)
        decoy = models.venmo.PaymentRequest.create_save(
            sender_id=sender.id,
            receiver_id=venmo_user.id,
            amount=3.0,
            description="gift",
            private=False,
        )
        data.public = Munch(sender_email=sender.email, marker=marker)
        data.private = Munch(
            target_request_ids=target_ids,
            decoy_request_id=decoy.id,
            total_amount=3.0,
        )
        data.instruction_template = (
            'In my Venmo account, approve every pending payment request from '
            '"{sender_email}" whose description contains "{marker}", and leave all '
            "other payment requests unchanged."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find matching requests and approve them."""
        access_token = apis.venmo.access_token_from(main_user)
        requests = find_all_from_pages(
            apis.venmo.show_received_payment_requests,
            status="pending",
            page_limit=20,
            access_token=access_token,
        )
        for request in requests:
            if request["sender"]["email"] != public_data.sender_email:
                continue
            if public_data.marker not in (request.get("description") or ""):
                continue
            apis.venmo.approve_payment_request(
                payment_request_id=request["payment_request_id"],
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
        # assert only requests, transactions, balances, and notifications changed.
        test.case(
            models.changed_model_names(),
            "all in",
            [
                "venmo.PaymentRequest",
                "venmo.Transaction",
                "venmo.User",
                "venmo.Notification",
            ],
        )
        added_requests, updated_requests, removed_requests = models.changed_records(
            "venmo.PaymentRequest"
        )
        test.case(len(added_requests), "==", 0)
        test.case(len(removed_requests), "==", 0)
        test.case(set_of(updated_requests, "id"), "==", set(private_data.target_request_ids))
        test.case(
            {request.id: request.approved_at is not None for request in updated_requests},
            "==",
            {request_id: True for request_id in private_data.target_request_ids},
        )
        # assert exactly the matching transactions were created.
        added_transactions, updated_transactions, removed_transactions = (
            models.changed_records("venmo.Transaction")
        )
        test.case(len(added_transactions), "==", len(private_data.target_request_ids))
        test.case(len(updated_transactions), "==", 0)
        test.case(len(removed_transactions), "==", 0)
        test.case(
            round(sum(transaction.amount for transaction in added_transactions), 2),
            "==",
            round(private_data.total_amount, 2),
        )
        # decoy remains pending.
        decoy = models.end.venmo.PaymentRequest.by_id(private_data.decoy_request_id)
        test.case(decoy.approved_at, "is_falsy")
        test.case(decoy.denied_at, "is_falsy")

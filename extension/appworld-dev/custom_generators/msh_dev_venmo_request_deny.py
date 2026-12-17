# ruff: noqa: F403, F405
"""B2 30-family expansion: deny conditional Venmo payment requests.

Conditional queue-processing family.  Only pending requests from one sender
whose description contains a marker are denied; other requests stay pending.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("v1e6c3a")
class Lv1e6c3a(BaseTaskGenerator):
    """In my Venmo account, deny every pending payment request from "{sender_email}" whose description contains "{marker}", and leave all other payment requests unchanged."""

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
        other_users = [user for user in models.venmo.User.all() if user.id != venmo_user.id]
        if not other_users:
            yield Fail(2)
            return
        sender = other_users[0]
        marker = f"duplicate-{random.randint(1000, 9999)}"
        target_ids = []
        for amount in [12.0, 18.5]:
            request = models.venmo.PaymentRequest.create_save(
                sender_id=sender.id,
                receiver_id=venmo_user.id,
                amount=amount,
                description=f"{marker} charge",
                private=False,
            )
            target_ids.append(request.id)
        decoy = models.venmo.PaymentRequest.create_save(
            sender_id=sender.id,
            receiver_id=venmo_user.id,
            amount=4.0,
            description="dinner share",
            private=False,
        )
        data.public = Munch(sender_email=sender.email, marker=marker)
        data.private = Munch(
            target_request_ids=target_ids,
            decoy_request_id=decoy.id,
        )
        data.instruction_template = (
            'In my Venmo account, deny every pending payment request from '
            '"{sender_email}" whose description contains "{marker}", and leave all '
            "other payment requests unchanged."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find matching pending requests and deny them."""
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
            apis.venmo.deny_payment_request(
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
        # assert only payment requests and their notifications changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["venmo.PaymentRequest", "venmo.Notification"],
        )
        added, updated, removed = models.changed_records("venmo.PaymentRequest")
        test.case(len(added), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.target_request_ids))
        test.case(
            {request.id: request.denied_at is not None for request in updated},
            "==",
            {request_id: True for request_id in private_data.target_request_ids},
        )
        changed_fields = set().union(
            *[
                (
                    models.changed_field_names("venmo.PaymentRequest", request_id)
                    or set()
                )
                for request_id in private_data.target_request_ids
            ]
        )
        test.case(changed_fields, "all in", ["denied_at"], allow_left_empty=True)
        # decoy remains pending.
        decoy = models.end.venmo.PaymentRequest.by_id(private_data.decoy_request_id)
        test.case(decoy.denied_at, "is_falsy")

# ruff: noqa: F403, F405
"""B2 pilot family 9: settle a Splitwise group with exactly minimal payments.

The task requires reading the group ledger, computing each member's net
position in cents, and recording a settlement with the mathematically minimum
number of transfers.  The verifier recomputes the optimum with an independent
subset-partition dynamic program, so a merely valid but non-minimal settlement
is rejected.
"""

from generate.tasks.task_generators.imports import *


def _net_cents(group: Any) -> dict[int, int]:
    """Return each member's net receivable in integer cents."""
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


def _min_payments(net_cents: dict[int, int]) -> int:
    """Exact minimum number of transfers via zero-sum subset partitioning."""
    values = [amount for amount in net_cents.values() if amount != 0]
    n = len(values)
    if n == 0:
        return 0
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
    best[0] = 0
    for mask in range(1, size):
        sub = mask
        while sub:
            if sums[sub] == 0:
                best[mask] = min(best[mask], best[mask ^ sub] + counts[sub] - 1)
            sub = (sub - 1) & mask
    return best[size - 1]




@BaseTaskGenerator.register("h2d8a4c")
class Lh2d8a4c(BaseTaskGenerator):
    """Settle all outstanding balances in my Splitwise group "{group_name}" using the minimum possible number of payments so that every member's net balance becomes zero. Use "{payment_description}" as the payment description. Do not add, edit, or delete expenses."""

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
        """Select a 3-4 member group with nonzero, two-sided balances."""
        payment_description = "Balance settlement"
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
            net_cents = _net_cents(group)
            nonzero = {user_id: amount for user_id, amount in net_cents.items() if amount != 0}
            if len(nonzero) < 2:
                continue
            if not any(amount > 0 for amount in nonzero.values()):
                continue
            if not any(amount < 0 for amount in nonzero.values()):
                continue
            if sum(net_cents.values()) != 0:
                continue
            minimum_payments = _min_payments(net_cents)
            if minimum_payments < 2 or minimum_payments >= 10**9:
                continue
            member_emails = {
                user_id: models.splitwise.User.by_id(user_id).email
                for user_id in group.member_ids
            }
            data.public = Munch(
                group_name=group.name,
                payment_description=payment_description,
            )
            data.private = Munch(
                group_id=group.id,
                member_emails={str(user_id): email for user_id, email in member_emails.items()},
                min_payments=minimum_payments,
            )
            data.instruction_template = (
                'Settle all outstanding balances in my Splitwise group "{group_name}" '
                "using the minimum possible number of payments so that every member's "
                'net balance becomes zero. Use "{payment_description}" as the payment '
                "description. Do not add, edit, or delete expenses."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Compute exact net cents from ledger APIs and emit an optimal settlement."""
        access_token = apis.splitwise.access_token_from(main_user)
        groups = find_all_from_pages(
            apis.splitwise.show_groups,
            page_limit=20,
            access_token=access_token,
        )
        group = next(group for group in groups if group.name == public_data.group_name)
        group_details = apis.splitwise.show_group(
            group_id=group.group_id,
            access_token=access_token,
        )
        net_cents = {member["email"]: 0 for member in group_details["members"]}
        expenses = find_all_from_pages(
            apis.splitwise.show_group_expenses,
            group_id=group.group_id,
            page_limit=20,
            access_token=access_token,
        )
        for expense in expenses:
            net_cents[expense["payer"]["email"]] += round(expense["paid_amount"] * 100)
            for share in expense["shares"]:
                net_cents[share["debtor"]["email"]] -= round(share["debt_amount"] * 100)
        payments = find_all_from_pages(
            apis.splitwise.show_group_payments,
            group_id=group.group_id,
            page_limit=20,
            access_token=access_token,
        )
        for payment in payments:
            net_cents[payment["payer"]["email"]] += round(payment["paid_amount"] * 100)
            net_cents[payment["receiver"]["email"]] -= round(payment["paid_amount"] * 100)
        values = [amount for amount in net_cents.values() if amount != 0]
        emails = [email for email, amount in net_cents.items() if amount != 0]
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
        groups_to_settle = []
        mask = size - 1
        while mask:
            sub = choice[mask]
            groups_to_settle.append(
                [
                    (emails[index], values[index])
                    for index in range(n)
                    if sub & (1 << index)
                ]
            )
            mask ^= sub
        for members in groups_to_settle:
            debtors = sorted([[email, -amount] for email, amount in members if amount < 0])
            creditors = sorted([[email, amount] for email, amount in members if amount > 0])
            debtor_index = 0
            creditor_index = 0
            while debtor_index < len(debtors) and creditor_index < len(creditors):
                amount = min(debtors[debtor_index][1], creditors[creditor_index][1])
                if amount <= 0:
                    break
                apis.splitwise.record_payment(
                    group_id=group.group_id,
                    payer_email=debtors[debtor_index][0],
                    receiver_email=creditors[creditor_index][0],
                    amount=round(amount / 100, 2),
                    description=public_data.payment_description,
                    access_token=access_token,
                )
                debtors[debtor_index][1] -= amount
                creditors[creditor_index][1] -= amount
                if debtors[debtor_index][1] == 0:
                    debtor_index += 1
                if creditors[creditor_index][1] == 0:
                    creditor_index += 1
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
        # assert only payments (and their notifications) changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["splitwise.Payment", "splitwise.Notification"],
        )
        # assert no expenses or groups were added, removed, or edited.
        for model_name in ("splitwise.Expense", "splitwise.Group"):
            added, updated, removed = models.changed_records(model_name)
            test.case(len(added), "==", 0)
            test.case(len(updated), "==", 0)
            test.case(len(removed), "==", 0)
        # recompute the exact optimum from the untouched starting ledger.
        start_group = models.start.splitwise.Group.by_id(private_data.group_id)
        start_net = {user_id: 0 for user_id in start_group.member_ids}
        for expense in start_group.expenses:
            if expense.deleted:
                continue
            start_net[expense.payer_id] += round(expense.amount * 100)
            for share in expense.expense_shares:
                start_net[share.debtor_id] -= round(share.share_amount * 100)
        for payment in start_group.payments:
            if payment.deleted:
                continue
            start_net[payment.payer_id] += round(payment.amount * 100)
            start_net[payment.receiver_id] -= round(payment.amount * 100)
        values = [amount for amount in start_net.values() if amount != 0]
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
        exact_min = [infinity] * size
        exact_min[0] = 0
        for mask in range(1, size):
            sub = mask
            while sub:
                if sums[sub] == 0:
                    exact_min[mask] = min(
                        exact_min[mask], exact_min[mask ^ sub] + counts[sub] - 1
                    )
                sub = (sub - 1) & mask
        optimum = exact_min[size - 1]
        test.case(optimum, "==", private_data.min_payments)
        # assert the settlement uses exactly the mathematical minimum.
        added_payments, updated_payments, removed_payments = models.changed_records(
            "splitwise.Payment"
        )
        test.case(len(updated_payments), "==", 0)
        test.case(len(removed_payments), "==", 0)
        test.case(len(added_payments), "==", optimum)
        payment_records = {
            (
                payment.group_id,
                payment.description,
                round(payment.amount, 2),
                payment.payer_id != payment.receiver_id,
            )
            for payment in added_payments
        }
        test.case(
            all(
                group_id == private_data.group_id
                and description == public_data.payment_description
                and amount > 0
                and different_members
                for group_id, description, amount, different_members in payment_records
            ),
            "is_truthy",
        )
        # assert every member's final net balance is zero up to cent rounding.
        end_group = models.end.splitwise.Group.by_id(private_data.group_id)
        final_net = {user_id: 0.0 for user_id in end_group.member_ids}
        for expense in end_group.expenses:
            if expense.deleted:
                continue
            final_net[expense.payer_id] += expense.amount
            for share in expense.expense_shares:
                final_net[share.debtor_id] -= share.share_amount
        for payment in end_group.payments:
            if payment.deleted:
                continue
            final_net[payment.payer_id] += payment.amount
            final_net[payment.receiver_id] -= payment.amount
        test.case(
            max(
                abs(round(final_net.get(int(user_id), 0.0), 2))
                for user_id in private_data.member_emails
            ),
            "<=",
            0.02,
        )

#!/usr/bin/env python3
"""Negative/alternative checks for the phone contact merge family."""

from __future__ import annotations

from appworld.task import Task

from negative_common import run_case


def main() -> None:
    task = Task.load(task_id="p4d8f1c_1", storage_type="memory", ground_truth_mode="full")
    private = task.ground_truth.private_data
    kept_ids = list(private.kept_contact_ids)
    removed_ids = list(private.removed_contact_ids)

    def merge(models, keep_id, remove_id, relationships):
        kept = models.phone.Contact.by_id(keep_id)
        kept.relationships = sorted(relationships)
        kept.save()
        models.phone.Contact.by_id(remove_id).delete()

    def all_merges(models, reverse=False):
        pairs = list(zip(kept_ids, removed_ids, strict=True))
        if reverse:
            pairs = list(reversed(pairs))
        for keep_id, remove_id in pairs:
            merge(models, keep_id, remove_id, private.expected_relationships.get(str(keep_id), private.expected_relationships.get(keep_id)))

    def no_op(models, main_user, private_data, public_data):
        return None

    def partial(models, main_user, private_data, public_data):
        merge(
            models,
            kept_ids[0],
            removed_ids[0],
            private.expected_relationships.get(str(kept_ids[0]), private.expected_relationships.get(kept_ids[0])),
        )

    def wrong_union(models, main_user, private_data, public_data):
        for keep_id, remove_id in zip(kept_ids, removed_ids, strict=True):
            merge(models, keep_id, remove_id, ["msh-merge"])

    def extra_delete(models, main_user, private_data, public_data):
        all_merges(models)
        models.phone.Contact.by_id(private.decoy_contact_id).delete()

    def extra_field(models, main_user, private_data, public_data):
        all_merges(models)
        kept = models.phone.Contact.by_id(kept_ids[0])
        kept.first_name = "Changed"
        kept.save()

    def alternative_valid(models, main_user, private_data, public_data):
        all_merges(models, reverse=True)
        active = models.supervisor.Task.all()[0]
        active.status = "success"
        active.answer = "null"
        active.save()

    cases = {
        "no_op": no_op,
        "partial": partial,
        "wrong_union": wrong_union,
        "extra_delete": extra_delete,
        "extra_field": extra_field,
    }
    for name, mutate in cases.items():
        success, failed = run_case(task, name, mutate)
        print(f"{name}: success={success}, failed={len(failed)}")
        if success:
            raise SystemExit(f"VERIFIER BUG: accepted bad case {name}")
    print("ALL PHONE-CONTACT NEGATIVE CASES REJECTED")
    success, failed = run_case(task, "alternative_valid", alternative_valid)
    print(f"alternative_valid: success={success}, failed={len(failed)}")
    if not success:
        raise SystemExit("FALSE REJECT: verifier rejected a valid alternative")


if __name__ == "__main__":
    main()

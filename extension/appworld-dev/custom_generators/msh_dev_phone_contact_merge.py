# ruff: noqa: F403, F405
"""B2 15-family pilot: merge duplicate phone contacts by name tag.

Entity-resolution family.  Contacts sharing first/last name and a merge tag are
collapsed into the smallest-ID contact; relationships are unioned and the
duplicates are deleted.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("p4d8f1c")
class Lp4d8f1c(BaseTaskGenerator):
    """For every group of phone contacts with the same first and last name whose relationships include "{merge_tag}", keep the contact with the smallest contact ID, replace its relationships with the sorted union of all relationships in that group, and delete the other contacts. Leave all other contacts unchanged."""

    required_apps: tuple[str, ...] = ("phone",)
    allowed_apps: tuple[str, ...] = ("phone", "supervisor", "api_docs")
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
        """Create two duplicate groups and one tagged non-duplicate decoy."""
        phone_user = models.phone.User.find_from(main_user)
        if phone_user is None:
            yield Fail(1)
            return
        merge_tag = f"msh-merge-{random.randint(1000, 9999)}"
        if any(merge_tag in contact.relationships for contact in phone_user.contacts):
            yield Fail(2)
            return
        groups = [
            ("Msh Merge Alpha", "friend", "work", "5550101", "5550102"),
            ("Msh Merge Beta", "family", "coworker", "5550201", "5550202"),
        ]
        kept_ids = []
        removed_ids = []
        expected_relationships = {}
        for first_name, first_relationship, second_relationship, phone1, phone2 in groups:
            first = models.phone.Contact.create_save(
                user_id=phone_user.id,
                first_name=first_name,
                last_name="Contact",
                phone_number=phone1,
                email=f"{first_name.lower().replace(' ', '.')}.1@example.com",
                relationships=[merge_tag, first_relationship],
            )
            second = models.phone.Contact.create_save(
                user_id=phone_user.id,
                first_name=first_name,
                last_name="Contact",
                phone_number=phone2,
                email=f"{first_name.lower().replace(' ', '.')}.2@example.com",
                relationships=[merge_tag, second_relationship],
            )
            kept_ids.append(first.id)
            removed_ids.append(second.id)
            expected_relationships[first.id] = sorted(
                [merge_tag, first_relationship, second_relationship]
            )
        decoy = models.phone.Contact.create_save(
            user_id=phone_user.id,
            first_name="Msh Keep",
            last_name="Contact",
            phone_number="5550301",
            email="msh.keep@example.com",
            relationships=[merge_tag, "friend"],
        )
        data.public = Munch(merge_tag=merge_tag)
        data.private = Munch(
            kept_contact_ids=kept_ids,
            removed_contact_ids=removed_ids,
            expected_relationships=expected_relationships,
            decoy_contact_id=decoy.id,
        )
        data.instruction_template = (
            'For every group of phone contacts with the same first and last name whose '
            'relationships include "{merge_tag}", keep the contact with the smallest '
            "contact ID, replace its relationships with the sorted union of all "
            "relationships in that group, and delete the other contacts. Leave all "
            "other contacts unchanged."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Group tagged contacts by name, merge relationships, delete duplicates."""
        access_token = apis.phone.access_token_from(main_user)
        contacts = find_all_from_pages(
            apis.phone.search_contacts,
            page_limit=20,
            access_token=access_token,
        )
        groups = {}
        for contact in contacts:
            if public_data.merge_tag not in (contact.get("relationships") or []):
                continue
            key = (contact["first_name"], contact["last_name"])
            groups.setdefault(key, []).append(contact)
        for group in groups.values():
            if len(group) < 2:
                continue
            group = sorted(group, key=lambda contact: contact["contact_id"])
            relationships = sorted(
                {
                    relationship
                    for contact in group
                    for relationship in contact.get("relationships") or []
                }
            )
            apis.phone.update_contact(
                contact_id=group[0]["contact_id"],
                relationships=relationships,
                access_token=access_token,
            )
            for contact in group[1:]:
                apis.phone.delete_contact(
                    contact_id=contact["contact_id"],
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
        # assert only phone contacts changed.
        test.case(models.changed_model_names(), "==", {"phone.Contact"})
        added_contacts, updated_contacts, removed_contacts = models.changed_records("phone.Contact")
        test.case(len(added_contacts), "==", 0)
        test.case(set_of(updated_contacts, "id"), "==", set(private_data.kept_contact_ids))
        test.case(set_of(removed_contacts, "id"), "==", set(private_data.removed_contact_ids))
        # assert merged relationships are exact.
        test.case(
            {
                contact.id: sorted(contact.relationships)
                for contact in updated_contacts
            },
            "==",
            {int(key): value for key, value in private_data.expected_relationships.items()},
        )
        # assert only relationships changed on kept contacts.
        changed_fields = set().union(
            *[
                (models.changed_field_names("phone.Contact", contact_id) or set())
                for contact_id in private_data.kept_contact_ids
            ]
        )
        test.case(changed_fields, "all in", ["relationships"], allow_left_empty=True)
        # assert the tagged non-duplicate decoy was not touched.
        test.case(
            models.changed_field_names("phone.Contact", private_data.decoy_contact_id),
            "is_falsy",
        )

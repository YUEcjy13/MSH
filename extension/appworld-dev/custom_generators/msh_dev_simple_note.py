# ruff: noqa: F403, F405
"""B2 pilot: a new same-app multi-constraint task template.

This module lives in the isolated AppWorld 0.2.0 development copy only.  It is
not part of the official benchmark and must not be mixed with official test
tasks.  The task asks the agent to find all Simple Notes carrying a source tag,
add a new tag to each of them, and unpin them, while leaving every other note
untouched.  It exercises filtering, bulk updates, and negative-side-effect
checking.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("9a1c4e2")
class L9a1c4e2(BaseTaskGenerator):
    """For every Simple Note tagged "{source_tag}", add the tag "{new_tag}" and unpin it. Do not modify any other note."""

    required_apps: tuple[str, ...] = ("simple_note",)
    # Keep the pilot task self-contained: admin is added by Task.model_collection.
    allowed_apps: tuple[str, ...] = ("simple_note", "supervisor", "api_docs")
    idea_by: tuple[AUTHOR] = ("harsh",)
    config_by: tuple[AUTHOR] = ("harsh",)
    code_by: tuple[AUTHOR] = ("harsh",)
    config_complete: bool = True
    code_complete: bool = True
    review_complete: bool = True
    difficulty: int = 1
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
        """Select a tag family and record the expected post-state."""
        source_tag = self.rolling_get(["quotes"])
        new_tag = self.rolling_get(["archive-2025", "archive-2026", "archive-2027"])
        simple_note_user = models.simple_note.User.find_from(main_user)
        notes = list(simple_note_user.notes)
        target_notes = [
            note for note in notes if source_tag in {tag.lower() for tag in (note.tags or [])}
        ]
        non_target_notes = [note for note in notes if note not in target_notes]
        if len(target_notes) < 2:
            yield Fail(1)
            return
        if len(non_target_notes) < 2:
            yield Fail(2)
            return
        if any(new_tag in (note.tags or []) for note in target_notes):
            yield Fail(3)
            return
        if not any(note.pinned for note in target_notes):
            yield Fail(4)
            return
        target_note_ids = [note.id for note in target_notes]
        target_tags = [[*(note.tags or []), new_tag] for note in target_notes]
        data.public = Munch(source_tag=source_tag, new_tag=new_tag)
        data.private = Munch(
            target_note_ids=target_note_ids,
            target_tags=target_tags,
        )
        data.instruction_template = (
            'For every Simple Note tagged "{source_tag}", add the tag "{new_tag}" '
            "and unpin it. Do not modify any other note."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find matching notes and update each one exactly once."""
        access_token = apis.simple_note.access_token_from(main_user)
        matching_notes = find_all_from_pages(
            apis.simple_note.search_notes,
            access_token=access_token,
            tags=[public_data.source_tag],
            page_limit=20,
        )
        for matching_note in matching_notes:
            note = apis.simple_note.show_note(
                note_id=matching_note.note_id,
                access_token=access_token,
            )
            tags = list(note.tags or [])
            if public_data.new_tag not in tags:
                tags.append(public_data.new_tag)
            apis.simple_note.update_note(
                note_id=note.note_id,
                tags=tags,
                pinned=False,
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
        # assert model changes match simple_note.Note.
        test.case(models.changed_model_names(), "==", {"simple_note.Note"})
        # obtain added, updated, removed simple_note.Note records and assert only updates.
        added_notes, updated_notes, removed_notes = models.changed_records("simple_note.Note")
        test.case(len(added_notes), "==", 0)
        test.case(len(removed_notes), "==", 0)
        # assert the updated note ids match the private target ids.
        expected_ids = set(private_data.target_note_ids)
        test.case(set_of(updated_notes, "id"), "==", expected_ids)
        # assert every target note has the expected tags, is unpinned, and has no other edits.
        for note_id, expected_tags in zip(
            private_data.target_note_ids, private_data.target_tags, strict=True
        ):
            note = models.end.simple_note.Note.by_id(note_id)
            test.case(note.tags, "==", expected_tags, ignore_order=True)
            test.case(note.pinned, "==", False)
            changed_fields = models.changed_field_names("simple_note.Note", note_id) or set()
            changed_fields.discard("updated_at")
            test.case(changed_fields, "all in", ["tags", "pinned"])

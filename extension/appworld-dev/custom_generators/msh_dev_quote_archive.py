# ruff: noqa: F403, F405
"""B2 pilot family 3: conditional tag replacement on pinned quote notes.

This family tests conditional filtering: only pinned notes carrying the source
tag are changed; unpinned notes with the same tag are explicit decoys.  It is a
development-only task family and is never mixed with official test tasks.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("4c8e2a7")
class L4c8e2a7(BaseTaskGenerator):
    """For every pinned Simple Note tagged "{source_tag}", replace that tag with "{new_tag}" and unpin it. Do not modify unpinned quote notes or any other note."""

    required_apps: tuple[str, ...] = ("simple_note",)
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
        """Select pinned quote notes and record the exact target tags."""
        source_tag = self.rolling_get(["quotes"])
        new_tag = self.rolling_get(["quotes-archived", "quotes-archive", "quotes-archived-2025"])
        simple_note_user = models.simple_note.User.find_from(main_user)
        notes = list(simple_note_user.notes)
        tagged_notes = [
            note for note in notes if source_tag in {tag.lower() for tag in (note.tags or [])}
        ]
        target_notes = [note for note in tagged_notes if note.pinned]
        unpinned_tagged_notes = [note for note in tagged_notes if not note.pinned]
        non_tagged_notes = [note for note in notes if note.id not in {note.id for note in tagged_notes}]
        # Base data may have only one pinned quote note.  Pin one more while
        # keeping at least one unpinned quote note as a decoy.
        while len(target_notes) < 2 and len(unpinned_tagged_notes) > 1:
            promoted_note = unpinned_tagged_notes.pop(0)
            promoted_note.pinned = True
            promoted_note.save()
            target_notes.append(promoted_note)
        if len(target_notes) < 2:
            yield Fail(1)
            return
        if len(unpinned_tagged_notes) < 1:
            yield Fail(2)
            return
        if len(non_tagged_notes) < 2:
            yield Fail(3)
            return
        if any(new_tag in (note.tags or []) for note in target_notes):
            yield Fail(4)
            return
        target_note_ids = [note.id for note in target_notes]
        target_tags = [
            [new_tag if tag.lower() == source_tag else tag for tag in (note.tags or [])]
            for note in target_notes
        ]
        data.public = Munch(source_tag=source_tag, new_tag=new_tag)
        data.private = Munch(target_note_ids=target_note_ids, target_tags=target_tags)
        data.instruction_template = (
            'For every pinned Simple Note tagged "{source_tag}", replace that tag '
            'with "{new_tag}" and unpin it. Do not modify unpinned quote notes '
            "or any other note."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find pinned notes with the source tag and replace only that tag."""
        access_token = apis.simple_note.access_token_from(main_user)
        matching_notes = find_all_from_pages(
            apis.simple_note.search_notes,
            access_token=access_token,
            tags=[public_data.source_tag],
            page_limit=20,
        )
        for matching_note in matching_notes:
            if not matching_note.pinned:
                continue
            note = apis.simple_note.show_note(
                note_id=matching_note.note_id,
                access_token=access_token,
            )
            tags = [
                public_data.new_tag if tag.lower() == public_data.source_tag else tag
                for tag in (note.tags or [])
            ]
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
        # assert only Simple Notes changed.
        test.case(models.changed_model_names(), "==", {"simple_note.Note"})
        # assert no notes were added or removed.
        added_notes, updated_notes, removed_notes = models.changed_records("simple_note.Note")
        test.case(len(added_notes), "==", 0)
        test.case(len(removed_notes), "==", 0)
        # assert exactly the pinned target notes were updated.
        test.case(set_of(updated_notes, "id"), "==", set(private_data.target_note_ids))
        # assert each target has the replacement tag and is unpinned, with no other edits.
        for note_id, expected_tags in zip(
            private_data.target_note_ids, private_data.target_tags, strict=True
        ):
            note = models.end.simple_note.Note.by_id(note_id)
            test.case(note.tags, "==", expected_tags, ignore_order=True)
            test.case(note.pinned, "==", False)
            changed_fields = models.changed_field_names("simple_note.Note", note_id) or set()
            changed_fields.discard("updated_at")
            test.case(changed_fields, "all in", ["tags", "pinned"], allow_left_empty=True)

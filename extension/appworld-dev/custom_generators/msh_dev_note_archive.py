# ruff: noqa: F403, F405
"""B2 pilot family 4: multi-stage archive of unpinned quote notes.

The task combines bulk content updates with creation of a new index note.  It
is intentionally different from the tag-only and backup families: the agent
must update several notes and then create one derived state object.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("5e3a9d2")
class L5e3a9d2(BaseTaskGenerator):
    """For every unpinned Simple Note tagged "{source_tag}", append "Archived: {archive_date}" and create a new note titled "{archive_title}" listing their titles. Do not modify pinned quote notes or any other note."""

    required_apps: tuple[str, ...] = ("simple_note",)
    allowed_apps: tuple[str, ...] = ("simple_note", "supervisor", "api_docs")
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
        """Select unpinned quote notes and construct the expected archive note."""
        source_tag = self.rolling_get(["quotes"])
        archive_date = DateTime.now().to_date_string()
        archive_title = f"Quote Archive {archive_date} {random.randint(1000, 9999)}"
        simple_note_user = models.simple_note.User.find_from(main_user)
        notes = list(simple_note_user.notes)
        tagged_notes = [
            note for note in notes if source_tag in {tag.lower() for tag in (note.tags or [])}
        ]
        target_notes = sorted(
            [note for note in tagged_notes if not note.pinned], key=lambda note: note.id
        )
        pinned_tagged_notes = [note for note in tagged_notes if note.pinned]
        non_tagged_notes = [
            note for note in notes if note.id not in {note.id for note in tagged_notes}
        ]
        if len(target_notes) < 2:
            yield Fail(1)
            return
        if len(pinned_tagged_notes) < 1:
            yield Fail(2)
            return
        if len(non_tagged_notes) < 2:
            yield Fail(3)
            return
        if models.simple_note.Note.find_one(
            user_id=simple_note_user.id, title=archive_title
        ):
            yield Fail(4)
            return
        expected_contents = [
            f"{note.content}\nArchived: {archive_date}" for note in target_notes
        ]
        data.public = Munch(
            source_tag=source_tag,
            archive_date=archive_date,
            archive_title=archive_title,
        )
        data.private = Munch(
            target_note_ids=[note.id for note in target_notes],
            expected_contents=expected_contents,
            archive_content="\n".join(sorted(note.title for note in target_notes)),
        )
        data.instruction_template = (
            'For every unpinned Simple Note tagged "{source_tag}", append '
            '"Archived: {archive_date}" and create a new note titled '
            '"{archive_title}" listing their titles sorted alphabetically, one per '
            'line. Do not modify pinned quote '
            "notes or any other note."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Append an archive line to each target and create the index note."""
        access_token = apis.simple_note.access_token_from(main_user)
        matching_notes = find_all_from_pages(
            apis.simple_note.search_notes,
            access_token=access_token,
            tags=[public_data.source_tag],
            page_limit=20,
        )
        targets = sorted(
            [note for note in matching_notes if not note.pinned],
            key=lambda note: note.note_id,
        )
        titles = []
        for target in targets:
            note = apis.simple_note.show_note(
                note_id=target.note_id,
                access_token=access_token,
            )
            apis.simple_note.add_content_to_note(
                note_id=note.note_id,
                append_or_prepend="append",
                added_content=f"Archived: {public_data.archive_date}",
                access_token=access_token,
            )
            titles.append(note.title)
        apis.simple_note.create_note(
            title=public_data.archive_title,
            content="\n".join(sorted(titles)),
            tags=[],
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
        # assert exactly one index note was added and none were removed.
        added_notes, updated_notes, removed_notes = models.changed_records("simple_note.Note")
        test.case(len(added_notes), "==", 1)
        test.case(len(removed_notes), "==", 0)
        test.case(set_of(updated_notes, "id"), "==", set(private_data.target_note_ids))
        # assert the new index note has exactly the expected title and content.
        archive_note = models.end.simple_note.Note.find_one(
            title=public_data.archive_title
        )
        test.case(archive_note.content, "==", private_data.archive_content)
        test.case(archive_note.tags, "==", [])
        test.case(archive_note.pinned, "==", False)
        # assert every target note has the appended line and no other edits.
        for note_id, expected_content in zip(
            private_data.target_note_ids, private_data.expected_contents, strict=True
        ):
            note = models.end.simple_note.Note.by_id(note_id)
            test.case(note.content, "==", expected_content)
            test.case(note.pinned, "==", False)
            changed_fields = models.changed_field_names("simple_note.Note", note_id) or set()
            changed_fields.discard("updated_at")
            test.case(changed_fields, "all in", ["content"], allow_left_empty=True)

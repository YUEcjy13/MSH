# ruff: noqa: F403, F405
"""B2 pilot family 2: a cross-app Simple Note -> File System backup task.

The task asks the agent to read all Simple Notes carrying a source tag, create
one deterministic backup file per note in the file system, and unpin the
source notes.  It exercises cross-app dependency, file creation, and negative
side-effect checking.  Development-only; never use official test tasks here.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("7b2d9f1")
class L7b2d9f1(BaseTaskGenerator):
    """For every Simple Note tagged "{source_tag}", save a backup at "{backup_directory}<note_id>.txt" with its title on the first line and content on the following lines, then unpin the note. Do not modify any other note or file."""

    required_apps: tuple[str, ...] = ("file_system", "simple_note")
    allowed_apps: tuple[str, ...] = (
        "file_system",
        "simple_note",
        "supervisor",
        "api_docs",
    )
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
        """Select quote notes and record the expected backup files."""
        source_tag = self.rolling_get(["quotes"])
        simple_note_user = models.simple_note.User.find_from(main_user)
        notes = list(simple_note_user.notes)
        target_notes = [
            note for note in notes if source_tag in {tag.lower() for tag in (note.tags or [])}
        ]
        non_target_notes = [note for note in notes if note.id not in {note.id for note in target_notes}]
        if len(target_notes) < 2:
            yield Fail(1)
            return
        if len(non_target_notes) < 2:
            yield Fail(2)
            return
        file_system_user = models.file_system.User.find_from(main_user)
        backup_directory = f"~/note_backups_{random.randint(1000, 9999)}/"
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=backup_directory
        ):
            yield Fail(3)
            return
        data.public = Munch(source_tag=source_tag, backup_directory=backup_directory)
        data.private = Munch(
            target_note_ids=[note.id for note in target_notes],
            target_tags=[list(note.tags or []) for note in target_notes],
            backup_file_paths=[
                f"{backup_directory}{note.id}.txt" for note in target_notes
            ],
            backup_contents=[
                f"{note.title}\n{note.content}" for note in target_notes
            ],
        )
        data.instruction_template = (
            'For every Simple Note tagged "{source_tag}", save a backup at '
            '"{backup_directory}<note_id>.txt" with its title on the first line '
            "and content on the following lines, then unpin the note. "
            "Do not modify any other note or file."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Create one backup file per matching note and unpin each note."""
        simple_note_access_token = apis.simple_note.access_token_from(main_user)
        file_system_access_token = apis.file_system.access_token_from(main_user)
        apis.file_system.create_directory(
            directory_path=public_data.backup_directory,
            recursive=True,
            allow_if_exists=False,
            access_token=file_system_access_token,
        )
        matching_notes = find_all_from_pages(
            apis.simple_note.search_notes,
            access_token=simple_note_access_token,
            tags=[public_data.source_tag],
            page_limit=20,
        )
        for matching_note in matching_notes:
            note = apis.simple_note.show_note(
                note_id=matching_note.note_id,
                access_token=simple_note_access_token,
            )
            apis.file_system.create_file(
                file_path=f"{public_data.backup_directory}{note.note_id}.txt",
                content=f"{note.title}\n{note.content}",
                overwrite=False,
                access_token=file_system_access_token,
            )
            apis.simple_note.update_note(
                note_id=note.note_id,
                pinned=False,
                access_token=simple_note_access_token,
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
        # assert only the expected model families changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.Directory", "file_system.File", "simple_note.Note"},
        )
        # assert exactly the expected backup files were added.
        added_files, _, removed_files = models.changed_records("file_system.File")
        test.case(len(removed_files), "==", 0)
        test.case(set_of(added_files, "tilde_path"), "==", set(private_data.backup_file_paths))
        # assert every backup file has exactly the expected content.
        for file_path, expected_content in zip(
            private_data.backup_file_paths, private_data.backup_contents, strict=True
        ):
            backup_file = models.end.file_system.File.find_one(tilde_path=file_path)
            test.case(
                backup_file.content.rstrip("\n"),
                "==",
                expected_content.rstrip("\n"),
            )
        # assert exactly the target notes were updated and remain otherwise unchanged.
        added_notes, updated_notes, removed_notes = models.changed_records("simple_note.Note")
        test.case(len(added_notes), "==", 0)
        test.case(len(removed_notes), "==", 0)
        test.case(set_of(updated_notes, "id"), "==", set(private_data.target_note_ids))
        for note_id, expected_tags in zip(
            private_data.target_note_ids, private_data.target_tags, strict=True
        ):
            note = models.end.simple_note.Note.by_id(note_id)
            test.case(note.tags, "==", expected_tags, ignore_order=True)
            test.case(note.pinned, "==", False)
            changed_fields = models.changed_field_names("simple_note.Note", note_id) or set()
            changed_fields.discard("updated_at")
            test.case(changed_fields, "all in", ["pinned"], allow_left_empty=True)

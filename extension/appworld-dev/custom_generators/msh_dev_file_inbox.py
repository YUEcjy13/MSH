# ruff: noqa: F403, F405
"""B2 pilot family 6: organize a file-system inbox and write an index.

The task asks the agent to distinguish loose files from files already inside a
subdirectory, move the loose files into extension-named folders, and create a
sorted index.  It is an extension-only scenario and does not reuse the official
bill/photo/file-prefix templates.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("e2f4b8a")
class Le2f4b8a(BaseTaskGenerator):
    """Organize the loose files directly inside "{inbox_directory}" in my file system: move each file into a subdirectory named after its lowercase extension without the dot (e.g., "report.txt" -> "txt/report.txt"), and create "{index_path}" listing the moved files as "<extension>/<filename>", one per line, sorted alphabetically. Leave files already in subdirectories unchanged and do not change any file contents."""

    required_apps: tuple[str, ...] = ("file_system",)
    allowed_apps: tuple[str, ...] = ("file_system", "supervisor", "api_docs")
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
        """Create a controlled inbox with loose files and one nested decoy file."""
        suffix = random.randint(1000, 9999)
        inbox_directory = f"~/inbox_{suffix}/"
        index_path = f"{inbox_directory}index.txt"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=inbox_directory
        ):
            yield Fail(2)
            return
        if models.file_system.File.find_one(
            user_id=file_system_user.id, tilde_path=index_path
        ):
            yield Fail(3)
            return
        loose_files = {
            f"{inbox_directory}alpha.txt": "alpha content",
            f"{inbox_directory}beta.csv": "name,value\nbeta,2\n",
            f"{inbox_directory}gamma.txt": "gamma content",
            f"{inbox_directory}delta.csv": "name,value\ndelta,4\n",
        }
        kept_file_path = f"{inbox_directory}archive/keep.txt"
        kept_file_content = "nested keep file"
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=kept_file_path,
            content=kept_file_content,
            overwrite=True,
        )
        for file_path, content in loose_files.items():
            create.file_system_file(
                user_email_address=file_system_user.email,
                file_path=file_path,
                content=content,
                overwrite=True,
            )
        target_file_paths = [
            f"{inbox_directory}{file_path.rsplit('.', 1)[1].lower()}/"
            f"{file_path.rsplit('/', 1)[1]}"
            for file_path in loose_files
        ]
        index_lines = sorted(
            f"{file_path.rsplit('.', 1)[1].lower()}/{file_path.rsplit('/', 1)[1]}"
            for file_path in loose_files
        )
        data.public = Munch(
            inbox_directory=inbox_directory,
            index_path=index_path,
        )
        data.private = Munch(
            original_file_paths=list(loose_files),
            target_file_paths=target_file_paths,
            target_file_contents=list(loose_files.values()),
            index_path=index_path,
            index_content="\n".join(index_lines),
            kept_file_path=kept_file_path,
            kept_file_content=kept_file_content,
        )
        data.instruction_template = (
            'Organize the loose files directly inside "{inbox_directory}" in my file '
            "system: move each file into a subdirectory named after its lowercase "
            'extension without the dot (e.g., "report.txt" -> "txt/report.txt"), and '
            'create "{index_path}" listing the moved files as "<extension>/<filename>", '
            "one per line, sorted alphabetically. Leave files already in subdirectories "
            "unchanged and do not change any file contents."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Move each loose file by extension and write the sorted index."""
        access_token = apis.file_system.access_token_from(main_user)
        loose_paths = apis.file_system.show_directory(
            directory_path=public_data.inbox_directory,
            entry_type="files",
            recursive=False,
            access_token=access_token,
        )
        index_lines = []
        for source_path in loose_paths:
            file_name = source_path.rsplit("/", 1)[1]
            extension = file_name.rsplit(".", 1)[1].lower()
            destination_path = (
                f"{public_data.inbox_directory}{extension}/{file_name}"
            )
            apis.file_system.move_file(
                source_file_path=source_path,
                destination_file_path=destination_path,
                access_token=access_token,
            )
            index_lines.append(f"{extension}/{file_name}")
        apis.file_system.create_file(
            file_path=public_data.index_path,
            content="\n".join(sorted(index_lines)),
            overwrite=False,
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
        """
        - assert only file-system directories and files changed.
        - assert the moved files and the index were added, and originals removed.
        - assert every moved file has exactly its original content.
        - assert the index content is exact and sorted.
        - assert the nested file was not touched.
        """
        # assert only file-system directories and files changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.Directory", "file_system.File"},
        )
        # assert the moved files and the index were added, and originals removed.
        added_files, updated_files, removed_files = models.changed_records("file_system.File")
        test.case(len(updated_files), "==", 0)
        expected_added_paths = set(private_data.target_file_paths) | {private_data.index_path}
        test.case(set_of(added_files, "tilde_path"), "==", expected_added_paths)
        test.case(
            set_of(removed_files, "tilde_path"), "==", set(private_data.original_file_paths)
        )
        # assert every moved file has exactly its original content.
        for target_path, expected_content in zip(
            private_data.target_file_paths,
            private_data.target_file_contents,
            strict=True,
        ):
            target_file = models.end.file_system.File.find_one(tilde_path=target_path)
            test.case(target_file.content, "==", expected_content)
        # assert the index content is exact and sorted.
        index_file = models.end.file_system.File.find_one(
            tilde_path=private_data.index_path
        )
        test.case(
            index_file.content.rstrip("\n"),
            "==",
            private_data.index_content.rstrip("\n"),
        )
        # assert the nested file was not touched.
        kept_file = models.end.file_system.File.find_one(
            tilde_path=private_data.kept_file_path
        )
        test.case(kept_file.content, "==", private_data.kept_file_content)

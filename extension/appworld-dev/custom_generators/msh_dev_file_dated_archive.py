# ruff: noqa: F403, F405
"""B2 15-family pilot: archive dated text logs by year.

Time/naming family.  Loose files matching "<name>-YYYY-MM-DD.txt" are moved
into year folders and indexed; unrelated and nested files are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("f3b7d2a")
class Lf3b7d2a(BaseTaskGenerator):
    """In my file system, move each file directly inside "{log_directory}" whose name matches "<name>-YYYY-MM-DD.txt" into the year subdirectory "{log_directory}<YYYY>/". Create "{index_path}" listing the moved files as "<YYYY>/<filename>", one per line, sorted alphabetically. Leave files that do not match that pattern and files already inside subdirectories unchanged. Do not change any file contents."""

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
        """Create a controlled dated-log directory with decoys."""
        suffix = random.randint(1000, 9999)
        log_directory = f"~/dated_logs_{suffix}/"
        index_path = f"{log_directory}index.txt"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=log_directory
        ):
            yield Fail(2)
            return
        dated_files = {
            "service-2022-11-03.txt": "service log 2022-11-03",
            "worker-2023-01-15.txt": "worker log 2023-01-15",
            "service-2023-02-20.txt": "service log 2023-02-20",
            "api-2023-02-20.txt": "api log 2023-02-20",
            "worker-2022-12-31.txt": "worker log 2022-12-31",
        }
        decoy_path = f"{log_directory}notes.txt"
        nested_path = f"{log_directory}archive/old-2021-01-01.txt"
        decoy_content = "unrelated notes"
        nested_content = "nested old log"
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=decoy_path,
            content=decoy_content,
            overwrite=True,
        )
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=nested_path,
            content=nested_content,
            overwrite=True,
        )
        for file_path, content in dated_files.items():
            create.file_system_file(
                user_email_address=file_system_user.email,
                file_path=f"{log_directory}{file_path}",
                content=content,
                overwrite=True,
            )
        target_paths = []
        index_lines = []
        for file_path in dated_files:
            year = file_path.rsplit("-", 2)[0].rsplit("-", 1)[-1]
            target_path = f"{log_directory}{year}/{file_path}"
            target_paths.append(target_path)
            index_lines.append(f"{year}/{file_path}")
        data.public = Munch(log_directory=log_directory, index_path=index_path)
        data.private = Munch(
            original_paths=[f"{log_directory}{file_path}" for file_path in dated_files],
            target_paths=target_paths,
            target_contents=list(dated_files.values()),
            index_path=index_path,
            index_content="\n".join(sorted(index_lines)),
            decoy_path=decoy_path,
            decoy_content=decoy_content,
            nested_path=nested_path,
            nested_content=nested_content,
        )
        data.instruction_template = (
            'In my file system, move each file directly inside "{log_directory}" '
            'whose name matches "<name>-YYYY-MM-DD.txt" into the year subdirectory '
            '"{log_directory}<YYYY>/". Create "{index_path}" listing the moved files '
            'as "<YYYY>/<filename>", one per line, sorted alphabetically. Leave files '
            "that do not match that pattern and files already inside subdirectories "
            "unchanged. Do not change any file contents."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Move date-stamped files into year directories and write the index."""
        access_token = apis.file_system.access_token_from(main_user)
        paths = apis.file_system.show_directory(
            directory_path=public_data.log_directory,
            entry_type="files",
            recursive=False,
            access_token=access_token,
        )
        index_lines = []
        for source_path in paths:
            file_name = source_path.rsplit("/", 1)[1]
            match = re.match(r"^.+?-(\d{4})-\d{2}-\d{2}\.txt$", file_name)
            if not match:
                continue
            year = match.group(1)
            destination_path = f"{public_data.log_directory}{year}/{file_name}"
            apis.file_system.move_file(
                source_file_path=source_path,
                destination_file_path=destination_path,
                access_token=access_token,
            )
            index_lines.append(f"{year}/{file_name}")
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
        # assert only file-system directories and files changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.Directory", "file_system.File"},
        )
        added_files, updated_files, removed_files = models.changed_records("file_system.File")
        test.case(len(updated_files), "==", 0)
        test.case(
            set_of(added_files, "tilde_path"),
            "==",
            set(private_data.target_paths) | {private_data.index_path},
        )
        test.case(set_of(removed_files, "tilde_path"), "==", set(private_data.original_paths))
        # assert exact contents.
        for target_path, expected_content in zip(
            private_data.target_paths, private_data.target_contents, strict=True
        ):
            test.case(
                models.end.file_system.File.find_one(tilde_path=target_path).content,
                "==",
                expected_content,
            )
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.index_path
            ).content.rstrip("\n"),
            "==",
            private_data.index_content.rstrip("\n"),
        )
        # assert decoys are untouched.
        test.case(
            models.end.file_system.File.find_one(tilde_path=private_data.decoy_path).content,
            "==",
            private_data.decoy_content,
        )
        test.case(
            models.end.file_system.File.find_one(tilde_path=private_data.nested_path).content,
            "==",
            private_data.nested_content,
        )

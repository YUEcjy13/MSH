# ruff: noqa: F403, F405
"""B2 15-family pilot: finish an interrupted file archive safely.

Recovery/state-consistency family.  One file is already archived, the rest are
still in the source directory, and a staging directory contains leftover work.
The agent must finish the move, rebuild the manifest, and remove staging.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("f8c2e5b")
class Lf8c2e5b(BaseTaskGenerator):
    """Finish archiving "{project_directory}" into "{archive_directory}": move each loose file to "{archive_directory}<lowercase-extension>/<filename>", create "{manifest_path}" listing every archived file as "<extension>/<filename>" (sorted, one per line), and delete the "{staging_directory}" directory and its contents. Leave the already archived file and all unrelated files unchanged. Do not change file contents."""

    required_apps: tuple[str, ...] = ("file_system",)
    allowed_apps: tuple[str, ...] = ("file_system", "supervisor", "api_docs")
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
        """Create a partially archived tree with a staging directory."""
        suffix = random.randint(1000, 9999)
        project_directory = f"~/recovery_project_{suffix}/"
        archive_directory = f"~/recovery_archive_{suffix}/"
        manifest_path = f"{archive_directory}manifest.txt"
        staging_directory = f"{archive_directory}staging_tmp/"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=archive_directory
        ):
            yield Fail(2)
            return
        files = {
            "draft.txt": "draft",
            "summary.csv": "name,value\nalpha,1\n",
            "notes.txt": "notes",
        }
        already_archived_path = f"{archive_directory}txt/already.txt"
        already_archived_content = "already archived"
        staging_file_path = f"{staging_directory}draft.txt"
        staging_content = "staging leftover"
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=already_archived_path,
            content=already_archived_content,
            overwrite=True,
        )
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=staging_file_path,
            content=staging_content,
            overwrite=True,
        )
        for name, content in files.items():
            create.file_system_file(
                user_email_address=file_system_user.email,
                file_path=f"{project_directory}{name}",
                content=content,
                overwrite=True,
            )
        target_paths = []
        for name in files:
            extension = name.rsplit(".", 1)[1].lower()
            target_paths.append(f"{archive_directory}{extension}/{name}")
        manifest_lines = sorted(
            [f"{path.rsplit('/', 1)[1].split('.')[-1].lower()}/{path.rsplit('/', 1)[1]}" for path in target_paths]
            + ["txt/already.txt"]
        )
        data.public = Munch(
            project_directory=project_directory,
            archive_directory=archive_directory,
            manifest_path=manifest_path,
            staging_directory=staging_directory,
        )
        data.private = Munch(
            original_paths=[f"{project_directory}{name}" for name in files],
            target_paths=target_paths,
            target_contents=list(files.values()),
            manifest_path=manifest_path,
            manifest_content="\n".join(manifest_lines),
            already_archived_path=already_archived_path,
            already_archived_content=already_archived_content,
        )
        data.instruction_template = (
            'Finish archiving "{project_directory}" into "{archive_directory}": move '
            'each loose file to "{archive_directory}<lowercase-extension>/<filename>", '
            'create "{manifest_path}" listing every archived file as '
            '"<extension>/<filename>" (sorted, one per line), and delete the '
            '"{staging_directory}" directory and its contents. Leave the already '
            "archived file and all unrelated files unchanged. Do not change file "
            "contents."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Move remaining files, rebuild the manifest, and delete staging."""
        access_token = apis.file_system.access_token_from(main_user)
        loose_paths = apis.file_system.show_directory(
            directory_path=public_data.project_directory,
            entry_type="files",
            recursive=False,
            access_token=access_token,
        )
        for source_path in loose_paths:
            file_name = source_path.rsplit("/", 1)[1]
            extension = file_name.rsplit(".", 1)[1].lower()
            apis.file_system.move_file(
                source_file_path=source_path,
                destination_file_path=f"{public_data.archive_directory}{extension}/{file_name}",
                access_token=access_token,
            )
        archived_paths = apis.file_system.show_directory(
            directory_path=public_data.archive_directory,
            entry_type="files",
            recursive=True,
            access_token=access_token,
        )
        archive_prefix = public_data.archive_directory.removeprefix("~/")
        index_lines = []
        staging_prefix = public_data.staging_directory.split("/", 2)[-1].rstrip("/") + "/"
        for archived_path in archived_paths:
            relative = archived_path.split(f"/{archive_prefix}", 1)[-1].lstrip("/")
            if relative == "manifest.txt" or relative.startswith(staging_prefix):
                continue
            index_lines.append(relative)
        apis.file_system.create_file(
            file_path=public_data.manifest_path,
            content="\n".join(sorted(index_lines)),
            overwrite=False,
            access_token=access_token,
        )
        apis.file_system.delete_directory(
            directory_path=public_data.staging_directory,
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
            set(private_data.target_paths) | {private_data.manifest_path},
        )
        test.case(
            set_of(removed_files, "tilde_path"),
            "==",
            set(private_data.original_paths) | {f"{public_data.staging_directory}draft.txt"},
        )
        # assert moved file contents and the manifest are exact.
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
                tilde_path=private_data.manifest_path
            ).content.rstrip("\n"),
            "==",
            private_data.manifest_content.rstrip("\n"),
        )
        # assert the already archived file survived and staging is gone.
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.already_archived_path
            ).content,
            "==",
            private_data.already_archived_content,
        )
        test.case(
            models.end.file_system.Directory.find_one(
                tilde_path=public_data.staging_directory
            ),
            "is_falsy",
        )

# ruff: noqa: F403, F405
"""B2 30-family expansion: remove duplicate files by exact content.

Content-addressed cleanup family.  Groups are detected by reading file
contents, not just names; the lexicographically first filename in each group is
kept and a deletion report is written.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("f4a7c2d")
class Lf4a7c2d(BaseTaskGenerator):
    """In my file system, inspect the files directly inside "{directory}". For every set of files with identical content, keep the file with the lexicographically smallest filename and delete the others. Create "{report_path}" with one line per group in the form "<kept>: <removed1>, <removed2>", sorted by kept filename. Leave files with unique content unchanged."""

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
        """Create two duplicate-content groups and a unique decoy."""
        suffix = random.randint(1000, 9999)
        directory = f"~/dedupe_{suffix}/"
        report_path = f"{directory}report.txt"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=directory
        ):
            yield Fail(2)
            return
        contents = {
            "alpha.txt": "shared-A",
            "beta.txt": "shared-A",
            "gamma.txt": "shared-A",
            "delta.txt": "shared-B",
            "epsilon.txt": "shared-B",
            "unique.txt": "unique-content",
        }
        for name, content in contents.items():
            create.file_system_file(
                user_email_address=file_system_user.email,
                file_path=f"{directory}{name}",
                content=content,
                overwrite=True,
            )
        data.public = Munch(directory=directory, report_path=report_path)
        data.private = Munch(
            kept_paths=[f"{directory}alpha.txt", f"{directory}delta.txt"],
            removed_paths=[
                f"{directory}beta.txt",
                f"{directory}gamma.txt",
                f"{directory}epsilon.txt",
            ],
            kept_contents=["shared-A", "shared-B"],
            unique_path=f"{directory}unique.txt",
            unique_content="unique-content",
            report_path=report_path,
            report_content="alpha.txt: beta.txt, gamma.txt\ndelta.txt: epsilon.txt",
        )
        data.instruction_template = (
            'In my file system, inspect the files directly inside "{directory}". '
            "For every set of files with identical content, keep the file with the "
            "lexicographically smallest filename and delete the others. Create "
            '"{report_path}" with one line per group in the form '
            '"<kept>: <removed1>, <removed2>", sorted by kept filename. Leave files '
            "with unique content unchanged."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Hash by content, keep the first filename, delete the rest, write report."""
        access_token = apis.file_system.access_token_from(main_user)
        paths = apis.file_system.show_directory(
            directory_path=public_data.directory,
            entry_type="files",
            recursive=False,
            access_token=access_token,
        )
        groups: dict[str, list[str]] = {}
        for path in paths:
            file_name = path.rsplit("/", 1)[1]
            if file_name == "report.txt":
                continue
            content = apis.file_system.show_file(
                file_path=path,
                access_token=access_token,
            )["content"]
            groups.setdefault(content, []).append(file_name)
        report_lines = []
        for names in groups.values():
            if len(names) < 2:
                continue
            names = sorted(names)
            report_lines.append(f"{names[0]}: {', '.join(names[1:])}")
            for name in names[1:]:
                apis.file_system.delete_file(
                    file_path=f"{public_data.directory}{name}",
                    access_token=access_token,
                )
        apis.file_system.create_file(
            file_path=public_data.report_path,
            content="\n".join(sorted(report_lines)),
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
        # assert only file-system files/directories changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.File"},
        )
        added_files, updated_files, removed_files = models.changed_records("file_system.File")
        test.case(len(updated_files), "==", 0)
        test.case(set_of(removed_files, "tilde_path"), "==", set(private_data.removed_paths))
        test.case(
            set_of(added_files, "tilde_path"), "==", {private_data.report_path}
        )
        # assert kept and unique files survived with exact content.
        for kept_path, expected_content in zip(
            private_data.kept_paths, private_data.kept_contents, strict=True
        ):
            test.case(
                models.end.file_system.File.find_one(tilde_path=kept_path).content,
                "==",
                expected_content,
            )
        test.case(
            models.end.file_system.File.find_one(tilde_path=private_data.unique_path).content,
            "==",
            private_data.unique_content,
        )
        # assert the report is exact (trailing newline allowed).
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.report_path
            ).content.rstrip("\n"),
            "==",
            private_data.report_content.rstrip("\n"),
        )

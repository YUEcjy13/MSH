# ruff: noqa: F403, F405
"""B2 30-family expansion: rename files according to a manifest.

Cross-file reference family.  A CSV manifest is the source of truth; only
listed files are renamed, and the manifest itself is preserved.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("f6d9b4e")
class Lf6d9b4e(BaseTaskGenerator):
    """In my file system, read "{manifest_path}" and rename each listed file inside "{directory}" from its old name to its new name. The manifest has columns "old,new". Leave unlisted files and the manifest unchanged, and preserve file contents."""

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
        """Create source files, a manifest, and an unlisted decoy."""
        suffix = random.randint(1000, 9999)
        directory = f"~/imports_{suffix}/"
        manifest_path = f"{directory}rename_manifest.csv"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.Directory.find_one(
            user_id=file_system_user.id, tilde_path=directory
        ):
            yield Fail(2)
            return
        files = {
            "old_alpha.txt": "alpha content",
            "old_beta.txt": "beta content",
            "old_gamma.txt": "gamma content",
            "keep_me.txt": "do not rename",
        }
        mapping = {
            "old_alpha.txt": "final_alpha.txt",
            "old_beta.txt": "final_beta.txt",
            "old_gamma.txt": "final_gamma.txt",
        }
        for name, content in files.items():
            create.file_system_file(
                user_email_address=file_system_user.email,
                file_path=f"{directory}{name}",
                content=content,
                overwrite=True,
            )
        manifest_content = "old,new\n" + "\n".join(
            f"{old},{new}" for old, new in mapping.items()
        )
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=manifest_path,
            content=manifest_content,
            overwrite=True,
        )
        data.public = Munch(directory=directory, manifest_path=manifest_path)
        data.private = Munch(
            source_paths=[f"{directory}{old}" for old in mapping],
            target_paths=[f"{directory}{new}" for new in mapping.values()],
            target_contents=[files[old] for old in mapping],
            manifest_path=manifest_path,
            manifest_content=manifest_content,
            decoy_path=f"{directory}keep_me.txt",
            decoy_content=files["keep_me.txt"],
        )
        data.instruction_template = (
            'In my file system, read "{manifest_path}" and rename each listed file '
            'inside "{directory}" from its old name to its new name. The manifest '
            'has columns "old,new". Leave unlisted files and the manifest unchanged, '
            "and preserve file contents."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Parse manifest and move each old path to its new path."""
        access_token = apis.file_system.access_token_from(main_user)
        manifest = apis.file_system.show_file(
            file_path=public_data.manifest_path,
            access_token=access_token,
        )["content"]
        lines = [line for line in manifest.splitlines() if line.strip()]
        for line in lines[1:]:
            old_name, new_name = line.split(",", 1)
            apis.file_system.move_file(
                source_file_path=f"{public_data.directory}{old_name}",
                destination_file_path=f"{public_data.directory}{new_name}",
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
        # assert only files/directories changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.File"},
        )
        added, updated, removed = models.changed_records("file_system.File")
        test.case(len(updated), "==", 0)
        test.case(set_of(added, "tilde_path"), "==", set(private_data.target_paths))
        test.case(set_of(removed, "tilde_path"), "==", set(private_data.source_paths))
        # assert moved contents and decoy.
        for path, content in zip(
            private_data.target_paths, private_data.target_contents, strict=True
        ):
            test.case(
                models.end.file_system.File.find_one(tilde_path=path).content,
                "==",
                content,
            )
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.decoy_path
            ).content,
            "==",
            private_data.decoy_content,
        )
        # assert manifest unchanged.
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.manifest_path
            ).content,
            "==",
            private_data.manifest_content,
        )

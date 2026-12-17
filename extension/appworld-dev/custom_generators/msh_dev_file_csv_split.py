# ruff: noqa: F403, F405
"""B2 30-family expansion: split a CSV by region and total it.

Data-transformation family.  The agent must parse a CSV, preserve row order in
per-region files, and compute numeric totals without touching the source.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("f5c8a3d")
class Lf5c8a3d(BaseTaskGenerator):
    """In my file system, split "{source_path}" into one CSV per region at "{output_directory}<region>.csv", preserving the header and original row order. Create "{totals_path}" with one line per region in the form "<region>: <total>", sorted alphabetically by region. Leave the source file unchanged."""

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
        """Create a controlled CSV with multiple regions and rows."""
        suffix = random.randint(1000, 9999)
        source_path = f"~/sales_{suffix}/combined.csv"
        output_directory = f"~/sales_{suffix}/by_region/"
        totals_path = f"~/sales_{suffix}/totals.txt"
        file_system_user = models.file_system.User.find_from(main_user)
        if file_system_user is None:
            yield Fail(1)
            return
        if models.file_system.File.find_one(
            user_id=file_system_user.id, tilde_path=source_path
        ):
            yield Fail(2)
            return
        rows = [
            ("North", "Widget", "10"),
            ("South", "Gadget", "20"),
            ("North", "Widget", "5"),
            ("East", "Thing", "7"),
            ("South", "Gadget", "3"),
        ]
        source_content = "region,product,amount\n" + "\n".join(
            ",".join(row) for row in rows
        )
        create.file_system_file(
            user_email_address=file_system_user.email,
            file_path=source_path,
            content=source_content,
            overwrite=True,
        )
        regions = sorted({row[0] for row in rows})
        target_paths = [f"{output_directory}{region}.csv" for region in regions]
        target_contents = []
        for region in regions:
            target_contents.append(
                "region,product,amount\n"
                + "\n".join(
                    ",".join(row) for row in rows if row[0] == region
                )
            )
        totals = {
            region: sum(int(row[2]) for row in rows if row[0] == region)
            for region in regions
        }
        data.public = Munch(
            source_path=source_path,
            output_directory=output_directory,
            totals_path=totals_path,
        )
        data.private = Munch(
            source_path=source_path,
            source_content=source_content,
            target_paths=target_paths,
            target_contents=target_contents,
            totals_path=totals_path,
            totals_content="\n".join(f"{region}: {totals[region]}" for region in regions),
        )
        data.instruction_template = (
            'In my file system, split "{source_path}" into one CSV per region at '
            '"{output_directory}<region>.csv", preserving the header and original '
            'row order. Create "{totals_path}" with one line per region in the form '
            '"<region>: <total>", sorted alphabetically by region. Leave the source '
            "file unchanged."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Parse the CSV, write regional files and numeric totals."""
        access_token = apis.file_system.access_token_from(main_user)
        source = apis.file_system.show_file(
            file_path=public_data.source_path,
            access_token=access_token,
        )["content"]
        rows = [line.split(",") for line in source.splitlines()]
        header, data_rows = rows[0], rows[1:]
        grouped: dict[str, list[list[str]]] = {}
        for row in data_rows:
            grouped.setdefault(row[0], []).append(row)
        totals = {}
        for region in sorted(grouped):
            content = ",".join(header) + "\n" + "\n".join(
                ",".join(row) for row in grouped[region]
            )
            apis.file_system.create_file(
                file_path=f"{public_data.output_directory}{region}.csv",
                content=content,
                overwrite=False,
                access_token=access_token,
            )
            totals[region] = sum(int(row[2]) for row in grouped[region])
        apis.file_system.create_file(
            file_path=public_data.totals_path,
            content="\n".join(f"{region}: {totals[region]}" for region in sorted(totals)),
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
        # assert only files changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"file_system.File", "file_system.Directory"},
        )
        added, updated, removed = models.changed_records("file_system.File")
        test.case(len(updated), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(
            set_of(added, "tilde_path"),
            "==",
            set(private_data.target_paths) | {private_data.totals_path},
        )
        # assert regional contents are exact.
        for path, content in zip(
            private_data.target_paths, private_data.target_contents, strict=True
        ):
            test.case(
                models.end.file_system.File.find_one(tilde_path=path).content.rstrip("\n"),
                "==",
                content.rstrip("\n"),
            )
        # assert totals and source are exact.
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.totals_path
            ).content.rstrip("\n"),
            "==",
            private_data.totals_content.rstrip("\n"),
        )
        test.case(
            models.end.file_system.File.find_one(
                tilde_path=private_data.source_path
            ).content,
            "==",
            private_data.source_content,
        )

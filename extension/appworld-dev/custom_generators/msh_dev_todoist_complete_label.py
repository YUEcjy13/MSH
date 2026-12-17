# ruff: noqa: F403, F405
"""B2 30-family expansion: complete labeled Todoist tasks.

State-transition family.  Only tasks in one project carrying one label are
completed; unlabeled and completed decoys remain unchanged.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("t5a2c7e")
class Lt5a2c7e(BaseTaskGenerator):
    """In my Todoist project "{project_name}", mark every incomplete task carrying the label "{label_name}" as completed. Do not modify tasks without that label or tasks in other projects."""

    required_apps: tuple[str, ...] = ("todoist",)
    allowed_apps: tuple[str, ...] = ("todoist", "supervisor", "api_docs")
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
        """Create labeled targets and unlabeled decoys."""
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        label_name = f"msh-complete-{random.randint(1000, 9999)}"
        if any(label.name == label_name for label in todoist_user.labels):
            yield Fail(2)
            return
        projects = [p for p in todoist_user.projects if not p.is_inbox and not p.is_shared]
        random.shuffle(projects)
        if not projects:
            yield Fail(3)
            return
        project = projects[0]
        sections = sorted(project.sections, key=lambda section: section.order_index)
        if not sections:
            yield Fail(4)
            return
        section = sections[0]
        access_token = apis.todoist.access_token_from(todoist_user)
        label = apis.todoist.create_label(name=label_name, access_token=access_token)
        target_ids = []
        for index in range(2):
            task = apis.todoist.create_task(
                project_id=project.id,
                section_id=section.id,
                title=f"Complete me {index + 1}",
                access_token=access_token,
            )
            apis.todoist.add_label_to_task(
                task_id=task["task_id"], label_id=label["label_id"], access_token=access_token
            )
            target_ids.append(task["task_id"])
        for index in range(2):
            apis.todoist.create_task(
                project_id=project.id,
                section_id=section.id,
                title=f"Keep open {index + 1}",
                access_token=access_token,
            )
        data.public = Munch(project_name=project.name, label_name=label_name)
        data.private = Munch(target_task_ids=target_ids)
        data.instruction_template = (
            'In my Todoist project "{project_name}", mark every incomplete task '
            'carrying the label "{label_name}" as completed. Do not modify tasks '
            "without that label or tasks in other projects."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find labeled open tasks and complete them."""
        access_token = apis.todoist.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            query=public_data.project_name,
            page_limit=20,
            access_token=access_token,
        )
        project = next(p for p in projects if p.name == public_data.project_name)
        labels = find_all_from_pages(
            apis.todoist.search_labels,
            query=public_data.label_name,
            page_limit=20,
            access_token=access_token,
        )
        label = next(label_item for label_item in labels if label_item.name == public_data.label_name)
        groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            label_id=label.label_id,
            is_completed=False,
            access_token=access_token,
        )
        tasks = [
            task
            for group in groups["sections"]
            for task in group["tasks"]
        ] + groups["no_section_tasks"]
        for task in tasks:
            apis.todoist.update_task(
                task_id=task["task_id"],
                is_completed=True,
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
        # assert only Todoist tasks changed.
        test.case(models.changed_model_names(), "==", {"todoist.Task"})
        added, updated, removed = models.changed_records("todoist.Task")
        test.case(len(added), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.target_task_ids))
        test.case(
            {task.id: task.is_completed for task in updated},
            "==",
            {task_id: True for task_id in private_data.target_task_ids},
        )
        changed_fields = set().union(
            *[
                (models.changed_field_names("todoist.Task", task_id) or set())
                - {"updated_at"}
                for task_id in private_data.target_task_ids
            ]
        )
        test.case(changed_fields, "all in", ["is_completed"], allow_left_empty=True)

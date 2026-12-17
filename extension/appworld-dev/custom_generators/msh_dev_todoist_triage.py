# ruff: noqa: F403, F405
"""B2 30-family expansion: triage near-term Todoist tasks by priority.

Time/planning family.  Tasks due within a small window are escalated; later
and undated tasks are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("t2d5e8a")
class Lt2d5e8a(BaseTaskGenerator):
    """In my Todoist project "{project_name}", set the priority of every incomplete task due on or before {cutoff_date} to high. Do not change any due dates, completed tasks, or tasks due after that date."""

    required_apps: tuple[str, ...] = ("todoist",)
    allowed_apps: tuple[str, ...] = ("todoist", "supervisor", "api_docs")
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
        """Create tasks with near, far, and absent due dates."""
        today = DateTime.now()
        cutoff_date = today.add(days=3).to_date_string()
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        access_token = apis.todoist.access_token_from(todoist_user)
        projects = [project for project in todoist_user.projects if not project.is_inbox]
        random.shuffle(projects)
        for project in projects:
            if project.is_shared:
                continue
            sections = sorted(project.sections, key=lambda section: section.order_index)
            if not sections:
                continue
            section = sections[0]
            due_dates = [
                today.to_date_string(),
                today.add(days=2).to_date_string(),
                today.add(days=7).to_date_string(),
                today.add(days=10).to_date_string(),
                None,
            ]
            created_ids = []
            for index, due_date in enumerate(due_dates):
                response = apis.todoist.create_task(
                    project_id=project.id,
                    section_id=section.id,
                    title=f"Triage item {index + 1}",
                    description="",
                    due_date=due_date,
                    priority="medium",
                    access_token=access_token,
                )
                created_ids.append(response["task_id"])
            data.public = Munch(project_name=project.name, cutoff_date=cutoff_date)
            data.private = Munch(
                target_task_ids=created_ids[:2],
                target_titles=[f"Triage item {index + 1}" for index in range(2)],
            )
            data.instruction_template = (
                'In my Todoist project "{project_name}", set the priority of every '
                "incomplete task due on or before {cutoff_date} to high. Do not change "
                "any due dates, completed tasks, or tasks due after that date."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the project and escalate near-term tasks only."""
        access_token = apis.todoist.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            query=public_data.project_name,
            page_limit=20,
            access_token=access_token,
        )
        project = next(project for project in projects if project.name == public_data.project_name)
        task_groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            is_completed=False,
            access_token=access_token,
        )
        tasks = [
            task
            for task_group in task_groups["sections"]
            for task in task_group["tasks"]
        ] + task_groups["no_section_tasks"]
        for task in tasks:
            due_date = task.get("due_date")
            if due_date and str(due_date)[:10] <= public_data.cutoff_date:
                apis.todoist.update_task(
                    task_id=task["task_id"],
                    priority="high",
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
        added_tasks, updated_tasks, removed_tasks = models.changed_records("todoist.Task")
        test.case(len(added_tasks), "==", 0)
        test.case(len(removed_tasks), "==", 0)
        test.case(set_of(updated_tasks, "id"), "==", set(private_data.target_task_ids))
        test.case(
            {task.id: task.priority for task in updated_tasks},
            "==",
            {task_id: "high" for task_id in private_data.target_task_ids},
        )
        test.case(
            {task.id: task.title for task in updated_tasks},
            "==",
            dict(
                zip(
                    private_data.target_task_ids,
                    private_data.target_titles,
                    strict=True,
                )
            ),
        )
        changed_fields = set().union(
            *[
                (models.changed_field_names("todoist.Task", task_id) or set())
                - {"updated_at"}
                for task_id in private_data.target_task_ids
            ]
        )
        test.case(changed_fields, "all in", ["priority"], allow_left_empty=True)

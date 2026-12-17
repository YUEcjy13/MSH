# ruff: noqa: F403, F405
"""B2 15-family pilot: roll overdue Todoist tasks to today.

Time reasoning family.  Only overdue, incomplete tasks in one project are
rewritten; future and completed tasks are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("t1a4c7e")
class Lt1a4c7e(BaseTaskGenerator):
    """In my Todoist project "{project_name}", set the due date of every overdue incomplete task to {today} and set its priority to high. Do not modify tasks that are not overdue or tasks in other projects."""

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
        """Select an unshared project with overdue and future tasks."""
        today = DateTime.now().to_date_string()
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        projects = [project for project in todoist_user.projects if not project.is_inbox]
        random.shuffle(projects)
        access_token = apis.todoist.access_token_from(todoist_user)
        now = DateTime.now()
        today = now.to_date_string()
        overdue_dates = [
            now.subtract(days=5).to_date_string(),
            now.subtract(days=2).to_date_string(),
            now.subtract(days=1).to_date_string(),
        ]
        future_dates = [
            now.add(days=3).to_date_string(),
            now.add(days=7).to_date_string(),
        ]
        for project in projects:
            if project.is_shared:
                continue
            sections = sorted(project.sections, key=lambda section: section.order_index)
            if not sections:
                continue
            section = sections[0]
            created_ids = []
            for index, due_date in enumerate(overdue_dates + future_dates):
                response = apis.todoist.create_task(
                    project_id=project.id,
                    section_id=section.id,
                    title=f"Rollover item {index + 1}",
                    description="",
                    due_date=due_date,
                    priority="medium",
                    access_token=access_token,
                )
                created_ids.append(response["task_id"])
            data.public = Munch(project_name=project.name, today=today)
            data.private = Munch(
                target_task_ids=created_ids[:3],
                target_titles=[f"Rollover item {index + 1}" for index in range(3)],
            )
            data.instruction_template = (
                'In my Todoist project "{project_name}", set the due date of every '
                "overdue incomplete task to {today} and set its priority to high. "
                "Do not modify tasks that are not overdue or tasks in other projects."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the project and update only overdue, incomplete tasks."""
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
            if due_date and str(due_date)[:10] < public_data.today:
                apis.todoist.update_task(
                    task_id=task["task_id"],
                    due_date=public_data.today,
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
        # assert due date and priority are exact.
        test.case(
            {task.id: [str(task.due_date)[:10], task.priority] for task in updated_tasks},
            "==",
            {
                task_id: [public_data.today, "high"]
                for task_id in private_data.target_task_ids
            },
        )
        # assert target titles were not rewritten.
        test.case(
            {task.id: task.title for task in updated_tasks},
            "==",
            {
                task_id: title
                for task_id, title in zip(
                    private_data.target_task_ids,
                    private_data.target_titles,
                    strict=True,
                )
            },
        )
        # assert no other fields changed.
        changed_fields = set().union(
            *[
                (models.changed_field_names("todoist.Task", task_id) or set())
                - {"updated_at"}
                for task_id in private_data.target_task_ids
            ]
        )
        test.case(changed_fields, "all in", ["due_date", "priority"], allow_left_empty=True)

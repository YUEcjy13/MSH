# ruff: noqa: F403, F405
"""B2 30-family expansion: overdue triage across multiple Todoist projects.

Global-scope time family.  The agent must search all projects, not just one,
and escalate only overdue incomplete tasks.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("t3e8b5a")
class Lt3e8b5a(BaseTaskGenerator):
    """In my Todoist account, set the priority of every incomplete task overdue as of {today} in every project to high. Do not change due dates, completed tasks, future tasks, or project membership."""

    required_apps: tuple[str, ...] = ("todoist",)
    allowed_apps: tuple[str, ...] = ("todoist", "supervisor", "api_docs")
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
        """Create overdue and future tasks in three unshared projects."""
        today = DateTime.now()
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        access_token = apis.todoist.access_token_from(todoist_user)
        created = []
        project_names = []
        for index in range(2):
            project_name = f"Overdue Audit {index + 1} {random.randint(1000, 9999)}"
            project_names.append(project_name)
            project_response = apis.todoist.create_project(
                name=project_name,
                access_token=access_token,
            )
            project_id = project_response["project_id"]
            section_response = apis.todoist.create_section(
                project_id=project_id,
                name="Triage",
                access_token=access_token,
            )
            section_id = section_response["section_id"]
            overdue = apis.todoist.create_task(
                project_id=project_id,
                section_id=section_id,
                title=f"Overdue triage {index + 1}",
                due_date=today.subtract(days=index + 1).to_date_string(),
                priority="medium",
                access_token=access_token,
            )
            apis.todoist.create_task(
                project_id=project_id,
                section_id=section_id,
                title=f"Future decoy {index + 1}",
                due_date=today.add(days=index + 3).to_date_string(),
                priority="medium",
                access_token=access_token,
            )
            created.append(overdue["task_id"])
        # Out-of-scope overdue decoy: the instruction names only the two
        # target projects, so this task must remain untouched.
        decoy_name = f"Out of Scope {random.randint(1000, 9999)}"
        decoy_project = apis.todoist.create_project(
            name=decoy_name,
            access_token=access_token,
        )
        decoy_section = apis.todoist.create_section(
            project_id=decoy_project["project_id"],
            name="Decoy",
            access_token=access_token,
        )
        apis.todoist.create_task(
            project_id=decoy_project["project_id"],
            section_id=decoy_section["section_id"],
            title="Out-of-scope overdue decoy",
            due_date=today.subtract(days=2).to_date_string(),
            priority="medium",
            access_token=access_token,
        )
        data.public = Munch(
            today=today.to_date_string(),
            project_name_1=project_names[0],
            project_name_2=project_names[1],
        )
        data.private = Munch(target_task_ids=created)
        data.instruction_template = (
            'In my Todoist projects "{project_name_1}" and "{project_name_2}", '
            "set the priority of every incomplete task overdue as of {today} to "
            "high. Do not change due dates, completed tasks, future tasks, or "
            "project membership."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Loop over all projects and escalate overdue incomplete tasks."""
        access_token = apis.todoist.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            page_limit=20,
            access_token=access_token,
        )
        targeted = {public_data.project_name_1, public_data.project_name_2}
        for project in projects:
            if project["name"] not in targeted:
                continue
            task_groups = apis.todoist.show_tasks(
                project_id=project["project_id"],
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
        added, updated, removed = models.changed_records("todoist.Task")
        test.case(len(added), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.target_task_ids))
        test.case(
            {task.id: task.priority for task in updated},
            "==",
            {task_id: "high" for task_id in private_data.target_task_ids},
        )
        changed_fields = set().union(
            *[
                (models.changed_field_names("todoist.Task", task_id) or set())
                - {"updated_at"}
                for task_id in private_data.target_task_ids
            ]
        )
        test.case(changed_fields, "all in", ["priority"], allow_left_empty=True)

# ruff: noqa: F403, F405
"""B2 pilot family 5: bulk rename of tasks in one Todoist section.

This family is deliberately same-app and easy: it tests locating a named
project and section, filtering exactly the tasks in that section, and applying
a precise title transformation without touching sibling sections.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("e1a7c3d")
class Le1a7c3d(BaseTaskGenerator):
    """In my Todoist project "{project_name}", append "{suffix}" to the title of every incomplete task in the "{section_name}" section. Do not modify completed tasks, tasks in other sections, or tasks in other projects."""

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
        """Select an unshared project with a target section and a decoy section."""
        suffix = self.rolling_get([" [Q3]", " [planned]"])
        todoist_user = models.todoist.User.find_from(main_user)
        projects = [project for project in todoist_user.projects if not project.is_inbox]
        random.shuffle(projects)
        for project in projects:
            if project.is_shared:
                continue
            sections = sorted(project.sections, key=lambda section: section.order_index)
            if len(sections) < 2:
                continue
            for target_section in sections:
                target_tasks = sorted(
                    [task for task in target_section.tasks if not task.is_completed],
                    key=lambda task: task.id,
                )
                completed_tasks = [task for task in target_section.tasks if task.is_completed]
                other_tasks = [
                    task
                    for section in sections
                    if section.id != target_section.id
                    for task in section.tasks
                ]
                if len(target_tasks) < 2 or len(completed_tasks) < 1 or len(other_tasks) < 1:
                    continue
                if any(task.title.endswith(suffix) for task in target_tasks):
                    continue
                if any(project.name == other.name for other in todoist_user.projects if other.id != project.id):
                    continue
                data.public = Munch(
                    project_name=project.name,
                    section_name=target_section.name,
                    suffix=suffix,
                )
                data.private = Munch(
                    target_task_ids=[task.id for task in target_tasks],
                    target_titles=[task.title + suffix for task in target_tasks],
                )
                data.instruction_template = (
                    'In my Todoist project "{project_name}", append "{suffix}" to the title '
                    'of every incomplete task in the "{section_name}" section. Do not modify '
                    "completed tasks, tasks in other sections, or tasks in other projects."
                )
                yield Pass()
                return
        yield Fail(1)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the named project and section, then append the suffix to each task title."""
        access_token = apis.todoist.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            query=public_data.project_name,
            page_limit=20,
            access_token=access_token,
        )
        project = next(
            project for project in projects if project.name == public_data.project_name
        )
        sections = apis.todoist.show_sections(
            project_id=project.project_id,
            access_token=access_token,
        )
        section = next(
            section for section in sections if section.name == public_data.section_name
        )
        task_groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            section_id=section.section_id,
            is_completed=False,
            access_token=access_token,
        )
        tasks = [
            task
            for task_group in task_groups["sections"]
            for task in task_group["tasks"]
        ]
        for task in tasks:
            apis.todoist.update_task(
                task_id=task["task_id"],
                title=task["title"] + public_data.suffix,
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
        - assert only Todoist tasks changed.
        - assert no tasks were added or removed.
        - assert exactly the target tasks were updated.
        - assert every target title is exact and no other field changed.
        """
        # assert only Todoist tasks changed.
        test.case(models.changed_model_names(), "==", {"todoist.Task"})
        # assert no tasks were added or removed.
        added_tasks, updated_tasks, removed_tasks = models.changed_records("todoist.Task")
        test.case(len(added_tasks), "==", 0)
        test.case(len(removed_tasks), "==", 0)
        # assert exactly the target tasks were updated.
        test.case(set_of(updated_tasks, "id"), "==", set(private_data.target_task_ids))
        # assert every target title is exact and no other field changed.
        expected_titles = dict(
            zip(private_data.target_task_ids, private_data.target_titles, strict=True)
        )
        actual_titles = {
            task_id: models.end.todoist.Task.by_id(task_id).title
            for task_id in private_data.target_task_ids
        }
        test.case(actual_titles, "==", expected_titles)
        changed_fields = set().union(
            *[
                (models.changed_field_names("todoist.Task", task_id) or set())
                - {"updated_at"}
                for task_id in private_data.target_task_ids
            ]
        )
        test.case(changed_fields, "all in", ["title"], allow_left_empty=True)

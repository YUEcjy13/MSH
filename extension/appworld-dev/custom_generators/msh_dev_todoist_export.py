# ruff: noqa: F403, F405
"""B2 pilot family 8: export open Todoist tasks into a Simple Note checklist.

This cross-app family asks the agent to derive a markdown checklist from open
Todoist tasks, store it as a Simple Note, and then mutate the same tasks.  The
simple_note pairing keeps the development fixture small enough to generate on
the CPU-only login node while still exercising two application state machines.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("h1b6e2f")
class Lh1b6e2f(BaseTaskGenerator):
    """In my Todoist project "{project_name}", create a Simple Note titled "{note_title}" whose content is a markdown checklist with one line per incomplete task in the format "- [ ] <task_title>", sorted by title. Then mark exactly those tasks as completed. Do not modify other notes or tasks in other projects."""

    required_apps: tuple[str, ...] = ("simple_note", "todoist")
    allowed_apps: tuple[str, ...] = (
        "simple_note",
        "todoist",
        "supervisor",
        "api_docs",
    )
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
        """Select an unshared project with open tasks and a free note title."""
        todoist_user = models.todoist.User.find_from(main_user)
        simple_note_user = models.simple_note.User.find_from(main_user)
        if todoist_user is None or simple_note_user is None:
            yield Fail(1)
            return
        projects = [project for project in todoist_user.projects if not project.is_inbox]
        random.shuffle(projects)
        for project in projects:
            if project.is_shared:
                continue
            if sum(other.name == project.name for other in todoist_user.projects) > 1:
                continue
            tasks = list(project.tasks)
            open_tasks = sorted(
                [task for task in tasks if not task.is_completed],
                key=lambda task: task.title,
            )
            completed_tasks = [task for task in tasks if task.is_completed]
            if len(open_tasks) < 3 or len(completed_tasks) < 1:
                continue
            note_title = f"{project.name} Open Tasks {random.randint(1000, 9999)}"
            if models.simple_note.Note.find_one(
                user_id=simple_note_user.id, title=note_title
            ):
                continue
            expected_content = "\n".join(f"- [ ] {task.title}" for task in open_tasks)
            data.public = Munch(
                project_name=project.name,
                note_title=note_title,
            )
            data.private = Munch(
                target_task_ids=[task.id for task in open_tasks],
                target_titles=[task.title for task in open_tasks],
                expected_content=expected_content,
                completed_task_ids=[task.id for task in completed_tasks],
            )
            data.instruction_template = (
                'In my Todoist project "{project_name}", create a Simple Note titled '
                '"{note_title}" whose content is a markdown checklist with one line per '
                'incomplete task in the format "- [ ] <task_title>", sorted by title. '
                "Then mark exactly those tasks as completed. Do not modify other notes "
                "or tasks in other projects."
            )
            yield Pass()
            return
        yield Fail(2)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Write the sorted checklist note and complete exactly its source tasks."""
        todoist_access_token = apis.todoist.access_token_from(main_user)
        simple_note_access_token = apis.simple_note.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            query=public_data.project_name,
            page_limit=20,
            access_token=todoist_access_token,
        )
        project = next(
            project for project in projects if project.name == public_data.project_name
        )
        task_groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            is_completed=False,
            access_token=todoist_access_token,
        )
        tasks = [
            task
            for task_group in task_groups["sections"]
            for task in task_group["tasks"]
        ] + task_groups["no_section_tasks"]
        tasks = sorted(tasks, key=lambda task: task["title"])
        apis.simple_note.create_note(
            title=public_data.note_title,
            content="\n".join(f"- [ ] {task['title']}" for task in tasks),
            tags=[],
            pinned=False,
            access_token=simple_note_access_token,
        )
        for task in tasks:
            apis.todoist.update_task(
                task_id=task["task_id"],
                is_completed=True,
                access_token=todoist_access_token,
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
        - assert only the checklist note and the source tasks changed.
        - assert exactly one checklist note was added and no note was edited/removed.
        - assert exactly the source tasks were completed.
        """
        # assert only the checklist note and the source tasks changed.
        test.case(
            models.changed_model_names(),
            "all in",
            ["simple_note.Note", "todoist.Task"],
        )
        # assert exactly one checklist note was added and no note was edited/removed.
        added_notes, updated_notes, removed_notes = models.changed_records("simple_note.Note")
        test.case(len(added_notes), "==", 1)
        test.case(len(updated_notes), "==", 0)
        test.case(len(removed_notes), "==", 0)
        checklist = added_notes[0]
        test.case(checklist.title, "==", public_data.note_title)
        test.case(checklist.content, "==", private_data.expected_content)
        test.case(checklist.tags, "==", [])
        test.case(checklist.pinned, "==", False)
        # assert exactly the source tasks were completed.
        added_tasks, updated_tasks, removed_tasks = models.changed_records("todoist.Task")
        test.case(len(added_tasks), "==", 0)
        test.case(len(removed_tasks), "==", 0)
        test.case(set_of(updated_tasks, "id"), "==", set(private_data.target_task_ids))
        target_titles = {
            task_id: models.end.todoist.Task.by_id(task_id).title
            for task_id in private_data.target_task_ids
        }
        expected_titles = dict(
            zip(private_data.target_task_ids, private_data.target_titles, strict=True)
        )
        test.case(target_titles, "==", expected_titles)
        target_completed = {
            task_id: models.end.todoist.Task.by_id(task_id).is_completed
            for task_id in private_data.target_task_ids
        }
        test.case(
            target_completed,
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
        completed_decoy_state = {
            task_id: models.end.todoist.Task.by_id(task_id).is_completed
            for task_id in private_data.completed_task_ids
        }
        test.case(
            completed_decoy_state,
            "==",
            {task_id: True for task_id in private_data.completed_task_ids},
        )

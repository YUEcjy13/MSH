# ruff: noqa: F403, F405
"""B2 30-family expansion: comment on labeled Todoist tasks.

Communication/state family.  Only tasks carrying one label receive a fixed
comment; task fields remain untouched.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("t4f9c6b")
class Lt4f9c6b(BaseTaskGenerator):
    """In my Todoist project "{project_name}", add the comment "{comment_text}" to every task carrying the label "{label_name}". Do not modify any task fields or other tasks."""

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
        """Create labeled target tasks and unlabeled decoys."""
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        label_name = f"msh-status-{random.randint(1000, 9999)}"
        if any(label.name == label_name for label in todoist_user.labels):
            yield Fail(2)
            return
        projects = [project for project in todoist_user.projects if not project.is_inbox and not project.is_shared]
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
                title=f"Needs status {index + 1}",
                access_token=access_token,
            )
            apis.todoist.add_label_to_task(
                task_id=task["task_id"],
                label_id=label["label_id"],
                access_token=access_token,
            )
            target_ids.append(task["task_id"])
        for index in range(2):
            apis.todoist.create_task(
                project_id=project.id,
                section_id=section.id,
                title=f"Unlabeled decoy {index + 1}",
                access_token=access_token,
            )
        comment_text = random.choice(["Status update requested.", "Please review the current status.", "Status check needed before the next step."])
        data.public = Munch(
            project_name=project.name,
            label_name=label_name,
            comment_text=comment_text,
        )
        data.private = Munch(target_task_ids=target_ids)
        data.instruction_template = (
            'In my Todoist project "{project_name}", add the comment '
            '"{comment_text}" to every task carrying the label "{label_name}". Do '
            "not modify any task fields or other tasks."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the label and post the comment on matching tasks."""
        access_token = apis.todoist.access_token_from(main_user)
        projects = find_all_from_pages(
            apis.todoist.show_projects,
            query=public_data.project_name,
            page_limit=20,
            access_token=access_token,
        )
        project = next(project for project in projects if project.name == public_data.project_name)
        labels = find_all_from_pages(
            apis.todoist.search_labels,
            query=public_data.label_name,
            page_limit=20,
            access_token=access_token,
        )
        label = next(label for label in labels if label.name == public_data.label_name)
        task_groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            label_id=label.label_id,
            access_token=access_token,
        )
        tasks = [
            task
            for task_group in task_groups["sections"]
            for task in task_group["tasks"]
        ] + task_groups["no_section_tasks"]
        for task in tasks:
            apis.todoist.post_task_comment(
                task_id=task["task_id"],
                content=public_data.comment_text,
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
        # assert only task comments changed.
        test.case(models.changed_model_names(), "==", {"todoist.TaskComment"})
        added, updated, removed = models.changed_records("todoist.TaskComment")
        test.case(len(updated), "==", 0)
        test.case(len(removed), "==", 0)
        test.case(len(added), "==", len(private_data.target_task_ids))
        test.case(set_of(added, "task_id"), "==", set(private_data.target_task_ids))
        test.case(
            {comment.content for comment in added},
            "==",
            {public_data.comment_text},
        )

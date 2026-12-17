# ruff: noqa: F403, F405
"""B2 pilot family 7: conditionally relabel and prioritize Todoist tasks.

The task combines a filter on project membership, completion state, and an
existing label with creation of a new label.  Completed and unlabeled tasks
are decoys.  It is a development-only family and never uses official test data.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("m1c9d5e")
class Lm1c9d5e(BaseTaskGenerator):
    """In my Todoist project "{project_name}", for every incomplete task that has the label "{source_label}", add the label "{new_label}" and set its priority to high. Do not modify other tasks."""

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
        """Select an unshared project with labeled targets and decoy tasks."""
        source_label = self.rolling_get(["morning", "evening", "weekend", "night"])
        new_label = self.rolling_get(["focus", "deep-work", "next-up"])
        todoist_user = models.todoist.User.find_from(main_user)
        if todoist_user is None:
            yield Fail(1)
            return
        if not any(label.name == source_label for label in todoist_user.labels):
            yield Fail(2)
            return
        if any(label.name == new_label for label in todoist_user.labels):
            yield Fail(3)
            return
        projects = [project for project in todoist_user.projects if not project.is_inbox]
        random.shuffle(projects)
        for project in projects:
            if project.is_shared:
                continue
            if sum(other.name == project.name for other in todoist_user.projects) > 1:
                continue
            tasks = list(project.tasks)
            target_tasks = [
                task
                for task in tasks
                if not task.is_completed
                and source_label in {label.name for label in task.labels}
            ]
            unlabeled_incomplete = [
                task
                for task in tasks
                if not task.is_completed
                and source_label not in {label.name for label in task.labels}
            ]
            completed_labeled = [
                task
                for task in tasks
                if task.is_completed
                and source_label in {label.name for label in task.labels}
            ]
            if len(target_tasks) < 2:
                continue
            if any(task.priority == "high" for task in target_tasks):
                continue
            if len(unlabeled_incomplete) < 1 or len(completed_labeled) < 1:
                continue
            if any(new_label in {label.name for label in task.labels} for task in target_tasks):
                continue
            target_tasks = sorted(target_tasks, key=lambda task: task.id)
            data.public = Munch(
                project_name=project.name,
                source_label=source_label,
                new_label=new_label,
            )
            data.private = Munch(
                target_task_ids=[task.id for task in target_tasks],
                target_titles=[task.title for task in target_tasks],
                target_original_labels=[
                    sorted(label.name for label in task.labels) for task in target_tasks
                ],
            )
            data.instruction_template = (
                'In my Todoist project "{project_name}", for every incomplete task '
                'that has the label "{source_label}", add the label "{new_label}" and '
                "set its priority to high. Do not modify other tasks."
            )
            yield Pass()
            return
        yield Fail(4)

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Find the labeled open tasks, create the label, and update each task."""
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
        source_labels = find_all_from_pages(
            apis.todoist.search_labels,
            query=public_data.source_label,
            page_limit=20,
            access_token=access_token,
        )
        source_label = next(
            label for label in source_labels if label.name == public_data.source_label
        )
        task_groups = apis.todoist.show_tasks(
            project_id=project.project_id,
            label_id=source_label.label_id,
            is_completed=False,
            access_token=access_token,
        )
        tasks = [
            task
            for task_group in task_groups["sections"]
            for task in task_group["tasks"]
        ]
        new_label = apis.todoist.create_label(
            name=public_data.new_label,
            access_token=access_token,
        )
        for task in tasks:
            apis.todoist.add_label_to_task(
                task_id=task["task_id"],
                label_id=new_label["label_id"],
                access_token=access_token,
            )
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
        """
        - assert only labels, tasks, and task-label links changed.
        - assert exactly one new label was created with the requested name.
        - assert exactly the target tasks received the new label link.
        - assert exactly the target tasks were updated to high priority.
        """
        # assert only labels, tasks, and task-label links changed.
        test.case(
            models.changed_model_names(),
            "==",
            {"todoist.Label", "todoist.Task", "todoist.TaskLabelLink"},
        )
        # assert exactly one new label was created with the requested name.
        added_labels, updated_labels, removed_labels = models.changed_records("todoist.Label")
        test.case(len(added_labels), "==", 1)
        test.case(len(updated_labels), "==", 0)
        test.case(len(removed_labels), "==", 0)
        new_label = added_labels[0]
        test.case(new_label.name, "==", public_data.new_label)
        # assert exactly the target tasks received the new label link.
        added_links, updated_links, removed_links = models.changed_records(
            "todoist.TaskLabelLink"
        )
        test.case(len(updated_links), "==", 0)
        test.case(len(removed_links), "==", 0)
        test.case(set_of(added_links, "task_id"), "==", set(private_data.target_task_ids))
        test.case(
            set_of(added_links, "label_id"), "==", {new_label.id}
        )
        # assert original target labels are preserved and only the new label is added.
        expected_target_labels = {
            task_id: sorted(set(original_labels) | {public_data.new_label})
            for task_id, original_labels in zip(
                private_data.target_task_ids,
                private_data.target_original_labels,
                strict=True,
            )
        }
        actual_target_labels = {
            task_id: sorted(label.name for label in models.end.todoist.Task.by_id(task_id).labels)
            for task_id in private_data.target_task_ids
        }
        test.case(actual_target_labels, "==", expected_target_labels)
        # assert no non-target task's label set changed.
        target_id_set = set(private_data.target_task_ids)
        project_id = models.start.todoist.Task.by_id(private_data.target_task_ids[0]).project_id
        non_target_states = {
            task.id: sorted(label.name for label in task.labels)
            for task in models.start.todoist.Task.find_all(project_id=project_id)
            if task.id not in target_id_set
        }
        end_non_target_states = {
            task_id: sorted(
                label.name for label in models.end.todoist.Task.by_id(task_id).labels
            )
            for task_id in non_target_states
        }
        test.case(end_non_target_states, "==", non_target_states)
        # assert exactly the target tasks were updated to high priority.
        added_tasks, updated_tasks, removed_tasks = models.changed_records("todoist.Task")
        test.case(len(added_tasks), "==", 0)
        test.case(len(removed_tasks), "==", 0)
        test.case(set_of(updated_tasks, "id"), "==", set(private_data.target_task_ids))
        actual_titles = {
            task_id: models.end.todoist.Task.by_id(task_id).title
            for task_id in private_data.target_task_ids
        }
        expected_titles = dict(
            zip(private_data.target_task_ids, private_data.target_titles, strict=True)
        )
        test.case(actual_titles, "==", expected_titles)
        actual_priorities = {
            task_id: models.end.todoist.Task.by_id(task_id).priority
            for task_id in private_data.target_task_ids
        }
        test.case(
            actual_priorities,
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

# ruff: noqa: F403, F405
"""B2 30-family expansion: delete a labeled group of phone alarms.

State-deletion family.  Only alarms with one label are removed; other labels
and the rest of the phone state stay untouched.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("p6b3d8f")
class Lp6b3d8f(BaseTaskGenerator):
    """In my phone app, delete every alarm with the label "{alarm_label}". Do not delete or modify alarms with other labels."""

    required_apps: tuple[str, ...] = ("phone",)
    allowed_apps: tuple[str, ...] = ("phone", "supervisor", "api_docs")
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
        """Create three target alarms and one unlabeled decoy."""
        phone_user = models.phone.User.find_from(main_user)
        if phone_user is None:
            yield Fail(1)
            return
        label = self.rolling_get(["msh-delete", "msh-cleanup", "msh-old"])
        if any(alarm.label == label for alarm in phone_user.alarms):
            yield Fail(2)
            return
        access_token = apis.phone.access_token_from(phone_user)
        target_ids = []
        for alarm_time in ["06:15", "09:45", "21:10"]:
            response = apis.phone.create_alarm(
                time=alarm_time,
                repeat_days=None,
                label=label,
                enabled=True,
                snooze_minutes=0,
                vibration=False,
                access_token=access_token,
            )
            target_ids.append(response["alarm_id"])
        decoy = apis.phone.create_alarm(
            time="12:00",
            repeat_days=None,
            label="msh-keep",
            enabled=True,
            snooze_minutes=0,
            vibration=False,
            access_token=access_token,
        )
        data.public = Munch(alarm_label=label)
        data.private = Munch(
            target_alarm_ids=target_ids,
            decoy_alarm_id=decoy["alarm_id"],
        )
        data.instruction_template = (
            'In my phone app, delete every alarm with the label "{alarm_label}". '
            "Do not delete or modify alarms with other labels."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Delete alarms matching the target label."""
        access_token = apis.phone.access_token_from(main_user)
        alarms = find_all_from_pages(
            apis.phone.show_alarms,
            page_limit=20,
            access_token=access_token,
        )
        for alarm in alarms:
            if alarm["label"] == public_data.alarm_label:
                apis.phone.delete_alarm(
                    alarm_id=alarm["alarm_id"],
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
        # assert only phone alarms changed.
        test.case(models.changed_model_names(), "==", {"phone.Alarm"})
        added, updated, removed = models.changed_records("phone.Alarm")
        test.case(len(added), "==", 0)
        test.case(len(updated), "==", 0)
        test.case(set_of(removed, "id"), "==", set(private_data.target_alarm_ids))
        # assert the other-label decoy remains.
        test.case(
            models.end.phone.Alarm.by_id(private_data.decoy_alarm_id),
            "is_truthy",
        )

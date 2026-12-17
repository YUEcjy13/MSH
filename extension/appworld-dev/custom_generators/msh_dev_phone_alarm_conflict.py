# ruff: noqa: F403, F405
"""B2 15-family pilot: resolve clustered phone alarms.

Time/constraint family.  For one label, keep the earliest alarm in each
<=15-minute cluster and disable the later alarms; other labels are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("p3c6e9a")
class Lp3c6e9a(BaseTaskGenerator):
    """In my phone app, for the label "{alarm_label}", sort the enabled alarms by time and disable every alarm whose gap from the previous alarm is 15 minutes or less, keeping only the earliest alarm in each such cluster. A gap greater than 15 minutes starts a new cluster. Do not change alarms with other labels."""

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
        """Create two alarm clusters and one isolated alarm."""
        phone_user = models.phone.User.find_from(main_user)
        if phone_user is None:
            yield Fail(1)
            return
        alarm_label = self.rolling_get(["msh-focus", "msh-routine", "msh-deep-work"])
        existing_labels = {alarm.label for alarm in phone_user.alarms}
        if alarm_label in existing_labels:
            yield Fail(2)
            return
        access_token = apis.phone.access_token_from(phone_user)
        alarm_times = ["08:00", "08:10", "10:00", "10:10", "12:00"]
        created_alarms = []
        for alarm_time in alarm_times:
            response = apis.phone.create_alarm(
                time=alarm_time,
                repeat_days=None,
                label=alarm_label,
                enabled=True,
                snooze_minutes=0,
                vibration=False,
                access_token=access_token,
            )
            created_alarms.append((response["alarm_id"], alarm_time))
        target_ids = [created_alarms[1][0], created_alarms[3][0]]
        data.public = Munch(alarm_label=alarm_label)
        data.private = Munch(
            target_alarm_ids=target_ids,
            cluster_earliest_ids=[created_alarms[0][0], created_alarms[2][0]],
            isolated_alarm_id=created_alarms[4][0],
        )
        data.instruction_template = (
            'In my phone app, for the label "{alarm_label}", sort the enabled alarms '
            "by time and disable every alarm whose gap from the previous alarm is "
            "15 minutes or less, keeping only the earliest alarm in each such "
            "cluster. A gap greater than 15 minutes starts a new cluster. Do not "
            "change alarms with other labels."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Sort labeled alarms and disable later members of each cluster."""
        access_token = apis.phone.access_token_from(main_user)
        alarms = find_all_from_pages(
            apis.phone.show_alarms,
            page_limit=20,
            access_token=access_token,
        )
        labeled = sorted(
            [
                alarm
                for alarm in alarms
                if alarm["label"] == public_data.alarm_label and alarm["enabled"]
            ],
            key=lambda alarm: alarm["time"],
        )
        previous_minutes = None
        for alarm in labeled:
            hour, minute = [int(part) for part in alarm["time"].split(":")]
            minutes = hour * 60 + minute
            if previous_minutes is not None and minutes - previous_minutes <= 15:
                apis.phone.update_alarm(
                    alarm_id=alarm["alarm_id"],
                    enabled=False,
                    access_token=access_token,
                )
            previous_minutes = minutes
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
        added_alarms, updated_alarms, removed_alarms = models.changed_records("phone.Alarm")
        test.case(len(added_alarms), "==", 0)
        test.case(len(removed_alarms), "==", 0)
        # assert exactly the clustered later alarms were disabled.
        test.case(set_of(updated_alarms, "id"), "==", set(private_data.target_alarm_ids))
        test.case(
            {alarm.id: alarm.enabled for alarm in updated_alarms},
            "==",
            {alarm_id: False for alarm_id in private_data.target_alarm_ids},
        )
        # assert no other field changed.
        changed_fields = set().union(
            *[
                (models.changed_field_names("phone.Alarm", alarm_id) or set())
                for alarm_id in private_data.target_alarm_ids
            ]
        )
        test.case(changed_fields, "all in", ["enabled"], allow_left_empty=True)
        # assert earliest and isolated alarms remain enabled.
        for alarm_id in [*private_data.cluster_earliest_ids, private_data.isolated_alarm_id]:
            test.case(models.end.phone.Alarm.by_id(alarm_id).enabled, "==", True)

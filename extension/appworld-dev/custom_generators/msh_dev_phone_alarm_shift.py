# ruff: noqa: F403, F405
"""B2 30-family expansion: shift a labeled group of phone alarms.

Time-arithmetic family.  All alarms with one label move later by 30 minutes;
other labels are decoys.
"""

from generate.tasks.task_generators.imports import *


@BaseTaskGenerator.register("p5e2b9c")
class Lp5e2b9c(BaseTaskGenerator):
    """In my phone app, move every enabled alarm with the label "{alarm_label}" 30 minutes later. Do not change alarms with other labels or disabled alarms."""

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
        """Create controlled labeled alarms with safe shift times."""
        phone_user = models.phone.User.find_from(main_user)
        if phone_user is None:
            yield Fail(1)
            return
        alarm_label = self.rolling_get(["msh-shift", "msh-commute"])
        if any(alarm.label == alarm_label for alarm in phone_user.alarms):
            yield Fail(2)
            return
        access_token = apis.phone.access_token_from(phone_user)
        times = ["08:00", "10:30", "18:45"]
        alarm_ids = []
        for alarm_time in times:
            response = apis.phone.create_alarm(
                time=alarm_time,
                repeat_days=None,
                label=alarm_label,
                enabled=True,
                snooze_minutes=0,
                vibration=False,
                access_token=access_token,
            )
            alarm_ids.append(response["alarm_id"])
        expected_times = []
        for alarm_time in times:
            hour, minute = [int(part) for part in alarm_time.split(":")]
            total = hour * 60 + minute + 30
            expected_times.append(f"{total // 60:02d}:{total % 60:02d}")
        data.public = Munch(alarm_label=alarm_label)
        data.private = Munch(
            target_alarm_ids=alarm_ids,
            expected_times=expected_times,
        )
        data.instruction_template = (
            'In my phone app, move every enabled alarm with the label '
            '"{alarm_label}" 30 minutes later. Do not change alarms with other '
            "labels or disabled alarms."
        )
        yield Pass()

    def solution(
        self, main_user: MainUserMunch, apis: ApiCollection, public_data: Munch
    ) -> AnswerType:
        """Shift each labeled enabled alarm by exactly 30 minutes."""
        access_token = apis.phone.access_token_from(main_user)
        alarms = find_all_from_pages(
            apis.phone.show_alarms,
            page_limit=20,
            access_token=access_token,
        )
        for alarm in alarms:
            if alarm["label"] != public_data.alarm_label or not alarm["enabled"]:
                continue
            hour, minute = [int(part) for part in alarm["time"].split(":")]
            total = (hour * 60 + minute + 30) % (24 * 60)
            apis.phone.update_alarm(
                alarm_id=alarm["alarm_id"],
                time=f"{total // 60:02d}:{total % 60:02d}",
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
        test.case(len(removed), "==", 0)
        test.case(set_of(updated, "id"), "==", set(private_data.target_alarm_ids))
        # assert exact shifted times.
        test.case(
            {alarm.id: alarm.time for alarm in updated},
            "==",
            dict(
                zip(
                    private_data.target_alarm_ids,
                    private_data.expected_times,
                    strict=True,
                )
            ),
        )
        changed_fields = set().union(
            *[
                (models.changed_field_names("phone.Alarm", alarm_id) or set())
                for alarm_id in private_data.target_alarm_ids
            ]
        )
        test.case(changed_fields, "all in", ["time"], allow_left_empty=True)

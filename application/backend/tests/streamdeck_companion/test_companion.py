import asyncio
from typing import Any

import pytest

from streamdeck_companion import logic
from streamdeck_companion.app import Ack, Controller, ModelControls, _follow_once, bus_requester, pick_session
from streamdeck_companion.logic import CORRECTING, DISABLED, HOLDING, POLICY, SAVE
from streamdeck_companion.render import KEY_SIZE, SCREEN_SIZE, key_image, screen_image

MODEL_CONTROL = {
    "type": "model",
    "task": "pick",
    "hz": 30,
    "grace_s": 3,
    "execution": {"mode": "sync", "request_threshold": 0.5, "max_guidance_weight": 5},
}
TELEOP = {"type": "teleop", "hz": 100, "grace_s": 2}


def make_state(control: dict[str, Any] | None = None, *, recording: bool = False, **parts: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "session_id": "s",
        "environment": {
            "environment_id": "e",
            "name": "OpenArm",
            "robot_id": "r",
            "leader_id": "vr",
            "autopilot": False,
        },
        "model": {"model_id": "m", "name": "pi05", "backend": "openvino", "device": "GPU", "tasks": []},
        "dataset": {"dataset_id": "d", "name": "fixes", "is_recording": recording, "episodes_recorded": 3},
        "control": control,
    }
    state.update(parts)
    return state


class FakeDeck:
    def __init__(self) -> None:
        self.keys: dict[int, Any] = {}
        self.screens: list[Any] = []
        self.touchscreens: list[Any] = []
        self.touch: dict[int, str] = {}

    @property
    def has_dials(self) -> bool:
        return False

    @property
    def key_rows(self) -> int:
        return 2

    @property
    def key_cols(self) -> int:
        return 4

    @property
    def is_grid_deck(self) -> bool:
        return False

    def set_key(self, index: int, image: Any) -> None:
        self.keys[index] = image

    def set_screen(self, image: Any) -> None:
        self.screens.append(image)

    def set_touchscreen(self, image: Any) -> None:
        self.touchscreens.append(image)

    def set_touch_colour(self, index: int, colour: str) -> None:
        self.touch[index] = colour


class FakeSession:
    """Records commands and answers them; refuses the ones named in ``refuse``."""

    def __init__(self, refuse: dict[str, str] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.refuse = refuse or {}

    async def __call__(self, command: dict[str, Any]) -> Ack:
        self.sent.append(command)
        if (message := self.refuse.get(command["command"])) is not None:
            return Ack(ok=False, message=message)
        return Ack(ok=True)


async def controller_on(state: dict[str, Any] | None, session: FakeSession, mode: str = "dagger") -> Controller:
    async def tasks(kind: str, _identifier: str) -> str:
        return {"model": "pick", "dataset": "record task"}[kind]

    controller = Controller(ModelControls(None), tasks)
    controller.mode = mode  # type: ignore[assignment]
    controller.requester = session
    controller.attach_deck(FakeDeck())
    await controller.on_state(state)
    return controller


def test_phases_match_the_dagger_page() -> None:
    assert logic.dagger_phase(make_state(MODEL_CONTROL)) == "policy"
    assert logic.dagger_phase(make_state(TELEOP, recording=True)) == "correcting"
    assert logic.dagger_phase(make_state(None)) == "holding"
    assert logic.dagger_phase(make_state(TELEOP)) == "other"
    assert logic.dagger_phase(None) == "holding"


def test_why_no_dagger_names_what_is_missing() -> None:
    assert logic.why_no_dagger(make_state(), {}) is None
    assert "leader" in logic.why_no_dagger(make_state(environment={"leader_id": None}), {})
    assert "model" in logic.why_no_dagger(make_state(model=None), {})
    assert "dataset" in logic.why_no_dagger(make_state(dataset=None), {})
    failed = {"model": {"component": "model", "state": "failed", "error": "OOM"}}
    assert "OOM" in logic.why_no_dagger(make_state(), failed)


async def test_take_over_switches_to_the_leader_then_starts_the_episode() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    assert controller.keys()[0].label == "TAKE OVER" and controller.keys()[0].colour == CORRECTING
    await controller.press(0)
    assert session.sent == [
        {"command": "set_control", "control": TELEOP},
        {"command": "start_episode", "task": "pick"},
    ]


async def test_accept_saves_before_holding_and_counts_the_correction() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP, recording=True), session)
    await controller.press(1)
    assert session.sent == [{"command": "save_episode"}, {"command": "set_control", "control": None}]
    assert controller.context.corrections == 1


async def hold(controller: Controller, index: int, seconds: float = logic.DISCARD_HOLD_S + 0.2) -> None:
    """Press ``index``, keep it down for ``seconds``, let go."""
    await controller.press(index)
    await asyncio.sleep(seconds)
    await controller.release(index)
    while controller._working is not None or controller._hold_task is not None:  # noqa: ASYNC110
        await asyncio.sleep(0.01)


async def test_discard_needs_a_hold_and_then_holds_the_follower() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP, recording=True), session)
    assert controller.keys()[logic.DISCARD_KEY].hold_s > 0
    await hold(controller, logic.DISCARD_KEY, 0.1)  # let go too early: nothing
    assert session.sent == []
    assert controller._message is not None and "Hold DISCARD" in controller._message[0]
    await hold(controller, logic.DISCARD_KEY)
    assert session.sent == [{"command": "discard_episode"}, {"command": "set_control", "control": None}]
    assert controller._message is not None and controller._message[0] == "Discarded"


async def test_a_held_discard_stops_when_the_episode_ends_under_the_finger() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP, recording=True), session)
    await controller.press(logic.DISCARD_KEY)
    await asyncio.sleep(0.1)
    await controller.on_state(make_state(None))  # saved from the page meanwhile
    await asyncio.sleep(logic.DISCARD_HOLD_S)
    await controller.release(logic.DISCARD_KEY)
    assert session.sent == []


async def test_hold_stops_the_model_and_discard_never_does() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    assert controller.keys()[logic.DISCARD_KEY].steps is None
    await controller.press(logic.HOLD_KEY)
    assert session.sent == [{"command": "set_control", "control": None}]


async def test_runs_the_model_again_with_the_last_control_it_saw() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    await controller.on_state(make_state(None))  # held after an accept
    key = controller.keys()[0]
    assert (key.label, key.colour) == ("RUN MODEL", POLICY)
    await controller.press(0)
    assert session.sent == [{"command": "set_control", "control": MODEL_CONTROL}]


async def test_without_a_known_model_control_run_model_refuses() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(None), session)
    key = controller.keys()[0]
    assert key.steps is None and key.colour == DISABLED and "Studio" in key.reason
    await controller.press(0)
    assert session.sent == []
    assert controller._message is not None and "Studio" in controller._message[0]


async def test_a_refused_step_stops_the_sequence_and_is_shown() -> None:
    session = FakeSession(refuse={"set_control": "The leader is not connected"})
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    await controller.press(0)
    assert session.sent == [{"command": "set_control", "control": TELEOP}]  # start_episode never sent
    assert controller._message is not None and "leader" in controller._message[0]
    assert not controller.context.busy


async def test_accept_is_refused_while_the_model_drives() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    await controller.press(1)
    assert session.sent == []


async def test_hil_keys_follow_the_control_phases() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session, mode="hil")
    await controller.on_state(make_state(None))
    assert controller.keys()[0].label == "RUN HiL"
    await controller.press(0)
    hil = session.sent[-1]["control"]
    assert hil["type"] == "hil" and hil["model"] == MODEL_CONTROL and hil["phase"] == "inference"

    hil_running = {"type": "hil", "model": MODEL_CONTROL, "leader_align_s": 2, "takeover_grace_s": 1}
    await controller.on_state(make_state({**hil_running, "phase": "inference"}))
    await controller.press(0)
    assert session.sent[-1] == {"command": "interrupt"}
    await controller.on_state(make_state({**hil_running, "phase": "interrupted"}))
    assert controller.keys()[logic.SAVE_KEY].steps is None  # the save key never just restarts the model
    await controller.press(logic.SETUP_KEY)
    assert session.sent[-1] == {"command": "resume"}
    await controller.press(0)
    assert session.sent[-1] == {"command": "take_over"}
    await controller.on_state(make_state({**hil_running, "phase": "teleop"}, recording=True))
    controller._recording_since -= 5  # a five-second take-over
    await controller.press(logic.SAVE_KEY)
    assert session.sent[-1] == {"command": "resume"}
    assert controller.context.corrections == 1


async def test_hil_setup_drives_with_the_leader_to_reset_between_rollouts() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(MODEL_CONTROL), session, mode="hil")
    await controller.on_state(make_state(None))  # HOLD ended the rollout
    assert controller.keys()[logic.SETUP_KEY].label == "TELEOP\nRESET"
    await controller.press(logic.SETUP_KEY)
    assert session.sent[-1] == {"command": "set_control", "control": logic.TELEOP_CONTROL}
    await controller.on_state(make_state(logic.TELEOP_CONTROL))  # resetting: nothing records
    assert controller.keys()[logic.SETUP_KEY].steps is None
    assert controller.keys()[0].label == "RUN HiL"  # the next rollout starts from GO
    await controller.press(0)
    assert session.sent[-1]["control"]["type"] == "hil"
    running = {"type": "hil", "model": MODEL_CONTROL, "leader_align_s": 2, "takeover_grace_s": 1, "phase": "inference"}
    await controller.on_state(make_state(running))
    assert controller.keys()[logic.SETUP_KEY].steps is None  # never mid-rollout


def test_an_unknown_hil_phase_offers_nothing() -> None:
    hil = {"type": "hil", "model": MODEL_CONTROL, "phase": "aligning"}
    keys = logic.all_keys("hil", make_state(hil), {}, logic.Context(model_control=MODEL_CONTROL))
    assert all(key.steps is None for key in keys[:3])


async def test_record_keys_mirror_the_record_page() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP), session, mode="record")
    await controller.press(0)
    assert session.sent == [{"command": "start_episode", "task": "record task"}]
    await controller.on_state(make_state(TELEOP, recording=True))
    rec = controller.keys()[0]
    assert rec.steps is None and rec.live and rec.label == "REC"
    controller._recording_since -= 5  # a five-second take saves on a press
    await controller.press(1)
    assert session.sent[1:] == [{"command": "save_episode"}]
    assert controller._message is not None and controller._message[0] == "Saved"
    await hold(controller, 2)
    assert session.sent[2:] == [{"command": "discard_episode"}]


async def test_start_switches_the_leader_on_first() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(None), session, mode="record")
    await controller.press(0)
    assert session.sent == [
        {"command": "set_control", "control": TELEOP},
        {"command": "start_episode", "task": "record task"},
    ]


async def test_start_without_a_leader_refuses() -> None:
    session = FakeSession()
    no_leader = {"environment_id": "e", "name": "OpenArm", "robot_id": "r", "leader_id": None, "autopilot": False}
    controller = await controller_on(make_state(None, environment=no_leader), session, mode="record")
    await controller.press(0)
    assert session.sent == []


async def test_a_take_shorter_than_two_seconds_saves_only_when_held() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP), session, mode="record")
    await controller.on_state(make_state(TELEOP, recording=True))  # started while the deck watched
    assert controller.keys()[logic.SAVE_KEY].hold_s > 0
    await hold(controller, logic.SAVE_KEY, 0.05)
    assert session.sent == []
    await hold(controller, logic.SAVE_KEY)
    assert session.sent == [{"command": "save_episode"}]


async def test_the_screen_times_the_take() -> None:
    controller = await controller_on(make_state(TELEOP), FakeSession(), mode="record")
    await controller.on_state(make_state(TELEOP, recording=True))
    controller._recording_since -= 83
    controller.keys()
    assert logic.screen_lines("record", controller.state, controller.context)[1].startswith("REC 1:23")
    assert controller.keys()[0].detail == "1:23"


async def test_record_refuses_under_the_autopilot() -> None:
    session = FakeSession()
    autopilot = {"environment_id": "e", "name": "sim", "robot_id": "r", "leader_id": None, "autopilot": True}
    controller = await controller_on(make_state(None, environment=autopilot), session, mode="record")
    await controller.press(0)
    assert session.sent == []


async def test_mode_keys_and_touch_keys_switch_the_page() -> None:
    controller = await controller_on(make_state(None), FakeSession())
    await controller.press(7)
    assert controller.mode == "record"
    await controller.press(logic.TOUCH_NEXT)
    assert controller.mode == "arms"  # the mode without a tab
    await controller.press(logic.TOUCH_NEXT)
    assert controller.mode == "eval"
    await controller.press(logic.TOUCH_NEXT)
    assert controller.mode == "dagger"
    await controller.press(logic.TOUCH_PREVIOUS)
    await controller.press(logic.TOUCH_PREVIOUS)
    await controller.press(logic.TOUCH_PREVIOUS)
    assert controller.mode == "record"
    assert controller.keys()[7].selected


class Slow(FakeSession):
    """Answers each command only when ``gate`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()

    async def __call__(self, command: dict[str, Any]) -> Ack:
        self.sent.append(command)
        if command != {"command": "set_control", "control": None}:
            await self.gate.wait()
        return Ack(ok=True)


async def test_a_second_press_while_busy_is_refused() -> None:
    session = Slow()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    first = asyncio.create_task(controller.press(0))
    await asyncio.sleep(0.01)
    assert controller._working == 0 and controller.context.busy
    await controller.press(0)  # again: refused, nothing sent
    assert controller._message is not None and "busy" in controller._message[0]
    session.gate.set()
    await first
    assert [step["command"] for step in session.sent] == ["set_control", "start_episode"]


async def test_hold_while_taking_over_holds_and_sends_nothing_more() -> None:
    session = Slow()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    first = asyncio.create_task(controller.press(0))  # take over: leader on, then start the episode
    await asyncio.sleep(0.01)
    await controller.press(logic.HOLD_KEY)
    session.gate.set()
    await first
    hold_command = {"command": "set_control", "control": None}
    assert session.sent == [{"command": "set_control", "control": TELEOP}, hold_command, hold_command]


async def test_hold_while_start_is_on_its_way_wins_though_the_state_still_says_holding() -> None:
    session = Slow()
    controller = await controller_on(make_state(None), session, mode="record")
    first = asyncio.create_task(controller.press(0))  # START: leader on, then the episode
    await asyncio.sleep(0.01)
    await controller.press(logic.HOLD_KEY)
    session.gate.set()
    await first
    hold_command = {"command": "set_control", "control": None}
    assert session.sent == [{"command": "set_control", "control": TELEOP}, hold_command, hold_command]


async def test_hold_undoes_a_hil_resume_still_on_its_way() -> None:
    session = Slow()
    hil = {"type": "hil", "model": MODEL_CONTROL, "phase": "interrupted"}
    controller = await controller_on(make_state(hil), session, mode="hil")
    first = asyncio.create_task(controller.press(logic.SETUP_KEY))  # RESUME
    await asyncio.sleep(0.01)
    await controller.press(logic.HOLD_KEY)
    session.gate.set()
    await first
    hold_command = {"command": "set_control", "control": None}
    assert session.sent == [{"command": "resume"}, hold_command, hold_command]


async def test_hold_is_sent_even_when_the_state_says_holding() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(None), session)  # e.g. RUN MODEL acknowledged, state not yet
    await controller.press(logic.HOLD_KEY)
    assert session.sent == [{"command": "set_control", "control": None}]


async def test_a_session_change_stops_the_rest_of_a_sequence() -> None:
    session = Slow()
    controller = await controller_on(make_state(MODEL_CONTROL), session)
    first = asyncio.create_task(controller.press(0))  # take over: leader on, then the episode
    await asyncio.sleep(0.01)
    other = FakeSession()
    controller.requester = other  # the companion follows another session now
    session.gate.set()
    await first
    assert [step["command"] for step in session.sent] == ["set_control"]  # no start_episode anywhere
    assert other.sent == []


async def test_unplugging_the_deck_cancels_a_held_discard() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP, recording=True), session)
    await controller.press(logic.DISCARD_KEY)
    await asyncio.sleep(0.1)
    controller.attach_deck(None)  # the release never comes
    await asyncio.sleep(logic.DISCARD_HOLD_S + 0.2)
    assert session.sent == []


async def test_another_key_cancels_a_held_discard() -> None:
    session = FakeSession()
    controller = await controller_on(make_state(TELEOP, recording=True), session, mode="record")
    await controller.press(logic.DISCARD_KEY)
    await asyncio.sleep(0.1)
    await controller.press(logic.SAVE_KEY)  # changed their mind: save it
    await asyncio.sleep(logic.DISCARD_HOLD_S + 0.2)
    await controller.release(logic.DISCARD_KEY)
    assert session.sent == [{"command": "save_episode"}]


async def test_a_short_hil_take_over_saves_only_when_held() -> None:
    session = FakeSession()
    hil = {"type": "hil", "model": MODEL_CONTROL, "phase": "interrupted"}
    controller = await controller_on(make_state(hil), session, mode="hil")
    await controller.on_state(make_state({**hil, "phase": "teleop"}, recording=True))
    assert controller.keys()[logic.SAVE_KEY].hold_s > 0
    await controller.press(logic.SAVE_KEY)
    await controller.release(logic.SAVE_KEY)
    assert session.sent == []


async def test_draws_every_key_and_the_screen() -> None:
    controller = await controller_on(make_state(MODEL_CONTROL), FakeSession())
    deck = controller.deck
    assert sorted(deck.keys) == list(range(8))
    assert deck.touch == {logic.TOUCH_PREVIOUS: POLICY, logic.TOUCH_NEXT: POLICY}
    assert deck.screens and deck.screens[-1].size == SCREEN_SIZE


def test_key_images_have_the_deck_size_and_colour() -> None:
    image = key_image(logic.Key("TAKE OVER", CORRECTING, icon="hand"))
    assert image.size == KEY_SIZE
    bar = image.getpixel((48, 94))  # an enabled key has a bar of its colour along the bottom
    assert bar[0] > 200 and bar[1] < 120
    off = key_image(logic.Key("SAVE", DISABLED, icon="check"))
    assert off.getpixel((48, 94)) == off.getpixel((2, 2))  # none on a disabled key
    for icon in ("record", "check", "trash", "robot", "hand", "headset", "pause", "play", "resume"):
        assert key_image(logic.Key("A LONG LABEL TO FIT", SAVE, icon=icon)).size == KEY_SIZE
    assert key_image(logic.Key("DISCARD", logic.DISCARD, (), hold_s=1), progress=0.5).size == KEY_SIZE
    assert screen_image(("DAGGER · HOLD", "REC 0:12"), HOLDING, "A long refusal " * 10).size == SCREEN_SIZE


def test_picks_the_newest_session_with_an_environment() -> None:
    sessions = [
        {"session_id": "old", "started_at": "2026-12-01T10:00:00Z", "environment_name": "OpenArm"},
        {"session_id": "empty", "started_at": "2026-12-01T12:00:00Z", "environment_name": None},
        {"session_id": "new", "started_at": "2026-12-01T11:00:00Z", "environment_name": "OpenArm"},
    ]
    assert pick_session(sessions, None) == "new"
    assert pick_session(sessions, "old") == "old"
    assert pick_session(sessions, "gone") is None
    assert pick_session([], None) is None


def test_model_controls_are_kept_per_model(tmp_path) -> None:
    path = tmp_path / "deck.json"
    ModelControls(path).remember("m", MODEL_CONTROL)
    assert ModelControls(path).get("m") == MODEL_CONTROL
    assert ModelControls(path).get("other") is None


async def test_follows_a_real_session_on_its_bus(new_session) -> None:
    """Join a session's bus like the deck does: read its state with get_state and send it a command."""
    session = await new_session()
    controller = Controller(ModelControls(None))
    follower = asyncio.create_task(_follow_once(controller, session.id))
    try:
        async with asyncio.timeout(20):
            while controller.state is None or controller.requester is None:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
        assert controller.state["session_id"] == session.id
        # Commands reach the session's handlers and their refusals come back with the session's message.
        refused = await controller.requester({"command": "set_control", "control": None})
        assert (refused.ok, refused.message) == (False, "Load an environment first.")
        unserved = await bus_requester(session.bus)({"command": "save_episode"})
        assert not unserved.ok and "save_episode" in unserved.message
    finally:
        follower.cancel()
        with pytest.raises(asyncio.CancelledError):
            await follower


BIMANUAL = [f"{side}_{joint}.pos" for side in ("left", "right") for joint in (*logic.OPENARM_HOME_JOINTS, "gripper")]


def arms_state(control: dict[str, Any] | None = None, **follower: Any) -> dict[str, Any]:
    state = make_state(control)
    state["environment"]["joint_names"] = BIMANUAL
    state["follower"] = {"released": [], "homing": False, **follower}
    return state


async def test_touch_reaches_arms_and_no_tab_lights() -> None:
    controller = await controller_on(arms_state(), FakeSession(), mode="record")
    await controller.press(logic.TOUCH_NEXT)
    assert controller.mode == "arms"
    keys = controller.keys()
    assert [key.label for key in keys[:3]] == ["HOME", "RELEASE\nLEFT", "RELEASE\nRIGHT"]
    assert not any(key.selected for key in keys[5:])


async def test_home_runs_only_while_held_and_holds_when_let_go() -> None:
    session = FakeSession()
    controller = await controller_on(arms_state(), session, mode="arms")
    await controller.press(logic.GO_KEY)
    await asyncio.sleep(0.3)
    await controller.release(logic.GO_KEY)  # let go before it armed: nothing moves
    assert session.sent == []

    await controller.press(logic.GO_KEY)
    await asyncio.sleep(logic.HOME_ARM_S + 0.6)
    start, *renewals = session.sent
    assert start["command"] == "move_follower_home" and not start.get("renew")
    assert set(start["positions"]) == set(logic.OPENARM_HOME) and "left_gripper" not in start["positions"]
    assert renewals and all(step.get("renew") for step in renewals)
    await controller.release(logic.GO_KEY)
    assert session.sent[-1] == {"command": "set_control", "control": None}
    count = len(session.sent)
    await asyncio.sleep(0.5)
    assert len(session.sent) == count  # nothing after HOLD


async def test_release_needs_a_long_press_and_turns_into_hold_here() -> None:
    session = FakeSession()
    controller = await controller_on(arms_state(), session, mode="arms")
    left = 1
    await hold(controller, left, 1.0)  # not long enough
    assert session.sent == []
    await hold(controller, left, logic.RELEASE_HOLD_S + 0.2)
    assert session.sent == [{"command": "release_follower", "released": True, "side": "left"}]

    await controller.on_state(arms_state(released=["left"]))
    key = controller.keys()[left]
    assert key.label == "HOLD LEFT\nHERE" and key.hold_s == logic.HOLD_HERE_S
    assert controller.keys()[logic.GO_KEY].steps is None  # no HOME while an arm hangs free
    lines = logic.screen_lines("arms", controller.state, controller.context)
    assert "Left arm released" in lines[0]
    await hold(controller, left, logic.HOLD_HERE_S + 0.2)
    assert session.sent[-1] == {"command": "release_follower", "released": False, "side": "left"}


async def test_other_modes_do_nothing_while_an_arm_is_released() -> None:
    controller = await controller_on(arms_state(released=["right"]), FakeSession(), mode="record")
    keys = controller.keys()
    assert all(key.steps is None for key in keys[:3])
    assert keys[logic.HOLD_KEY].steps is not None  # HOLD still works (and never stiffens a released arm)
    assert logic.driver(controller.state)[1] == logic.DISCARD


async def test_arms_are_refused_while_something_drives() -> None:
    controller = await controller_on(arms_state(MODEL_CONTROL), FakeSession(), mode="arms")
    assert all(key.steps is None for key in controller.keys()[:3])


async def test_another_key_while_home_starts_stops_it() -> None:
    session = Slow()
    controller = await controller_on(arms_state(), session, mode="arms")
    await controller.press(logic.GO_KEY)
    await asyncio.sleep(logic.HOME_ARM_S + 0.1)  # armed: the start request is on its way, unanswered
    await controller.press(1)  # another key meanwhile
    session.gate.set()
    await asyncio.sleep(0.5)
    commands = [step["command"] for step in session.sent]
    assert commands[0] == "move_follower_home"
    assert commands[-1] == "set_control" and session.sent[-1]["control"] is None
    assert not any(step.get("renew") for step in session.sent)
    assert controller._running is None

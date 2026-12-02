"""The Stream Deck companion: a second client of the browser's runtime session, on its bus.

It finds the session the Studio page opened (``/api/runtime/sessions/ws``), joins that session's bus
the way the session's own workers do, reads its state (``get_state``, then every ``evt/session``
message and part status) and sends the same commands the page sends. The page keeps working
alongside it: both see every change, whoever made it. When the session or the deck goes away it
waits for the next one.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from loguru import logger

from streamdeck_companion import logic
from streamdeck_companion.logic import HOLD_KEY, MODE_KEYS, MODES, TOUCH_NEXT, TOUCH_PREVIOUS, Key, Mode
from streamdeck_companion.render import key_image, screen_image

if TYPE_CHECKING:
    from PIL import Image

_MESSAGE_S = 4.0
"""How long a refusal stays on the screen, like the page's toast."""
_HOLD_FRAME_S = 0.05
"""How often a held key's fill is redrawn."""
_REQUEST_TIMEOUT_S = 600.0
"""As the page's socket: every handler bounds its own work (saving an episode encodes its videos)."""
MEMORY = Path.home() / ".cache" / "physicalai-studio" / "streamdeck.json"
"""The last model control seen per model, so the deck can run a model again after its own restart."""


@dataclass(frozen=True)
class Ack:
    ok: bool
    message: str = ""


class Deck(Protocol):
    """What the companion draws on; the real one wraps a ``StreamDeck`` device."""

    def set_key(self, index: int, image: Image.Image) -> None: ...
    def set_screen(self, image: Image.Image) -> None: ...
    def set_touch_colour(self, index: int, colour: str) -> None: ...


Requester = Callable[[dict[str, Any]], Awaitable[Ack]]
TaskLookup = Callable[[str, str], Awaitable[str]]
"""``(kind, id) -> default task``: kind is ``model`` (its dataset's task) or ``dataset``."""


class ModelControls:
    """The last model control seen for each model, kept on disk."""

    def __init__(self, path: Path | None = MEMORY) -> None:
        self.path = path
        self._controls: dict[str, dict[str, Any]] = {}
        if path is not None:
            with contextlib.suppress(OSError, ValueError):
                self._controls = json.loads(path.read_text())

    def get(self, model_id: str | None) -> dict[str, Any] | None:
        return self._controls.get(model_id) if model_id else None

    def home(self) -> dict[str, float] | None:
        """A home pose written into the file by hand (``"home": {"left_elbow": 110, ...}``), if any."""
        home = self._controls.get("home")
        if isinstance(home, dict) and home and all(isinstance(value, int | float) for value in home.values()):
            return {str(name): float(value) for name, value in home.items()}
        return None

    def remember(self, model_id: str, control: dict[str, Any]) -> None:
        if self._controls.get(model_id) == control:
            return
        self._controls[model_id] = control
        if self.path is not None:
            with contextlib.suppress(OSError):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self._controls, indent=1))


class Controller:
    """Turns key presses into commands and the session's state into key images."""

    def __init__(self, controls: ModelControls | None = None, task_lookup: TaskLookup | None = None) -> None:
        self.mode: Mode = "dagger"
        self.state: dict[str, Any] | None = None
        self.statuses: dict[str, dict[str, Any]] = {}
        self.context = logic.Context()
        self.controls = controls or ModelControls(None)
        self.task_lookup = task_lookup
        self.requester: Requester | None = None
        self.deck: Deck | None = None
        self._message: tuple[str, float] | None = None
        self._drawn: dict[int, tuple[Key, float | None, bool]] = {}
        """What each key shows now: the key, its long-press fill and its working mark."""
        self._screen: tuple[Any, ...] | None = None
        self._tasks_for: tuple[str | None, str | None] = (None, None)
        self._lock = asyncio.Lock()
        self._working: int | None = None
        """The key whose commands are being sent, drawn with a working mark."""
        self._cancel = False
        """HOLD was pressed while a key's commands were being sent: send none of the rest."""
        self._holding: tuple[int, Key, float] | None = None
        """A key being held to confirm: its index, the key as pressed, and when the press began."""
        self._hold_task: asyncio.Task[None] | None = None
        self._recording_since: float | None = None
        """When the open episode started, as this companion saw it; ``None``: none open, or started unseen."""
        self._recording_seen = False
        self._pressed: set[int] = set()
        """Keys down now."""
        self._presses = 0
        """Counts presses: a held key acts only if no other key was pressed since it went down."""
        self._hold_press = 0
        self._running: tuple[int, asyncio.Task[None], Requester | None] | None = None
        """A hold-to-run key (HOME) keeping its move going while it stays down."""
        if (home := self.controls.home()) is not None:
            self.context.home = home
        self._generation = 0
        """Counts episodes opening and closing and sessions coming and going: a held key acts only within one."""

    # -- what the session says --------------------------------------------------------------------

    async def on_state(self, state: dict[str, Any] | None) -> None:
        recording = logic.is_recording(state)
        if recording != logic.is_recording(self.state) or (state or {}).get("session_id") != (self.state or {}).get(
            "session_id"
        ):
            self._generation += 1
        if not recording:
            self._recording_since, self._recording_seen = None, False
        elif not self._recording_seen:
            # Started while we watched: time it. Already open when we joined: its length is unknown.
            self._recording_since = time.monotonic() if self.state is not None else None
            self._recording_seen = True
        self.state = state
        model_id = ((state or {}).get("model") or {}).get("model_id")
        if (control := logic.model_control_of(state)) is not None and model_id:
            self.controls.remember(str(model_id), control)
        self.context.model_control = logic.model_control_of(state) or self.controls.get(model_id)
        await self._refresh_tasks()
        self.draw()

    def on_status(self, status: dict[str, Any]) -> None:
        component = status.get("component")
        if component:
            self.statuses[component] = status
        self.draw()

    def on_error(self, message: str) -> None:
        self.show(message)

    async def _refresh_tasks(self) -> None:
        state = self.state or {}
        model = state.get("model") or {}
        dataset = state.get("dataset") or {}
        wanted = (model.get("model_id"), dataset.get("dataset_id"))
        if wanted == self._tasks_for or self.task_lookup is None:
            return
        self._tasks_for = wanted
        model_task = await self.task_lookup("model", str(wanted[0])) if wanted[0] else ""
        tasks = model.get("tasks") or []
        if tasks and model_task not in tasks:
            model_task = tasks[0]  # the page picks the first of a model's fixed tasks too
        self.context.model_task = model_task
        self.context.dataset_task = await self.task_lookup("dataset", str(wanted[1])) if wanted[1] else ""

    # -- the deck ------------------------------------------------------------------------------------

    def keys(self) -> list[Key]:
        since = self._recording_since
        self.context.recording_s = None if since is None else time.monotonic() - since
        return logic.all_keys(self.mode, self.state, self.statuses, self.context)

    def show(self, message: str) -> None:
        self._message = (message, time.monotonic() + _MESSAGE_S)
        self.draw()

    def draw(self, *, force: bool = False) -> None:
        if self.deck is None:
            return
        keys = self.keys()
        for index, key in enumerate(keys):
            progress = self._hold_progress(index)
            look = (key, progress, self._working == index)
            if force or self._drawn.get(index) != look:
                self.deck.set_key(index, key_image(key, progress=progress, working=self._working == index))
                self._drawn[index] = look
        message = self._message[0] if self._message and self._message[1] > time.monotonic() else None
        colour = logic.driver(self.state)[1]
        screen = (logic.screen_lines(self.mode, self.state, self.context), colour, message)
        if force or screen != self._screen:
            self.deck.set_screen(screen_image(screen[0], colour, message))
            for touch in (TOUCH_PREVIOUS, TOUCH_NEXT):
                self.deck.set_touch_colour(touch, colour)
            self._screen = screen

    def _hold_progress(self, index: int) -> float | None:
        if self._holding is None or self._holding[0] != index:
            return None
        _, key, began = self._holding
        return min((time.monotonic() - began) / key.hold_s, 1.0)

    def attach_deck(self, deck: Deck | None) -> None:
        self.deck = deck  # first: an unplugged deck must not be drawn on again
        self._stop_holding()  # an unplugged deck never sends the release
        self._pressed.clear()
        if self._running is not None:
            with contextlib.suppress(RuntimeError):  # no loop: nothing runs either
                asyncio.get_running_loop().create_task(self._stop_running("Deck unplugged: stopped"))
        self._drawn.clear()
        self._screen = None
        self.draw(force=True)

    async def press(self, index: int) -> None:  # noqa: PLR0911 - one early return per kind of key
        """What a key press does: switch the mode, start holding a key that needs it, or send its commands.

        Any other key pressed while one is held cancels the held one. HOLD works while another key's
        commands are on their way, even before the state says something drives.
        """
        self._pressed.add(index)
        self._presses += 1
        if self._holding is not None and self._holding[0] != index:
            self._stop_holding()
            self.show("Cancelled")
        if self._running is not None and self._running[0] != index:
            await self._stop_running("Stopped")
        if index == HOLD_KEY and self._lock.locked() and self.requester is not None:
            await self._hold_now()
            return
        if index in (TOUCH_PREVIOUS, TOUCH_NEXT):
            step = -1 if index == TOUCH_PREVIOUS else 1
            self.mode = MODES[(MODES.index(self.mode) + step) % len(MODES)]
            self.draw()
            return
        if index in MODE_KEYS:
            self.mode = MODE_KEYS[index]
            self.draw()
            return
        keys = self.keys()
        if index >= len(keys):
            self.show(" · ".join(logic.screen_lines(self.mode, self.state, self.context)))
            return
        key = keys[index]
        if key.steps is None:
            if key.label:
                self.show(f"{key.label.replace(chr(10), ' ')}: {key.reason}" if key.reason else "Nothing to do")
            return
        if self.requester is None:
            self.show("No Studio session")
            return
        if self._lock.locked():
            self.show("Still busy with the last key")
            return
        if key.hold_s > 0:
            self._start_holding(index, key)
            return
        await self._send(index, key)

    async def release(self, index: int) -> None:
        """Letting go of a key held to confirm, before its time, does nothing but say how to use it.

        Letting go of a hold-to-run key (HOME) stops what it runs.
        """
        self._pressed.discard(index)
        if self._running is not None and self._running[0] == index:
            await self._stop_running("Let go: stopped")
            return
        if self._holding is None or self._holding[0] != index:
            return
        label = self._holding[1].label.replace("\n", " ")
        self._stop_holding()
        self.show(f"Hold {label} to confirm")

    def _start_holding(self, index: int, key: Key) -> None:
        self._stop_holding()
        if key.pressing:
            self.show(key.pressing)
        self._hold_press = self._presses
        self._holding = (index, key, time.monotonic())
        self._hold_task = asyncio.create_task(self._hold(index, key, self._generation))
        self.draw()

    def _stop_holding(self) -> None:
        if self._hold_task is not None and self._hold_task is not asyncio.current_task():
            self._hold_task.cancel()
        self._hold_task = None
        self._holding = None
        self.draw()

    def _still_means(self, index: int, key: Key, generation: int) -> bool:
        """Whether ``key`` at ``index`` would still send the same, in the same episode and session."""
        return generation == self._generation and self.keys()[index].steps == key.steps

    async def _hold(self, index: int, key: Key, generation: int) -> None:
        """Fill the key while it is held; at the end send its commands, if it still means the same."""
        began = time.monotonic()
        while time.monotonic() - began < key.hold_s:
            await asyncio.sleep(_HOLD_FRAME_S)
            if not self._still_means(index, key, generation):  # the episode or session changed under the finger
                self._stop_holding()
                self.show("Changed while held; nothing done")
                return
            self.draw()
        self._holding = None
        self._hold_task = None
        if self._lock.locked():  # never queued behind another key: it may change what this one would do
            self.draw()
            self.show("Busy; nothing done")
            return
        press = self._hold_press
        requester = self.requester
        if await self._send(index, key, generation) and key.repeat is not None:
            if index not in self._pressed or self._presses != press or self.requester is not requester:
                # Let go, another key, or another session while the first request was on its way.
                await self._send_hold("Stopped", requester)
                return
            self._running = (index, asyncio.create_task(self._run(index, key.repeat, requester)), requester)

    async def _run(self, index: int, steps: tuple[dict[str, Any], ...], requester: Requester | None) -> None:
        """Keep a hold-to-run key's work going while it stays down, on the session it started on.

        Stops when a request is refused, or when the companion follows another session.
        """
        while index in self._pressed and requester is not None and self.requester is requester:
            await asyncio.sleep(logic.HOME_REPEAT_S)
            if index not in self._pressed or self.requester is not requester:
                return
            for step in steps:
                ack = await requester(step)
                if not ack.ok:
                    self._running = None
                    self.show(ack.message or f"{step['command']} was refused")
                    return

    async def _stop_running(self, message: str) -> None:
        """Stop a hold-to-run key's work: no more requests, and HOLD."""
        running, self._running = self._running, None
        if running is None:
            return
        running[1].cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running[1]
        await self._send_hold(message, running[2])

    async def _send_hold(self, message: str, requester: Requester | None = None) -> None:
        """HOLD, on the session the stopped work was for (else the current one)."""
        requester = requester or self.requester
        if requester is None:
            return
        ack = await requester(logic.HOLD)
        self.show(message if ack.ok else (ack.message or "HOLD was refused"))

    async def _hold_now(self) -> None:
        """HOLD while another key's commands are on their way: stop sending them, and hold.

        When a driving command is still on its way, the HOLD sent after it (``_send``) says how it went.
        """
        self._cancel = True
        assert self.requester is not None  # noqa: S101 - checked by press
        ack = await self.requester(logic.HOLD)
        if not ack.ok:
            self.show(ack.message or "HOLD was refused")
        elif not self._lock.locked():
            self.show("Holding; the rest was not sent")

    async def _send(self, index: int, key: Key, generation: int | None = None) -> bool:
        """Send the key's commands in order until one is refused (or HOLD cancels the rest).

        Returns:
            Whether every command went through.
        """
        assert self.requester is not None and key.steps is not None  # noqa: S101 - checked by press
        requester = self.requester  # the session the key was pressed for, to the end
        async with self._lock:
            if generation is not None and not self._still_means(index, key, generation):
                self.show("Changed while held; nothing done")
                return False
            self.context.busy = True
            self._working = index
            self._cancel = False
            self.draw()
            try:
                for number, step in enumerate(key.steps):
                    if self._cancel:
                        return False
                    if self.requester is not requester:
                        self.show("The session changed; the rest was not sent")
                        return False
                    ack = await requester(step)
                    if self._cancel and _drives(step):
                        # HOLD went out while this was on its way and may have landed first: hold again.
                        again = await requester(logic.HOLD)
                        self.show("Holding; the rest was not sent" if again.ok else (again.message or "HOLD refused"))
                        return False
                    if not ack.ok:
                        message = ack.message or f"{step['command']} was refused"
                        if number > 0 and key.steps[0].get("command") == "set_control":
                            message = f"{logic.driver(self.state)[0]}, not recording: {message}"
                        self.show(message)
                        return False
                if key.counts_correction:
                    self.context.corrections += 1
                if key.done:
                    self.show(key.done)
                return True
            finally:
                self.context.busy = False
                self._working = None
                self.draw()


def _drives(step: dict[str, Any]) -> bool:
    """Whether ``step`` can set something driving the follower (not a HOLD)."""
    if step.get("command") == "set_control":
        return step.get("control") is not None
    return step.get("command") in logic.DRIVING_COMMANDS


# -- the session, on its bus ---------------------------------------------------------------------------


def bus_requester(bus: Any) -> Requester:
    """Send a command the way the page's socket forwards it, and turn the reply into an ``Ack``."""
    from runtime_session.bus import BusRequestError, NoResponderError, command_key

    counter = itertools.count(1)

    async def send(command: dict[str, Any]) -> Ack:
        name = command["command"]
        payload = json.dumps({**command, "request_id": f"streamdeck-{next(counter)}"})
        try:
            await bus.request(command_key(name), payload, dict[str, Any], timeout=_REQUEST_TIMEOUT_S)
        except BusRequestError as error:
            return Ack(ok=False, message=error.message)
        except NoResponderError:
            return Ack(ok=False, message=f"Nothing can {name} right now")
        except TimeoutError:
            return Ack(ok=False, message=f"{name} did not finish in time")
        return Ack(ok=True)

    return send


async def follow_session(controller: Controller, session_id: str) -> None:
    """Follow ``session_id`` until cancelled, joining its bus again after a failure."""
    while True:
        try:
            await _follow_once(controller, session_id)
        except Exception:
            logger.exception("Lost runtime session {}; joining again", session_id)
        await asyncio.sleep(2)


async def _follow_once(controller: Controller, session_id: str) -> None:
    """Join ``session_id``'s bus and keep the controller in step with it until cancelled."""
    from runtime_session.bus import EVENTS, STATUSES, Bus, NoResponderError, command_key

    with Bus.join(session_id) as bus:
        events = bus.subscribe(EVENTS, dict[str, Any])
        statuses = bus.subscribe(STATUSES, dict[str, Any])
        state = None
        for _attempt in range(20):  # the join reaches the session's router in a moment
            try:
                reply = await bus.request(
                    command_key("get_state"), json.dumps({"command": "get_state"}), dict[str, Any], timeout=5
                )
                state = reply.get("data")
                break
            except (NoResponderError, TimeoutError):
                await asyncio.sleep(0.25)
        if state is None:
            logger.warning(
                "Session {} does not answer get_state (an older Studio?); waiting for its next change", session_id
            )
        controller.requester = bus_requester(bus)
        await controller.on_state(state)
        logger.info("Following runtime session {}", session_id)

        async def pump_events() -> None:
            while True:
                event = await events.next()
                if event.get("type") == "state":
                    await controller.on_state(event.get("data"))
                elif event.get("type") == "error":
                    controller.on_error(str(event.get("message", "Session error")))

        async def pump_statuses() -> None:
            while True:
                controller.on_status(await statuses.next())

        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(pump_events())
                tasks.create_task(pump_statuses())
        finally:
            controller.requester = None


def pick_session(sessions: list[dict[str, Any]], wanted: str | None) -> str | None:
    """The session named on the command line, else the newest one with an environment, else the newest."""
    if wanted:
        return wanted if any(session["session_id"] == wanted for session in sessions) else None
    ordered = sorted(sessions, key=lambda session: session.get("started_at") or "", reverse=True)
    with_environment = [session for session in ordered if session.get("environment_name")]
    chosen = next(iter(with_environment or ordered), None)
    return chosen["session_id"] if chosen else None


async def watch_sessions(base_url: str) -> Any:
    """Yield the list of live sessions on every change, reconnecting when Studio restarts."""
    from websockets.asyncio.client import connect

    url = base_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/api/runtime/sessions/ws"
    while True:
        try:
            async with connect(url) as socket:
                async for raw in socket:
                    yield json.loads(raw).get("sessions", [])
        except Exception as error:
            logger.debug("Sessions socket: {}", error)
        yield []
        await asyncio.sleep(2)


def http_task_lookup(base_url: str) -> TaskLookup:
    """Default tasks from Studio's REST API, as the page reads them."""
    import httpx

    async def lookup(kind: str, identifier: str) -> str:
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=5) as client:
                if kind == "model":
                    model = (await client.get(f"/api/models/{identifier}")).json()
                    identifier = str((model.get("model") or model).get("dataset_id") or "")
                    if not identifier:
                        return ""
                dataset = (await client.get(f"/api/dataset/{identifier}")).json()
                return str(dataset.get("default_task") or "")
        except (httpx.HTTPError, ValueError, AttributeError) as error:
            logger.warning("Could not read the default task of {} {}: {}", kind, identifier, error)
            return ""

    return lookup


async def follow_sessions(controller: Controller, base_url: str, wanted: str | None) -> None:
    """Keep following the chosen session; switch when it closes or another one becomes the newest."""
    current: tuple[str, asyncio.Task[None]] | None = None
    async for sessions in watch_sessions(base_url):
        chosen = pick_session(sessions, wanted)
        if current is not None and (current[0] != chosen or current[1].done()):
            current[1].cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await current[1]
            current = None
            await controller.on_state(None)
        if chosen is not None and current is None:
            current = (chosen, asyncio.create_task(follow_session(controller, chosen)))


# -- the hardware ------------------------------------------------------------------------------------------


class HardwareDeck:
    """A Stream Deck device behind the ``Deck`` protocol; every call holds the device lock."""

    def __init__(self, device: Any) -> None:
        self.device = device

    def set_key(self, index: int, image: Image.Image) -> None:
        from StreamDeck.ImageHelpers import PILHelper  # pyrefly: ignore[missing-import]

        with self.device:
            if index < self.device.key_count():
                self.device.set_key_image(index, PILHelper.to_native_key_format(self.device, image))

    def set_screen(self, image: Image.Image) -> None:
        from StreamDeck.ImageHelpers import PILHelper  # pyrefly: ignore[missing-import]

        with self.device:
            width = getattr(self.device, "SCREEN_PIXEL_WIDTH", None)
            if hasattr(self.device, "set_screen_image") and width:
                self.device.set_screen_image(PILHelper.to_native_screen_format(self.device, image))

    def set_touch_colour(self, index: int, colour: str) -> None:
        value = colour.lstrip("#")
        with self.device, contextlib.suppress(IndexError, ValueError, AttributeError, TypeError):
            if getattr(self.device, "TOUCH_KEY_COUNT", 0):
                self.device.set_key_color(index, int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


async def keep_deck(controller: Controller, brightness: int) -> None:
    """Open the first Stream Deck with keys, draw on it, and open it again after it is unplugged."""
    from StreamDeck.DeviceManager import DeviceManager  # pyrefly: ignore[missing-import]

    loop = asyncio.get_running_loop()
    warned = False
    while True:
        try:
            decks = [deck for deck in DeviceManager().enumerate() if deck.is_visual()]
        except Exception as error:
            if not warned:
                logger.error("Cannot look for a Stream Deck: {} (sudo apt install libhidapi-libusb0)", error)
                warned = True
            await asyncio.sleep(30)
            continue
        if not decks:
            if not warned:
                logger.info("No Stream Deck found; waiting for one")
                warned = True
            await asyncio.sleep(2)
            continue
        device = decks[0]
        try:
            device.open()
            device.reset()
            device.set_brightness(brightness)
        except Exception as error:
            logger.warning("Cannot open the Stream Deck: {} (is the udev rule in? see CES2027.md)", error)
            await asyncio.sleep(5)
            continue
        logger.info("Stream Deck {} opened ({} keys)", device.deck_type(), device.key_count())
        warned = False

        def on_key(_device: Any, key: int, pressed: bool) -> None:  # the deck's reader thread
            asyncio.run_coroutine_threadsafe(_press(controller, key, pressed=pressed), loop)

        device.set_key_callback(on_key)
        controller.attach_deck(HardwareDeck(device))
        try:
            while device.connected():
                await asyncio.sleep(1)
                controller.draw()  # lets an expired message go
        finally:
            controller.attach_deck(None)
            with contextlib.suppress(Exception):
                device.close()
            logger.info("Stream Deck disconnected; waiting for it")


async def _press(controller: Controller, key: int, *, pressed: bool) -> None:
    try:
        await (controller.press(key) if pressed else controller.release(key))
    except Exception:
        logger.exception("Key {} failed", key)
        controller.show("That key failed; see the log")


async def main(base_url: str, session: str | None, brightness: int) -> None:
    """Run the deck and the session link side by side."""
    controller = Controller(ModelControls(), http_task_lookup(base_url))
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(keep_deck(controller, brightness))
        tasks.create_task(follow_sessions(controller, base_url, session))

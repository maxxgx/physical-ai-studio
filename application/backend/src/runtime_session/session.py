"""A runtime session: what one websocket has loaded, and the workers running it.

The session lives in the API process and belongs to the websocket that opened
it: the socket holds it with ``async with``, and leaving that block releases
everything it loaded, in reverse. Like the workers, it is a part on the bus:
while it runs it serves its own commands (loading, unloading and switching
control, see ``command_key``) and publishes its state and errors on
``evt/session``. The socket only forwards between the two.

Its optional parts are loaded and unloaded independently, each in its own
:class:`Slot`: the environment (see ``runtime_session/environment.py``), the
control driving the follower, and the dataset being recorded (see
``runtime_session/dataset.py``), plus the store they share. The session adds
what is about the session itself: its claims on the devices, and deciding what
a part's failure means for the others. The parts report their status on
``evt/status/<part>`` themselves, and the session listens (see ``_listen``);
it reports a control's for it, as a control is a thread in this process; a
control serves its own commands on the session's bus while it runs. The socket
forwards all of them.

See the "RuntimeSession API" section of docs/feature_plans/runtime-inhousing-plan.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import math
import time
from collections import OrderedDict
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import UUID, uuid4

import anyio
import psutil
from loguru import logger
from pydantic import BaseModel

from exceptions import BaseException as AppBaseException
from exceptions import IncompatiblePartsError, RuntimeSessionCommandError
from internal_datasets.episode_kinds import EpisodeKind
from internal_datasets.mutations.recording_mutation import (
    RecordingCleanupError,
    RecordingNotSavedError,
    RecordingOutcomeUnknownError,
    UnconfirmedCleanupError,
    UnusedCacheCleanupError,
)
from runtime_session.alignment import FRESH_S, TakeoverGate, compare
from runtime_session.autopilot_recording import AutopilotRecording
from runtime_session.bus import (
    DEADLINE,
    EVENTS,
    Bus,
    BusRequestError,
    NoResponderError,
    command_key,
    publish_status,
    status_key,
)
from runtime_session.controls import build_control
from runtime_session.controls.base import CHANGED as CONTROL_CHANGED
from runtime_session.controls.model import check_execution
from runtime_session.dataset import COMPONENT as DATASET
from runtime_session.dataset import Recording, dataset_spec
from runtime_session.environment import COMPONENT as ENVIRONMENT
from runtime_session.environment import RELOAD, Environment, describe_environment
from runtime_session.leader_monitor import LeaderMonitor
from runtime_session.model import COMPONENT as MODEL
from runtime_session.model import ProcessModel, model_inputs
from runtime_session.rerun import RerunObserver
from runtime_session.slot import Slot
from runtime_session.store import ACTION, STATE, FeatureSpecMismatchError, Mismatch, Store
from schemas.model_export import VariantId
from schemas.runtime_session import (
    Alignment,
    AutopilotControlConfig,
    CancelTakeoverCommand,
    CommandDone,
    DiscardEpisodeCommand,
    EpisodeEnded,
    ErrorMessage,
    GetStateCommand,
    HeldReply,
    HoldAndDiscardCommand,
    HoldAndSaveCommand,
    HoldReceipt,
    HoldRequest,
    LoadDatasetCommand,
    LoadEnvironmentCommand,
    LoadModelCommand,
    ModelControlConfig,
    ModelEpisodeStarted,
    ReleaseAndHoldCommand,
    ReloadEnvironment,
    ReloadEnvironmentCommand,
    ResumeControlCommand,
    RuntimeSessionInfo,
    SaveEpisodeCommand,
    SessionEnvironment,
    SessionState,
    SetControlCommand,
    StartAutopilotRecordingCommand,
    StartEpisodeCommand,
    StartModelEpisodeCommand,
    StateMessage,
    StatusMessage,
    StopAutopilotRecordingCommand,
    TakeoverState,
    TakeOverWhenAlignedCommand,
    TeleopControlConfig,
    UnloadDatasetCommand,
    UnloadEnvironmentCommand,
    UnloadModelCommand,
)
from services.camera_claims import CameraClaim, settings_from_camera
from settings import get_settings
from workers import dataset_worker as dataset_rpc
from workers.base import WorkerExitUnconfirmedError, WorkerStartupError
from workers.dataset_worker import RecordingStatus
from workers.robot_worker import RobotWorker, hold_key, release_key

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from contextlib import AbstractAsyncContextManager
    from uuid import UUID

    import httpx
    from physicalai.robot import Robot

    from robots.robot_client_factory import RobotClientFactory
    from runtime_session.autopilot_recording import AutopilotControl
    from runtime_session.controls import Control
    from runtime_session.environment import EnvironmentDescription
    from runtime_session.registry import RuntimeSessionRegistry
    from runtime_session.store import FeatureSpec
    from schemas.dataset import Dataset
    from schemas.environment import EnvironmentWithRelations
    from schemas.model import Model
    from schemas.runtime_session import ControlConfig, EnvironmentDraft
    from services.camera_claims import CameraClaimRegistry
    from workers.base import ThreadWorker

_RELOAD_S = 120.0
"""A backstop: each device has its own ready timeout."""

_RELEASE_S = 10.0
"""How long a load waits for a closing session to disconnect the devices it held."""

# Warm model worker cache: keep recently loaded models alive in RAM/GPU so switching models during an evaluation
# is instant, while always leaving generous system memory headroom.
_MODEL_CACHE_MAX_PARKED = 3
"""Maximum number of idle (parked) model workers kept alongside the active model."""
_MODEL_CACHE_HEADROOM_BYTES = 16 * 1024**3
"""Leave at least 16 GiB of MemAvailable after keeping/loading an extra model worker."""
_ESTIMATED_MODEL_BYTES = 8 * 1024**3
"""Conservative per-model RAM+GPU footprint (~7.1 GiB measured for Pi0.5 OpenVINO GPU)."""

type _ModelKey = tuple[UUID, str, str, VariantId]


def _available_memory_bytes() -> int:
    """Current system available memory in bytes (Linux MemAvailable / macOS available)."""
    return int(psutil.virtual_memory().available)


def _model_key(model_id: UUID, backend: str, device: str, variant: VariantId) -> _ModelKey:
    return (model_id, backend, device, variant)


_PARK_S = RobotWorker.stop_timeout_s + 5.0
"""How long a load waits for a closing session that holds one of its robots, which may park first."""

_START_ENDED = frozenset(
    {
        "start_cancelled",
        "start_expired",
        "session_closed",
        "environment_mismatch",
        "follower_stale",
        "session_departing",
        "episode_start_failed",
    }
)
"""Refusals of a Start that the runner treats as "never handed over"."""

_FIRST_WRITE_POLLS = 10
"""How many 50 ms looks a takeover takes for teleop's first command to pass its check."""

_HANDOFF_WAIT_S = 0.1
"""A takeover that waited longer than this for the session's lock counts its dwell again."""

_HOLD_TRIES = 3
"""How many times a hold asks for fresh proof when the follower changed or was released while it confirmed."""

_HOLD_COMMAND_S = 15.0
"""How long ``release_and_hold`` waits for the worker's receipt before it answers ``hold_unconfirmed``."""

_HOLD_ASK_S = 2.0

_RELEASE_ASK_S = 5.0
"""How long the follower may take to accept a new control after a hold; it stays held otherwise."""

_UNCHECKED = 1e12
"""A tolerance no measurement exceeds: the joint is not checked (JSON has no infinity)."""

_HOLD_TOLERANCE: dict[str, tuple[float, float]] = {
    "deg": (3.0, 0.2),
    "rad": (0.05, 0.0035),
    "m": (0.003, 0.0002),
    "normalized": (3.0, 0.2),
    "unknown": (3.0, 0.2),
}
"""Per unit: how near the held target every measurement must be, and how far a joint may move in total over the
whole confirmation window (0.2 degrees over 0.6 s bounds it under 0.34 degrees per second)."""
"""How long one ask for the follower's hold waits before asking again."""

_COMMAND_WAIT_S = 600.0
"""How long a command passed on to a worker may take: as long as the socket waits for any command."""

_CONTROL = "control"
"""What the session reports a control as: a control is a thread in the session, not on the bus itself."""

_MANUAL_EPISODE_COMMANDS = frozenset({"start_episode", "save_episode", "discard_episode"})
"""A client's commands to the dataset worker that autopilot recording refuses while it runs."""

EPISODE_ENDED = "evt/episode_ended"
"""Where ``hold_and_save`` and ``hold_and_discard`` say the episode is saved or discarded (``EpisodeEnded``)."""


@dataclass(frozen=True, slots=True)
class SimulationEndpoint:
    """A simulation Studio started and supervises, as its ``ready`` event reported it."""

    http_url: str
    run: str
    """Which start of the simulation this is (``simulation_run``); a new start is a new run."""


@dataclass(frozen=True, slots=True)
class Resolvers:
    """Look up what a command names, in the session's project; supplied by whoever opens the session."""

    environment: Callable[[EnvironmentDraft], Awaitable[EnvironmentWithRelations]]
    dataset: Callable[[UUID], Awaitable[Dataset]]
    model: Callable[[UUID], Awaitable[Model]]
    simulation: Callable[[UUID], SimulationEndpoint | None] | None = None
    """The simulation Studio started for a robot, while it runs; autopilot recording records only that one."""


@dataclass(frozen=True, slots=True)
class LoadedEnvironment:
    environment: Environment
    state: SessionEnvironment
    robot_type: str
    """The follower's type, which a new dataset records."""


class _ControlFence:
    """Control transitions under way, and a count bumped as each begins and ends.

    An episode start reads both before it asks the worker and again once the worker answers: a transition that
    overlapped any of that means the episode may be tagged with a control it does not have.
    """

    def __init__(self) -> None:
        self.active = 0
        self.generation = 0

    @contextmanager
    def changing(self) -> Iterator[None]:
        self.active += 1
        self.generation += 1
        try:
            yield
        finally:
            self.active -= 1
            self.generation += 1


class _FencedSlot[T](Slot[T]):
    """The control's slot: every load and unload is a control transition (``_ControlFence``)."""

    def __init__(self, name: str, fence: _ControlFence) -> None:
        super().__init__(name)
        self._fence = fence

    async def load(self, manager: AbstractAsyncContextManager[T]) -> T:
        with self._fence.changing():
            return await super().load(manager)

    async def unload(self) -> None:
        with self._fence.changing():
            await super().unload()


class RuntimeSession:
    def __init__(
        self,
        *,
        project_id: UUID,
        project_name: str,
        registry: RuntimeSessionRegistry,
        camera_claims: CameraClaimRegistry,
        robot_factory: RobotClientFactory,
        resolve: Resolvers,
        autopilot_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.id = uuid4().hex
        self.project_id = project_id
        self.project_name = project_name
        self.started_at = datetime.datetime.now(tz=datetime.UTC)
        self.closed = asyncio.Event()
        self.finished = asyncio.Event()  # set once a closed session has let go of everything it held
        self._resolve = resolve
        self._registry = registry
        self._camera_claims = camera_claims
        self._robot_factory = robot_factory
        self._lock = asyncio.Lock()
        self._environment: Slot[LoadedEnvironment] = Slot("environment")
        self._control_fence = _ControlFence()
        self._control: Slot[Control] = _FencedSlot("control", self._control_fence)
        """Uses the environment's store and leader, so it is unloaded before the environment."""
        self._dataset: Slot[Recording] = Slot("dataset")
        """Records the store, so it is unloaded before the store is replaced."""
        self._model: Slot[ProcessModel] = Slot("model")
        """Reads the store's frames, so it is unloaded before the store is replaced; a model control borrows it."""
        self._draft: EnvironmentDraft | None = None
        """What the loaded environment was loaded from, to look it up again on a reload; ``None`` for rows."""
        self._generation = 0
        self._epoch = 0  # every environment load, unload and reload, in place too: a Prepare names the one it saw
        """Counts the loads and unloads of environments, so work for one never touches the next."""
        self._simulations: dict[UUID, tuple[str, str]] = {}
        """Where each robot's simulation was last reported running, and which run (``follow_simulation``)."""
        self._followed: tuple[int, str, str] | None = None
        """The generation, run and address the environment last followed a simulation to, once each."""
        self._connected_runs: dict[UUID, str] = {}
        """Which run of each robot's simulation the environment's devices last connected to."""
        self._autopilot: AutopilotRecording | None = None
        """Autopilot recording while it runs; its control drives the follower meanwhile."""
        self._autopilot_shown: AutopilotRecording | None = None
        """The running or last autopilot recording, whose state the session reports."""
        self._autopilot_transport = autopilot_transport
        """How autopilot recording reaches the simulation; tests replace it."""
        self._background: set[asyncio.Task[None]] = set()
        self._store: Store | None = None
        """Joints and frames, for the environment's devices and the dataset. Outlives a reloaded
        environment while the spec stays the same, so the dataset recording from it stays loaded."""
        self._bus: Bus | None = None
        """Hosted for the session's lifetime; its parts join it."""
        self._observer: RerunObserver | None = None
        self._leader_monitor = LeaderMonitor()  # reads the leader while held or model-driven, never under teleop
        self._leader_supervisor: asyncio.Task[None] | None = None
        self._takeover: TakeoverState | None = None
        self._takeover_task: asyncio.Task[None] | None = None
        self._teardown_task: asyncio.Task[None] | None = None
        self._force = asyncio.Event()  # End session: the teardown stops waiting for the lock
        self._model_loading = asyncio.Lock()  # model loads queue here, holding the session's lock only briefly
        # In order: every release of the follower's latch (a receipt from before one proves nothing now); a departure
        # hold was asked (no takeover or Start is granted until ``resume``); Starts (episode ids) that took the
        # follower from what drove it; Starts stopped before they handed over; a priority latch asked outside the
        # locks; model loads in progress (no slot holds them yet) and their workers that did not exit; a Start's
        # opened episode token, kept until it is discarded or handed over; the model control granted for an episode
        # (its id, token and control) while it drives; episodes lost while a model drove, with why; LRU cache of
        # parked warm model workers and any background prefetch task/key.
        (
            self._releases,
            self._departing,
            self._start_touched,
            self._cancelled_starts,
            self._latching,
            self._model_loads,
            self._candidates_unconfirmed,
            self._opened_starts,
            self._model_grant,
            self._lost,
            self._model_cache,
            self._prefetch_task,
            self._prefetch_key,
        ) = (
            0,
            False,
            set[str](),
            set[str](),
            cast("asyncio.Future[HoldReceipt] | None", None),
            set[asyncio.Task[Any]](),
            list[Any](),
            dict[str, str](),
            cast("tuple[str, str, Control] | None", None),
            dict[str, str](),
            OrderedDict[_ModelKey, tuple[AsyncExitStack, ProcessModel]](),
            cast("asyncio.Task[None] | None", None),
            cast("_ModelKey | None", None),
        )

    async def __aenter__(self) -> Self:
        self._bus = Bus.host(self.id)
        self._serve_commands(self._bus)
        self._listen(self._bus)
        self._registry.add(self)
        self._leader_supervisor = asyncio.create_task(self._supervise_leader(), name=f"leader-{self.id}")
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._priority_stop()  # the socket closed: nothing drives the arm from now, before any teardown lock
        await self._teardown("socket closed", notify=False)

    async def stop(self) -> None:
        """Close the session from outside its socket; the socket gets ``session_closed`` and closes."""
        await self._teardown("stopped", notify=True)

    async def end(self, *, within: float = 20.0) -> datetime.datetime:
        """End the session even when a stop is stuck: the shared teardown, no longer waiting for the session's lock.

        Returns once every worker has exited (``finished``), never before.

        Raises:
            TimeoutError: The teardown was not confirmed within ``within`` seconds (a worker that will not exit).
        """
        task = self._teardown_task
        if task is not None and task.get_loop() is not asyncio.get_running_loop():
            task.get_loop().call_soon_threadsafe(self._force.set)  # its waiter lives on that loop
        else:
            self._force.set()
        if self._teardown_task is None:
            self._priority_stop()
            self.closed.set()
            self._teardown_task = asyncio.create_task(self._run_teardown("ended", notify=True), name=f"end-{self.id}")
        await self._until_finished(within)
        return datetime.datetime.now(tz=datetime.UTC)

    async def _acquire_unless(self, event: asyncio.Event) -> bool:
        """Take the session's lock unless ``event`` is set first: whether it was taken.

        On every other way out (``event`` won, or this waiter was cancelled or timed out), the queued acquisition is
        cancelled, and released if it won the race meanwhile: no one is ever left holding the lock for nobody.
        """
        acquire = asyncio.ensure_future(self._lock.acquire())
        other = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({acquire, other}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            other.cancel()
            _abandon(acquire, self._lock)
            raise
        other.cancel()
        if acquire.done() and not acquire.cancelled() and acquire.exception() is None:
            return True
        _abandon(acquire, self._lock)
        return False

    @asynccontextmanager
    async def _locked_unless_closed(self) -> AsyncIterator[None]:
        """The session's lock, or ``session_closed`` as soon as the session closes while waiting for it.

        Raises:
            RuntimeSessionCommandError: ``session_closed``.
        """
        if self.closed.is_set() or not await self._acquire_unless(self.closed):
            raise RuntimeSessionCommandError("The session closed.", error_code="session_closed")
        try:
            yield
        finally:
            self._lock.release()

    async def _teardown(self, reason: str, *, notify: bool) -> None:
        """Unload everything and unregister, once: every caller (the socket, a stop, End session) waits for the
        same teardown, which ends only when every worker has exited."""
        if self._teardown_task is None:
            self._priority_stop()
            self.closed.set()
            self._teardown_task = asyncio.create_task(self._run_teardown(reason, notify=notify), name=f"end-{self.id}")
        await self._until_finished(None)

    async def _until_finished(self, within: float | None) -> None:
        """Wait for the shared teardown, from whichever event loop asks (a test client runs several).

        Raises:
            TimeoutError: Not finished within ``within`` seconds.
        """
        task = self._teardown_task
        if task is not None and task.get_loop() is asyncio.get_running_loop():
            await asyncio.wait_for(asyncio.shield(task), within)
            return
        deadline = None if within is None else time.monotonic() + within
        while not self.finished.is_set():
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError
            await asyncio.sleep(0.05)

    async def _run_teardown(self, reason: str, *, notify: bool) -> None:
        """The follower is secured before anything slow: control, model, then the environment (the robot worker
        parks and exits), and only then the dataset's copy-back. Waits for the session's lock unless End session
        forces it on."""
        with anyio.CancelScope(shield=True):
            try:
                self._disarm_takeover("The session closed.")
                if self._leader_supervisor is not None:
                    self._leader_supervisor.cancel()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._leader_monitor.stop(), 2.0)
                slots = (self._control, self._model, self._environment, self._dataset)
                for slot in slots:
                    slot.seal()  # nothing is installed from now on, even by a load still acquiring
                async with self._locked_unless_forced() as locked:
                    if locked:
                        with contextlib.suppress(Exception):
                            await self._stop_autopilot("The session closed.")
                    self._cancel_prefetch()
                    await self._clear_model_cache()
                    for slot in slots:
                        try:
                            await slot.unload()  # waits for a part still being acquired, then releases it
                        except Exception:
                            logger.exception("Session {}: closing, the {} did not unload cleanly", self.id, slot.name)
                    self._drop_store()
                # A model still loading outside the slots: cancelled, and its worker joined (closed by its loader).
                loads = [task for task in self._model_loads if task.get_loop() is asyncio.get_running_loop()]
                for task in loads:
                    task.cancel()
                if loads:
                    await asyncio.wait(loads)
                await self._clear_model_cache()
                # A killed worker that is still alive is not gone: the teardown is confirmed only once it is.
                unconfirmed = [worker for slot in slots for worker in slot.unconfirmed]
                unconfirmed += self._candidates_unconfirmed
                while any(worker.is_alive() for worker in unconfirmed):  # noqa: ASYNC110 - no awaitable exit
                    await asyncio.sleep(0.2)
            finally:
                self._registry.remove(self)
                if notify or self._force.is_set():
                    self._emit(
                        ErrorMessage(
                            component="session",
                            message="The runtime session was closed.",
                            error_code="session_closed",
                            session_alive=False,
                        )
                    )
                if self._bus is not None:
                    self._bus.close()
                logger.info("Session {} closed ({})", self.id, "ended" if self._force.is_set() else reason)
                self.finished.set()

    @asynccontextmanager
    async def _locked_unless_forced(self) -> AsyncIterator[bool]:
        """The session's lock, or, once End session forces the teardown, none: whether it was taken."""
        locked = not self._force.is_set() and await self._acquire_unless(self._force)
        try:
            yield locked
        finally:
            if locked:
                self._lock.release()

    def _serve_commands(self, bus: Bus) -> None:
        """Serve the commands that change what the session holds; workers serve their own."""
        commands: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[None]]]] = {
            "load_environment": (
                LoadEnvironmentCommand,
                lambda command: self._load_draft(command.environment, unload_incompatible=command.unload_incompatible),
            ),
            "unload_environment": (UnloadEnvironmentCommand, lambda _command: self.unload_environment()),
            "reload_environment": (ReloadEnvironmentCommand, lambda _command: self.reload_environment()),
            "set_control": (
                SetControlCommand,
                lambda command: self.set_control(
                    command.control,
                    within_deg=command.within_deg,
                    environment_generation=command.environment_generation,
                ),
            ),
            "resume_control": (ResumeControlCommand, self._resume_control_command),
            "start_autopilot_recording": (StartAutopilotRecordingCommand, self.start_autopilot_recording),
            "stop_autopilot_recording": (
                StopAutopilotRecordingCommand,
                lambda _command: self.stop_autopilot_recording(),
            ),
            "load_dataset": (
                LoadDatasetCommand,
                lambda command: self._load_dataset_by_id(command.dataset_id, command.fps, command.evaluation_id),
            ),
            "load_model": (LoadModelCommand, self._load_model_command),
            "unload_model": (UnloadModelCommand, lambda _command: self.unload_model()),
            "take_over_when_aligned": (TakeOverWhenAlignedCommand, self.take_over_when_aligned),
            "cancel_takeover": (CancelTakeoverCommand, lambda _command: self.cancel_takeover()),
        }
        for name, (model, run) in commands.items():
            bus.serve(command_key(name), model, _as_command(name, run))
        # The dataset worker serves the other episode commands; whether to start one needs what the session knows.
        bus.serve(command_key("start_episode"), StartEpisodeCommand, self.start_episode)
        bus.serve(command_key("unload_dataset"), UnloadDatasetCommand, self._unload_dataset_command)
        # For a client that joins the bus later than the socket, like the Stream Deck companion.
        bus.serve(command_key("get_state"), GetStateCommand, lambda _command: StateMessage(data=self.state()))
        # The evaluation runner's: an episode and its model control in one step, and a hold before the save.
        bus.serve(command_key("start_model_episode"), StartModelEpisodeCommand, self._start_model_episode_command)
        bus.serve(command_key("hold_and_save"), HoldAndSaveCommand, self._hold_and_save_command)
        bus.serve(command_key("release_and_hold"), ReleaseAndHoldCommand, self._release_and_hold_command)
        bus.serve(command_key("hold_and_discard"), HoldAndDiscardCommand, self._hold_and_discard_command)

    def _listen(self, bus: Bus) -> None:
        """Deal with what the parts report about themselves on the bus."""
        bus.listen(status_key(ENVIRONMENT), StatusMessage, self._on_environment)
        bus.listen(status_key(_CONTROL), StatusMessage, self._on_control)
        # A control changed what it does through one of its commands; it already holds the new config.
        bus.listen(CONTROL_CHANGED, dict, lambda _config: self._emit(StateMessage(data=self.state())))
        bus.listen(status_key(DATASET), StatusMessage, self._on_dataset)
        bus.listen(status_key(MODEL), StatusMessage, self._on_model)
        bus.listen(dataset_rpc.EVENTS, RecordingStatus, self._on_recording)

    async def _load_draft(self, draft: EnvironmentDraft, *, unload_incompatible: bool) -> None:
        environment = await self._resolve.environment(draft)
        await self.load_environment(environment, unload_incompatible=unload_incompatible, draft=draft)
        # The simulation may have started elsewhere while the draft was being looked up.
        await self._follow()

    async def _load_dataset_by_id(self, dataset_id: UUID, fps: int | None, evaluation_id: UUID | None) -> None:
        dataset = await self._resolve.dataset(dataset_id)
        check_recording_owner(dataset, evaluation_id)
        await self.load_dataset(dataset, fps)

    async def _load_model_command(self, command: LoadModelCommand) -> None:
        await self.load_model(
            await self._resolve.model(command.model_id), command.backend, command.device, command.variant
        )

    @property
    def label(self) -> str:
        """How errors name this session to a user."""
        if (environment := self.environment) is not None:
            return f"the runtime session for {environment.name!r} (project {self.project_name!r})"
        return f"a runtime session in project {self.project_name!r}"

    @property
    def bus(self) -> Bus:
        """The session's bus: commands go onto it, and its events come off it."""
        if self._bus is None:
            raise RuntimeSessionCommandError("The session is not open.", error_code="session_closed")
        return self._bus

    @property
    def environment(self) -> SessionEnvironment | None:
        loaded = self._environment.value
        return loaded.state if loaded is not None else None

    @property
    def store(self) -> Store | None:
        return self._store

    @property
    def leader(self) -> Robot | None:
        """The environment's leader, connected, for controls to borrow."""
        loaded = self._environment.value
        return loaded.environment.leader if loaded is not None else None

    def state(self) -> SessionState:
        control, dataset, model = self._control.value, self._dataset.value, self._model.value
        return SessionState(
            session_id=self.id,
            rerun_url=self._observer.viewer_url if self._observer is not None and self._observer.is_alive() else None,
            environment=self.environment,
            control=control.config if control else None,
            dataset=dataset.state() if dataset else None,
            model=model.state() if model else None,
            autopilot_recording=self._autopilot_shown.state if self._autopilot_shown is not None else None,
            takeover=self._takeover,
            departing=self._departing,
            environment_generation=self._epoch,
        )

    def info(self) -> RuntimeSessionInfo:
        environment = self.environment
        return RuntimeSessionInfo(
            session_id=self.id,
            project_id=self.project_id,
            project_name=self.project_name,
            started_at=self.started_at,
            environment_name=environment.name if environment else None,
            robot_ids=[robot for robot in (environment.robot_id, environment.leader_id) if robot]
            if environment
            else [],
            camera_ids=[camera.camera_id for camera in environment.cameras] if environment else [],
        )

    async def load_environment(
        self,
        environment: EnvironmentWithRelations,
        *,
        unload_incompatible: bool = False,
        draft: EnvironmentDraft | None = None,
    ) -> None:
        """Connect the environment's robot, leader and cameras, replacing a loaded one.

        An environment with the same spec reuses the store, and the dataset stays loaded. With
        another spec the store is replaced, and a loaded dataset is loaded again on it when it
        still fits. If a device fails to connect, the environment is loaded anyway, failed: its
        status says why, and it can be reloaded.

        Raises:
            RuntimeSessionCommandError: The session is closed.
            IncompatiblePartsError: A loaded dataset does not fit the new environment and
                ``unload_incompatible`` is not set; nothing changed.
            DeviceInUseError: Another session holds one of its robots.
            CameraSettingsConflictError: Another session uses a camera at other settings.
        """
        async with self._lock:
            if self.closed.is_set():
                raise RuntimeSessionCommandError("The session is closed.", error_code="session_closed")
            # Described before anything is unloaded: building drivers touches no device, and a
            # refusal must leave the session as it was.
            description = await describe_environment(environment, self._robot_factory)
            reuse_store = self._store is not None and self._store.spec == description.spec
            dataset = self._dataset.value
            # A new store needs the dataset loaded again on it.
            keep = dataset.dataset if dataset is not None and not reuse_store else None
            keep_fps = dataset.fps if dataset is not None else None
            model = self._model.value
            # Like the dataset, a model reads the store, so it is loaded again on a new one.
            keep_model = model if model is not None and not reuse_store else None
            incompatible: list[dict[str, object]] = []
            if keep is not None and (mismatches := self._dataset_mismatches(keep, dataset, description.spec)):
                incompatible.append({"part": "dataset", "name": keep.name, "reasons": [str(m) for m in mismatches]})
                keep = None
            if keep_model is not None and (reason := _model_mismatch(keep_model, description.spec)):
                incompatible.append({"part": "model", "name": keep_model.model.name, "reasons": [reason]})
                keep_model = None
            if incompatible and not unload_incompatible:
                raise IncompatiblePartsError(incompatible)
            await self._stop_autopilot("Another environment was loaded.")
            await self._control.unload()
            await self._environment.unload()
            if not reuse_store:
                self._cancel_prefetch()
                await self._clear_model_cache()
                await self._model.unload()
                await self._dataset.unload()
                self._drop_store()  # first: the new one takes the same name
                self._store = Store.create(description.spec, self.id)
                if self._observer is not None:
                    self._observer.set_store(self._store)
            self._draft = draft
            self._generation += 1
            self._epoch += 1
            self._connected_runs.clear()
            try:
                run = self._run_now(description)
                await self._environment.load(self._loaded_environment(environment, description))
                self._note_connected(description, run)
                logger.info("Session {} loaded environment {!r}", self.id, environment.name)
            finally:
                # Also when the load was refused: the dataset records from the store, which is there either way.
                if keep is not None:
                    await self._reload_dataset(keep, environment.robots[0].robot.type, keep_fps)
                if keep_model is not None:
                    await self._reload_model(keep_model)
                self._emit(StateMessage(data=self.state()))

    def _drop_store(self) -> None:
        """Hold the lock, with nothing loaded that uses the store."""
        if self._store is not None:
            if self._observer is not None:
                self._observer.set_store(None)
            self._store.unlink()
            self._store = None

    def _dataset_mismatches(self, dataset: Dataset, loaded: Recording | None, spec: FeatureSpec) -> list[Mismatch]:
        """What ``spec`` lacks that the dataset needs, counting what this session recorded but has not copied back."""
        recorded = dataset_spec(dataset)
        if recorded is None and loaded is not None and loaded.status.episodes_recorded and self.store is not None:
            # A new dataset gets its shape from the episodes this session recorded into it.
            recorded = self.store.spec
        if recorded is not None:
            mismatches = spec.check_compatible(recorded)
            if mismatches:
                return mismatches
        if not spec.observations:
            return [Mismatch("cameras", "at least one camera", "no cameras")]
        return []

    async def _reload_dataset(self, dataset: Dataset, robot_type: str, fps: int | None) -> None:
        """Hold the lock. Load ``dataset`` again on a new store at its rate; a failure is reported, not raised."""
        try:
            await self._dataset.load(self._recording(dataset, robot_type, fps))
        except Exception as error:
            logger.opt(exception=error).error("Session {} could not load dataset {!r} again", self.id, dataset.name)
            self._emit(
                ErrorMessage(
                    component="dataset",
                    message=f"Dataset {dataset.name!r} could not be loaded again: {error}",
                    error_code="dataset_reload_failed",
                    session_alive=True,
                )
            )

    async def _reload_model(self, model: ProcessModel) -> None:
        """Hold the lock. Load ``model`` again on a new store; a failure is reported, not raised."""
        try:
            await self._model.load(
                self._leased_model(self._process_model(model.model, model.backend, model.device, model.variant))
            )
        except Exception as error:
            logger.opt(exception=error).error("Session {} could not load model {!r} again", self.id, model.model.name)
            self._emit(
                ErrorMessage(
                    component="model",
                    message=f"Model {model.model.name!r} could not be loaded again: {error}",
                    error_code="model_reload_failed",
                    session_alive=True,
                )
            )

    @asynccontextmanager
    async def _loaded_environment(
        self, environment: EnvironmentWithRelations, description: EnvironmentDescription
    ) -> AsyncIterator[LoadedEnvironment]:
        """Claim and connect the environment for as long as it is loaded."""
        store = cast("Store", self._store)  # created before the environment is loaded
        await self._registry.until_closed(within=_PARK_S, holding=description.robot_names)
        await self._registry.until_closed(within=_RELEASE_S)
        with self._claim(description):
            async with Environment(description, self.id, store) as held:
                yield LoadedEnvironment(
                    environment=held,
                    state=description.session_environment(),
                    robot_type=environment.robots[0].robot.type,
                )

    @contextmanager
    def _claim(self, description: EnvironmentDescription) -> Iterator[None]:
        """Claim the robots and pin the camera settings for this session, so no form or other session takes them.

        Raises:
            DeviceInUseError: Another session holds one of the robots.
            CameraSettingsConflictError: Another session uses a camera at other settings.
        """
        claims = []
        for camera in description.cameras.values():
            if camera.fingerprint is None:
                raise ValueError(f"Camera {camera.name!r} must be reselected")
            claims.append(
                CameraClaim(
                    fingerprint=camera.fingerprint,
                    settings=settings_from_camera(camera),
                    holder=self.id,
                    project_id=self.project_id,
                    project_name=self.project_name,
                )
            )
        self._registry.claim_robots(self, dict(description.robot_names))
        try:
            if description.simulation_owner is not None:
                follower = description.robot_names.get(description.follower.robot_id, "")
                self._registry.claim_simulation(self, description.simulation_owner, follower)
            generation = self._camera_claims.claim(claims)
            try:
                yield
            finally:
                self._camera_claims.release(self.id, generation=generation)
        finally:
            self._registry.release_robots(self)

    async def set_control(
        self,
        config: ControlConfig | None,
        *,
        within_deg: float | None = None,
        environment_generation: int | None = None,
    ) -> None:
        """Stop the running control, hold the follower where it is, then start ``config``.

        Autopilot recording stops first, if it runs.

        Raises:
            RuntimeSessionCommandError: No environment is loaded.
            ValueError: The environment cannot run ``config`` (no leader, or no model loaded).
            WorkerStartupError: The control failed to start; the follower holds.
        """
        if isinstance(config, AutopilotControlConfig):
            raise RuntimeSessionCommandError(
                "Autopilot recording starts its own control: use start_autopilot_recording.",
                error_code="invalid_session_command",
            )
        async with self._lock:
            if config is not None:
                self._refuse_departing()
            loaded = self._environment.require("Load an environment first.")
            if isinstance(config, ModelControlConfig) and config.execution.mode == "rtc":
                # Before the running control and an open episode are stopped for a request that cannot run.
                if self._model.value is None:
                    raise ValueError("Load a model first")
                check_execution(self._model.value, config)
            try:
                if isinstance(config, TeleopControlConfig) and within_deg is not None:
                    await self._confirmed_takeover(loaded, config, within_deg, environment_generation)
                else:
                    await self._switch_control(loaded.environment, config)
            finally:
                self._emit(StateMessage(data=self.state()))

    async def _confirmed_takeover(
        self,
        loaded: LoadedEnvironment,
        config: TeleopControlConfig,
        within_deg: float,
        environment_generation: int | None,
    ) -> None:
        """Hold the lock. A manual takeover the operator confirmed for a jump of at most ``within_deg``: teleop loads
        shut, and is granted only if what it would command now (the leader after all the switching) is within that
        of a fresh follower reading, on fresh leader evidence; its first write is checked again.

        Raises:
            RuntimeSessionCommandError: ``environment_mismatch`` (another follower or load than confirmed);
                ``takeover_bound_exceeded`` (the jump grew: confirm again); ``readings_stale``; ``session_departing``.
        """
        if environment_generation is not None and environment_generation != self._epoch:
            raise RuntimeSessionCommandError(
                "Another robot or environment load than the one you confirmed; check the jump again.",
                error_code="environment_mismatch",
            )
        await self._switch_control(
            loaded.environment, config, granted=False, first_write_guard=self._first_teleop_guard(within_deg)
        )
        control = self._control.value
        refusal = "readings_stale" if control is None else await self._grant_teleop(control, within_deg)
        if refusal is None:
            return
        await self._switch_control(loaded.environment, None)
        messages = {
            "takeover_bound_exceeded": f"The leader is now more than {within_deg:g} degrees from the arm: confirm "
            "again.",
            "session_departing": "The operator is leaving this session.",
        }
        raise RuntimeSessionCommandError(
            messages.get(refusal, "No fresh readings of the leader and the arm at the handoff."), error_code=refusal
        )

    async def _switch_control(
        self,
        environment: Environment,
        config: ControlConfig | None,
        *,
        granted: bool = True,
        first_write_guard: Callable[[Any, float | None], bool] | None = None,
    ) -> None:
        """Hold the lock. One control at a time, by construction: the old one is joined before the next starts."""
        self._disarm_takeover(None)
        with self._control_fence.changing():
            if config is not None and config.type != "model":
                await self._leader_monitor.stop()  # teleop borrows the leader: no other reader meanwhile
            await self._stop_autopilot("The control was switched.")
            # An episode records one way of driving the follower; a switch mid-episode would mix two.
            await self._stop_recording()
            await self._control.unload()
            # Hold: the follower stays where it is now, not where the old control last pointed it.
            _hold(environment.store)
            if config is not None:
                await self._control.load(
                    self._watched_control(config, environment, granted=granted, first_write_guard=first_write_guard)
                )
                # Which task and settings a run used, for anyone reading the log afterwards.
                logger.info("Session {} switched to {} control: {}", self.id, config.type, _describe_control(config))

    @asynccontextmanager
    async def _watched_control(
        self,
        config: ControlConfig,
        environment: Environment,
        *,
        granted: bool = True,
        first_write_guard: Callable[[Any, float | None], bool] | None = None,
    ) -> AsyncIterator[Control]:
        if isinstance(config, TeleopControlConfig) and environment.description.autopilot:
            raise ValueError(
                "The simulation's autopilot leads this follower only while it records automatically: "
                "use Record automatically on the recording page"
            )
        try:
            await self.release_follower()  # a latched hold ignores every action until a new control is granted
            if isinstance(config, ModelControlConfig):
                await self._start_observer(environment.store, hz=config.hz)
            control = build_control(
                config, environment.store, environment.leader, self._model.value, self.bus, observer=self._observer
            )
            if not granted:
                control.gate.shut()  # nothing it writes lands until the caller grants it
            control.gate.guard = first_write_guard
            async with self._reported(_CONTROL, control):
                yield control
        finally:
            observer, self._observer = self._observer, None
            if observer is not None:
                observer.set_store(None)
                await observer.__aexit__(None, None, None)

    async def _start_observer(self, store: Store, *, hz: float) -> None:
        """Start a fresh recording for this model run; visualization is best-effort."""
        rerun_settings = get_settings().rerun
        if not rerun_settings.enabled:
            return
        observer = RerunObserver(f"{self.id}-{uuid4().hex}", settings=rerun_settings, hz=hz)
        observer.set_store(store)
        try:
            await observer.__aenter__()
        except Exception:
            logger.exception("Session {} could not start Rerun; continuing without visualization", self.id)
        else:
            self._observer = observer

    @asynccontextmanager
    async def _autopilot_control(self, control: AutopilotControl) -> AsyncIterator[Control]:
        await self.release_follower()
        async with self._reported(_CONTROL, control):
            yield control

    def check_command(self, command: str) -> None:
        """Refuse a client's manual episode command while autopilot recording runs: it starts and ends the episodes.

        Raises:
            RuntimeSessionCommandError: Refused.
        """
        if command in _MANUAL_EPISODE_COMMANDS and (shown := self._autopilot_shown) is not None and shown.running:
            raise RuntimeSessionCommandError("Stop automatic recording first.", error_code="autopilot_recording")

    async def start_autopilot_recording(self, command: StartAutopilotRecordingCommand) -> None:
        """Record the simulation's demonstrator into the loaded dataset (see ``autopilot_recording.py``).

        Its control replaces the one driving the follower now, as any control change does.

        Raises:
            RuntimeSessionCommandError: Nothing to record from or into, it runs already, or the simulation
                refuses; nothing changed. Or its control did not start: the follower holds.
        """
        async with self._lock:
            loaded = self._environment.require("Load an environment first.")
            description, endpoint = self._autopilot_preconditions(loaded, command)
            try:
                recording = AutopilotRecording(
                    bus=self.bus,
                    store=loaded.environment.store,
                    dataset_id=command.dataset_id,
                    http_url=endpoint.http_url,
                    spec=description.autopilot_spec,
                    payload=description.follower_payload,
                    options=command.options,
                    emit=lambda: self._emit(StateMessage(data=self.state())),
                    transport=self._autopilot_transport,
                )
            except ValueError as error:  # not an address on this machine
                raise RuntimeSessionCommandError(str(error), error_code="autopilot_refused") from error
            control = await recording.open()
            self._autopilot_shown = recording
            with self._control_fence.changing():
                await self._control.unload()
                _hold(loaded.environment.store)
                try:
                    await self._control.load(self._autopilot_control(control))
                except Exception:
                    await recording.abandon()
                    self._emit(StateMessage(data=self.state()))
                    raise
            self._autopilot = recording
            recording.start(self._on_autopilot_end)
            name = description.robot_names.get(description.follower.robot_id)
            logger.info("Session {} records the autopilot of {!r} ({})", self.id, name, recording.state.scene)
        self._emit(StateMessage(data=self.state()))

    def _autopilot_preconditions(
        self, loaded: LoadedEnvironment, command: StartAutopilotRecordingCommand
    ) -> tuple[EnvironmentDescription, SimulationEndpoint]:
        """Hold the lock. What autopilot recording starts from, or why it cannot start; changes nothing.

        Raises:
            RuntimeSessionCommandError: Why it cannot start.
        """
        if self._autopilot is not None:
            raise RuntimeSessionCommandError(
                "Automatic recording is already running.", error_code="autopilot_recording"
            )
        description = loaded.environment.description
        name = description.robot_names.get(description.follower.robot_id, "the follower")
        if not description.autopilot:
            raise RuntimeSessionCommandError(
                "Automatic recording needs an environment whose teleoperator is the simulation's autopilot.",
                error_code="autopilot_refused",
            )
        if description.autopilot_spec is None:
            raise RuntimeSessionCommandError(
                f"The simulation of {name!r} has no autopilot to record: update its plugin.",
                error_code="autopilot_refused",
            )
        recording = self._dataset.value
        if recording is None:
            raise RuntimeSessionCommandError("Load a dataset to record into first.", error_code="no_dataset")
        if recording.dataset.id != command.dataset_id:
            raise RuntimeSessionCommandError(
                "Another dataset is loaded than the one to record into.", error_code="dataset_changed"
            )
        if recording.status.is_recording:
            raise RuntimeSessionCommandError(
                "Save or discard the episode being recorded first.", error_code="episode_open"
            )
        endpoint = self._resolve.simulation(description.follower.robot_id) if self._resolve.simulation else None
        if endpoint is None:
            raise RuntimeSessionCommandError(
                f"Start the simulation of {name!r} from Studio first: automatic recording records only a "
                "simulation Studio started.",
                error_code="simulation_not_running",
            )
        if (
            endpoint.http_url != description.simulation_url
            or self._connected_runs.get(description.follower.robot_id, endpoint.run) != endpoint.run
        ):
            raise RuntimeSessionCommandError(
                f"The simulation of {name!r} started again since the environment connected: reload the environment.",
                error_code="environment_stale",
            )
        return description, endpoint

    async def stop_autopilot_recording(self) -> None:
        """Stop autopilot recording: the follower holds, and an episode being recorded is discarded. A no-op
        when it does not run."""
        async with self._lock:
            await self._stop_autopilot("Stopped.")
        self._emit(StateMessage(data=self.state()))

    async def _stop_autopilot(self, message: str, *, failed: bool = False) -> None:
        """Hold the lock. End autopilot recording if it runs, and take its control out: the follower holds.

        Waits for its stop (a save in progress finishes first), so nothing else touches the dataset or the
        follower meanwhile.
        """
        recording, self._autopilot = self._autopilot, None
        if recording is None:
            return
        await recording.stop(message, failed=failed)
        await self._drop_autopilot_control(recording)

    async def _drop_autopilot_control(self, recording: AutopilotRecording) -> None:
        """Hold the lock. Unload *recording*'s control if it still drives; it already wrote its hold."""
        if recording.control is not None and self._control.value is recording.control:
            await self._control.unload()

    def _on_autopilot_end(self, recording: AutopilotRecording) -> None:
        """Autopilot recording ended by itself (done, failed): take its control out, in the background."""
        task = asyncio.create_task(self._autopilot_ended(recording))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _autopilot_ended(self, recording: AutopilotRecording) -> None:
        async with self._lock:
            if self._autopilot is not recording:
                return  # stopped meanwhile, which took the control out
            self._autopilot = None
            await self._drop_autopilot_control(recording)
        self._emit(StateMessage(data=self.state()))

    def _run_now(self, description: EnvironmentDescription) -> str | None:
        """Which run of the follower's simulation serves where the description points, if known.

        Studio's own simulation knows it from its supervisor; otherwise the last one reported.
        """
        robot = description.follower.robot_id
        if self._resolve.simulation is not None and (endpoint := self._resolve.simulation(robot)) is not None:
            return endpoint.run if endpoint.http_url == description.simulation_url else None
        if (reported := self._simulations.get(robot)) is not None and reported[0] == description.simulation_url:
            return reported[1]
        return None

    def _note_connected(self, description: EnvironmentDescription, run: str | None) -> None:
        """Hold the lock. Remember which run the devices connected to: *run*, taken before they connected.

        Taken before: a simulation that starts again while (or after) the devices connect is then a
        new run when it is reported, even on the same address.
        """
        if run is not None:
            self._connected_runs[description.follower.robot_id] = run

    async def reload_environment(self) -> None:
        """Ask the environment to connect its devices again; the store and the dataset stay.

        An environment loaded from a draft is looked up again first, so that its devices connect
        to where they are now: a simulation that started again serves on another address.

        Raises:
            RuntimeSessionCommandError: No environment is loaded, or a device failed to connect;
                the environment stays loaded then, failed, to try again. Or the environment no
                longer has the robots and spec it was loaded with: load it again instead.
        """
        await self._reload(expected=None)

    async def _reload(self, *, expected: int | None, lookup_failed: Callable[[Exception], None] | None = None) -> bool:
        """Reload the environment; with *expected*, only the one of that generation, else nothing.

        The draft is looked up under the lock, unlike a load's: reloads run one at a time, each
        connecting to where the devices are when it runs, so an older one cannot undo a newer one.
        With *lookup_failed*, a failed lookup is handed to it, still under the lock, instead of
        raised: what it reports then comes before whatever the next reload reports.

        Returns:
            Whether it reloaded: ``False`` when *expected* is no longer loaded, the session closed,
            or the lookup failed and went to *lookup_failed*.
        """
        async with self._lock:
            if expected is not None and (self.closed.is_set() or self._generation != expected):
                return False
            loaded = self._environment.require("Load an environment first.")
            if self._draft is not None:
                try:
                    current = await self._resolve.environment(self._draft)
                    self._describe_again(loaded, await describe_environment(current, self._robot_factory))
                except Exception as error:
                    if lookup_failed is None:
                        raise
                    lookup_failed(error)
                    return False
            self._epoch += 1  # reconnected devices are not the ones a Prepare checked
            # The control borrows the leader, and the episode records the devices being replaced.
            await self._stop_autopilot("The environment was reloaded.")
            await self._control.unload()
            await self._stop_recording()
            # What the old devices left must not pass for what the new ones measure.
            loaded.environment.store.invalidate_all()
            try:
                run = self._run_now(loaded.environment.description)
                await self.bus.request(RELOAD, ReloadEnvironment(), CommandDone, timeout=_RELOAD_S)
                self._note_connected(loaded.environment.description, run)
            except BusRequestError as error:
                raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
            finally:
                self._emit(StateMessage(data=self.state()))
        return True

    def _describe_again(self, loaded: LoadedEnvironment, description: EnvironmentDescription) -> None:
        """Have the loaded environment connect as *description* says from its next reload; hold the lock.

        Raises:
            RuntimeSessionCommandError: It has other robots or another spec than the store and
                the claims were made for.
        """
        held = loaded.environment.description
        if description.spec != held.spec or description.robot_names.keys() != held.robot_names.keys():
            raise RuntimeSessionCommandError(
                f"Environment {held.name!r} changed since it was loaded; load it again.",
                error_code="environment_changed",
            )
        loaded.environment.description = description
        self._environment.value = replace(loaded, state=description.session_environment())

    async def follow_simulation(self, robot_id: UUID, http_url: str, run: str) -> None:
        """The simulation of *robot_id* runs at *http_url*: follow it there if the environment drives that robot.

        A simulation that starts again may serve on another address, where the loaded
        environment's cameras and leader do not look; the environment is reloaded on the new one,
        once per *run* of the simulation (a new start may reuse an address a failed follow tried).
        It runs to the end even if the caller is cancelled: a reload left halfway would outlive the
        session's teardown.
        """
        self._simulations[robot_id] = (http_url, run)
        with anyio.CancelScope(shield=True):
            await self._follow()

    async def _follow(self) -> None:
        """Follow a new run of the follower's simulation: a restart (a new instance), on any address.

        What the devices connected to is gone, so whatever drives or records the follower stops first:
        autopilot recording ends, the follower holds, an open episode is discarded, and the store
        forgets every sample. Only an idle session (no control, no episode) reloads by itself, on the
        new address; any other one reports its environment failed, to reload when the user chooses.
        A failure before the devices reload (the simulation stopped again, serves other cameras now)
        fails the environment, saying why, as nothing else would; it can be reloaded.
        """
        async with self._lock:  # a load in progress finishes first
            loaded = self._environment.value
            if self.closed.is_set() or loaded is None:
                return
            description = loaded.environment.description
            robot = description.follower.robot_id
            reported = self._simulations.get(robot)
            if description.simulation_url is None or reported is None:
                return
            target, run = reported
            connected = self._connected_runs.get(robot)
            if target == description.simulation_url and connected in {None, run}:
                # Same address and run, or loaded before this session heard of the simulation: it
                # connected to the one serving there now.
                self._connected_runs[robot] = run
                return
            generation = self._generation
            if self._followed == (generation, run, target):
                return
            self._followed = (generation, run, target)
            name = description.robot_names.get(robot)
            busy = self._autopilot is not None or self._control.value is not None or self._recording_open()
            if busy:
                message = f"The simulation of {name!r} started again; reload the environment to go on."
                logger.info("Session {}: {}", self.id, message)
                await self._stop_autopilot(f"The simulation of {name!r} started again.", failed=True)
                await self._control.unload()
                await self._stop_recording()
                loaded.environment.store.invalidate_all()
                loaded.environment.failure = message  # what Start checks, as for a device that failed
                publish_status(self.bus, ENVIRONMENT, "failed", message)
                self._emit(StateMessage(data=self.state()))
                return
        logger.info(
            "Session {}: the simulation of {!r} runs again at {}; reloading the environment", self.id, name, target
        )

        def lookup_failed(error: Exception) -> None:
            message = f"The simulation of {name!r} started again at {target}: {_command_error(error).message}"
            logger.warning("Session {} could not follow: {}", self.id, message)
            if not self.closed.is_set():  # a stop waits for this lookup; the closing session reports nothing
                loaded.environment.failure = message  # what Start checks, as for a device that failed
                publish_status(self.bus, ENVIRONMENT, "failed", message)

        try:
            await self._reload(expected=generation, lookup_failed=lookup_failed)
        except Exception as error:
            # The devices did not reconnect: the environment reported that itself, failed.
            logger.warning("Session {} could not follow: {}", self.id, _command_error(error).message)

    def _recording_open(self) -> bool:
        recording = self._dataset.value
        return recording is not None and recording.status.is_recording

    async def unload_environment(self) -> None:
        """Stop the control and disconnect the environment. A no-op when none is loaded.

        The store and the dataset stay, until an environment with another spec needs a new store.
        """
        async with self._lock:
            if (environment := self.environment) is None:
                return
            await self._stop_autopilot("The environment was unloaded.")
            await self._control.unload()
            await self._environment.unload()
            self._draft = None
            self._generation += 1
            self._epoch += 1
            self._connected_runs.clear()
            logger.info("Session {} unloaded environment {!r}", self.id, environment.name)
        self._emit(StateMessage(data=self.state()))

    async def load_dataset(self, dataset: Dataset, fps: int | None = None) -> None:
        """Start recording into ``dataset`` from the environment's store, at ``fps`` if it has nothing recorded yet.

        Raises:
            RuntimeSessionCommandError: No environment is loaded.
            FeatureSpecMismatchError: The dataset was recorded with joints or cameras this environment lacks.
            WorkerStartupError: The dataset could not be opened for recording.
        """
        async with self._lock:
            environment = self._environment.require("Load an environment first.")
            await self._stop_autopilot("Another dataset was loaded.")
            # Swapping: the loaded one is finished (copied back) first.
            await self._dataset.unload()
            await self._dataset.load(self._recording(dataset, environment.robot_type, fps))
            logger.info("Session {} records into dataset {!r}", self.id, dataset.name)
        self._emit(StateMessage(data=self.state()))

    def _recording(self, dataset: Dataset, robot_type: str, fps: int | None) -> Recording:
        # The store is there with any environment, even one that failed to connect.
        return Recording(dataset, self.id, cast("Store", self._store), robot_type, fps)

    def _can_keep_extra_model(self) -> bool:
        """Whether available memory leaves enough headroom to keep another model worker resident."""
        return _available_memory_bytes() >= _MODEL_CACHE_HEADROOM_BYTES + _ESTIMATED_MODEL_BYTES

    def _cancel_prefetch(self) -> None:
        task, self._prefetch_task, self._prefetch_key = self._prefetch_task, None, None
        if task is not None and not task.done():
            task.cancel()

    async def _close_cached_entry(self, stack: AsyncExitStack) -> None:
        with anyio.CancelScope(shield=True):
            try:
                await stack.aclose()
            except WorkerExitUnconfirmedError as error:
                self._candidates_unconfirmed.append(error.worker)
            except Exception:
                logger.exception("Session {}: closing a cached model worker failed", self.id)

    async def _clear_model_cache(self) -> None:
        """Close every parked model worker in the cache."""
        entries = list(self._model_cache.values())
        self._model_cache.clear()
        for stack, _model in entries:
            await self._close_cached_entry(stack)

    async def _trim_model_cache(self, *, reserve_for_load: bool) -> None:
        """Evict dead or LRU parked workers until cache size and memory headroom constraints hold."""
        for key in list(self._model_cache):
            stack, cached = self._model_cache[key]
            if not cached.is_alive:
                del self._model_cache[key]
                await self._close_cached_entry(stack)
        threshold = _MODEL_CACHE_HEADROOM_BYTES + (_ESTIMATED_MODEL_BYTES if reserve_for_load else 0)
        while self._model_cache and (
            len(self._model_cache) > _MODEL_CACHE_MAX_PARKED or _available_memory_bytes() < threshold
        ):
            evicted_key, (stack, evicted) = self._model_cache.popitem(last=False)
            logger.info(
                "Session {} evicted cached model {!r} ({}, {}) to keep memory headroom",
                self.id,
                evicted.model.name,
                evicted_key[1],
                evicted_key[2],
            )
            await self._close_cached_entry(stack)

    async def _park_active_model(self, environment: Environment) -> None:
        """Hold the lock. Stop any model control, then park the active worker in cache if memory allows, else close."""
        if (control := self._control.value) is not None and isinstance(control.config, ModelControlConfig):
            await self._switch_control(environment, None)
        active = self._model.value
        if active is None:
            return
        if active.is_alive and _MODEL_CACHE_MAX_PARKED > 0 and self._can_keep_extra_model():
            detached = self._model.detach()
            if detached is not None:
                stack, model = detached
                model.set_active(active=False)
                key = _model_key(model.model.id, model.backend, model.device, model.variant)
                if (old := self._model_cache.pop(key, None)) is not None:
                    await self._close_cached_entry(old[0])
                self._model_cache[key] = (stack, model)
                logger.info(
                    "Session {} parked model {!r} ({}, {}) in warm cache ({} parked)",
                    self.id,
                    model.model.name,
                    model.backend,
                    model.device,
                    len(self._model_cache),
                )
                return
        await self._model.unload()

    async def _pop_cached_model(self, key: _ModelKey) -> tuple[AsyncExitStack, ProcessModel] | None:
        entry = self._model_cache.pop(key, None)
        if entry is None:
            return None
        stack, model = entry
        if not model.is_alive:
            await self._close_cached_entry(stack)
            return None
        return stack, model

    async def load_model(self, model: Model, backend: str, device: str, variant: VariantId = "original") -> None:
        """Load one of ``model``'s exports in its own process, replacing a loaded model.

        Reuses a warm cached worker instantly when present; otherwise parks the outgoing worker in cache if
        sufficient memory headroom remains, and loads the new export outside the session lock.

        Raises:
            RuntimeSessionCommandError: No environment is loaded.
            ValueError: The model has no such export, or does not fit the environment.
            WorkerStartupError: The model could not be loaded.
        """
        key = _model_key(model.id, backend, device, variant)
        if self._prefetch_key == key and (prefetch := self._prefetch_task) is not None and not prefetch.done():
            with contextlib.suppress(BaseException):
                await asyncio.shield(prefetch)
        elif self._prefetch_task is not None and not self._prefetch_task.done():
            self._cancel_prefetch()

        async with self._model_loading:  # one model load at a time
            async with self._lock:
                environment = self._environment.require("Load an environment first.")
                current = self._model.value
                if (
                    current is not None
                    and current.is_alive
                    and _model_key(current.model.id, current.backend, current.device, current.variant) == key
                ):
                    return
                if (cached := await self._pop_cached_model(key)) is not None:
                    stack, warm = cached
                    await self._park_active_model(environment.environment)
                    warm.set_active(active=True)
                    self._model.adopt(stack, warm)
                    await self._trim_model_cache(reserve_for_load=False)
                    logger.info(
                        "Session {} switched to cached model {!r} ({}, {})", self.id, model.name, backend, device
                    )
                    self._emit(StateMessage(data=self.state()))
                    return

                generation = self._generation
                with self._registry.reading_model_export(model.id, backend, variant):
                    candidate = self._process_model(model, backend, device, variant)
                await self._park_active_model(environment.environment)
                await self._trim_model_cache(reserve_for_load=True)
            self._emit(StateMessage(data=self.state()))
            # The slow part (a model can take minutes to load) runs without the session's lock, so a hold, a stop,
            # a takeover or End session never waits behind it.
            stack = AsyncExitStack()
            loading = asyncio.current_task()
            if loading is not None:
                self._model_loads.add(loading)  # End cancels it and waits for its worker, though no slot holds it
            try:
                await stack.enter_async_context(self._leased_model(candidate))
                async with self._lock:
                    if self.closed.is_set() or self._generation != generation or self._environment.value is None:
                        raise RuntimeSessionCommandError(
                            "The environment changed while the model loaded; load it again.",
                            error_code="environment_changed",
                        )
                    await self._model.unload()  # nothing else loads one meanwhile; never two
                    self._model.adopt(stack, candidate)
            except BaseException:
                with anyio.CancelScope(shield=True):
                    try:
                        await stack.aclose()
                    except WorkerExitUnconfirmedError as error:
                        self._candidates_unconfirmed.append(error.worker)
                raise
            finally:
                self._model_loads.discard(loading)  # type: ignore[arg-type]
            logger.info("Session {} loaded model {!r} ({}, {})", self.id, model.name, backend, device)
        self._emit(StateMessage(data=self.state()))

    def schedule_prefetch(self, model: Model, backend: str, device: str, variant: VariantId = "original") -> None:
        """Best-effort background preload of ``model`` into the warm cache while another model runs.

        Only runs when enough memory headroom is available; failures are logged and ignored so the active
        trial is never disturbed.
        """
        key = _model_key(model.id, backend, device, variant)
        if self.closed.is_set() or self._environment.value is None or self._store is None:
            return
        current = self._model.value
        if (
            current is not None
            and current.is_alive
            and _model_key(current.model.id, current.backend, current.device, current.variant) == key
        ):
            return
        if key in self._model_cache and self._model_cache[key][1].is_alive:
            return
        if self._prefetch_key == key and self._prefetch_task is not None and not self._prefetch_task.done():
            return
        if not self._can_keep_extra_model():
            logger.info(
                "Session {}: skipping background prefetch of {!r} (available memory {:.1f} GiB)",
                self.id,
                model.name,
                _available_memory_bytes() / 1024**3,
            )
            return
        self._cancel_prefetch()
        self._prefetch_key = key
        self._prefetch_task = asyncio.create_task(
            self._prefetch_model(model, backend, device, variant),
            name=f"prefetch-{self.id}-{model.id}",
        )

    def _is_model_warm(self, key: _ModelKey) -> bool:
        """Whether ``key`` is already alive as the active model or parked in the warm cache."""
        current = self._model.value
        if (
            current is not None
            and current.is_alive
            and _model_key(current.model.id, current.backend, current.device, current.variant) == key
        ):
            return True
        return key in self._model_cache and self._model_cache[key][1].is_alive

    async def _prepare_prefetch(
        self, model: Model, backend: str, device: str, variant: VariantId
    ) -> tuple[int, ProcessModel] | None:
        key = _model_key(model.id, backend, device, variant)
        async with self._lock:
            if self.closed.is_set() or self._environment.value is None or self._store is None:
                return None
            if self._is_model_warm(key):
                return None
            await self._trim_model_cache(reserve_for_load=True)
            if not self._can_keep_extra_model():
                return None
            with self._registry.reading_model_export(model.id, backend, variant):
                candidate = self._process_model(model, backend, device, variant, report_status=False)
            return self._generation, candidate

    async def _prefetch_model(self, model: Model, backend: str, device: str, variant: VariantId) -> None:
        key = _model_key(model.id, backend, device, variant)
        try:
            async with self._model_loading:
                prepared = await self._prepare_prefetch(model, backend, device, variant)
                if prepared is None:
                    return
                generation, candidate = prepared
                stack = AsyncExitStack()
                loading = asyncio.current_task()
                if loading is not None:
                    self._model_loads.add(loading)
                try:
                    logger.info(
                        "Session {} prefetching next model {!r} ({}, {}) in background",
                        self.id,
                        model.name,
                        backend,
                        device,
                    )
                    await stack.enter_async_context(self._leased_model(candidate))
                    async with self._lock:
                        if self.closed.is_set() or self._generation != generation or self._environment.value is None:
                            await self._close_cached_entry(stack)
                            return
                        if (old := self._model_cache.pop(key, None)) is not None:
                            await self._close_cached_entry(old[0])
                        self._model_cache[key] = (stack, candidate)
                        await self._trim_model_cache(reserve_for_load=False)
                        logger.info(
                            "Session {} prefetched model {!r} ({}, {}) into warm cache",
                            self.id,
                            model.name,
                            backend,
                            device,
                        )
                except BaseException:
                    await self._close_cached_entry(stack)
                    raise
                finally:
                    self._model_loads.discard(loading)  # type: ignore[arg-type]
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("Session {}: background prefetch of {!r} failed: {}", self.id, model.name, error)
        finally:
            if self._prefetch_key == key:
                self._prefetch_key = None
                self._prefetch_task = None

    def _process_model(
        self,
        model: Model,
        backend: str,
        device: str,
        variant: VariantId = "original",
        *,
        report_status: bool = True,
    ) -> ProcessModel:
        # The store is there with any environment, even one that failed to connect.
        return ProcessModel(
            model,
            self.id,
            cast("Store", self._store),
            backend=backend,
            device=device,
            variant=variant,
            report_status=report_status,
        )

    @asynccontextmanager
    async def _leased_model(self, model: ProcessModel) -> AsyncIterator[ProcessModel]:
        with self._registry.reading_model_export(model.model.id, model.backend, model.variant):
            async with model:
                yield model

    async def unload_model(self) -> None:
        """Stop a model control, then unload the active model and clear the warm cache."""
        self._cancel_prefetch()
        async with self._lock:
            if (loaded := self._environment.value) is not None:
                await self._unload_model(loaded.environment)
            else:
                await self._model.unload()
            await self._clear_model_cache()
        self._emit(StateMessage(data=self.state()))

    async def _unload_model(self, environment: Environment) -> None:
        """Hold the lock. A control driving the follower with the model holds it first."""
        if (control := self._control.value) is not None and isinstance(control.config, ModelControlConfig):
            await self._switch_control(environment, None)
        await self._model.unload()

    async def unload_dataset(self) -> UnloadDatasetResult | None:
        """Stop recording and copy what was recorded back into the dataset. A no-op when none is loaded.

        Unloading is as before; only what the dataset worker reports about it is read afterwards.

        Returns:
            When only removing the cache failed, a result with that ``warning``: after the recording was saved,
            after it was copied following a failed Accept (not confirmed), or when there was nothing to save.

        Raises:
            RuntimeSessionCommandError: ``recording_not_saved`` when finalizing failed, before anything was copied
                (the message names where the recording was left); ``recording_outcome_unknown`` when copying back
                did not end cleanly or the worker failed for another reason. The dataset is unloaded either way.
        """
        recording, failure = await self._unload_dataset()
        if recording is None or failure is None:
            return None
        name = recording.dataset.name
        if _failed_with(failure, RecordingCleanupError):
            warning = f"The recording was saved into dataset {name!r}, but {_message(failure)}"
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, UnconfirmedCleanupError):
            warning = f"The recording was copied into dataset {name!r}, but {_message(failure)}. Check the dataset."
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, UnusedCacheCleanupError):
            warning = f"No episode was accepted, so nothing was copied into dataset {name!r}, but {_message(failure)}"
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, RecordingNotSavedError):
            raise RuntimeSessionCommandError(
                f"The recording was not saved into dataset {name!r}: {_message(failure)}",
                error_code="recording_not_saved",
            )
        if _failed_with(failure, RecordingOutcomeUnknownError):
            raise RuntimeSessionCommandError(
                f"Studio could not tell whether the recording into dataset {name!r} was saved: {_message(failure)}.",
                error_code="recording_outcome_unknown",
            )
        raise RuntimeSessionCommandError(
            f"Studio could not tell whether the recording into dataset {name!r} was saved; its worker failed "
            f"({failure}).",
            error_code="recording_outcome_unknown",
        )

    async def _unload_dataset(self) -> tuple[Recording | None, str | None]:
        """Unload the dataset as before; what was loaded, and why its worker failed, if it did."""
        async with self._lock:
            await self._stop_autopilot("The dataset was unloaded.")
            recording = self._dataset.value
            await self._dataset.unload()
        self._emit(StateMessage(data=self.state()))
        return recording, recording.failure if recording is not None else None

    async def _unload_dataset_command(self, _command: UnloadDatasetCommand) -> BaseModel:
        """``unload_dataset`` for a client: the ack carries a cleanup warning, when there is one."""
        try:
            return await self.unload_dataset() or CommandDone()
        except Exception as error:
            raise _command_error(error) from error

    async def start_episode(self, command: StartEpisodeCommand) -> RecordingStatus:
        """Open an episode, unless the environment has failed: it would record nothing that moves.

        Only reads the session's state; the dataset worker then checks the task and the free disk, as before.

        Raises:
            RuntimeSessionCommandError: ``command_unavailable`` without a dataset, as before, ``environment_failed``,
                or what the dataset worker refused (``task_required``, ``episode_open``, ``low_disk``, ...).
        """
        if self._dataset.value is None:
            raise RuntimeSessionCommandError(
                "Nothing can start_episode right now; load what it needs first.", error_code="command_unavailable"
            )
        loaded = self._environment.value
        if loaded is not None and loaded.environment.failure is not None:
            raise RuntimeSessionCommandError(
                f"The environment failed ({loaded.environment.failure}). Reload it, then start the episode.",
                error_code="environment_failed",
            )
        # The control the episode is tagged with. Not sampled under the session's lock, which stopping autopilot
        # recording holds while that recording may be starting an episode of its own. The control fence covers the
        # whole of every transition instead: none may be under way now, and none may overlap the start.
        fence = self._control_fence
        if fence.active:
            raise RuntimeSessionCommandError(
                "The control is changing. Start the episode once it has.", error_code="control_changing"
            )
        generation = fence.generation
        control = self._control.value
        tagged = dataset_rpc.StartTaggedEpisode(**command.model_dump(), kind=self._episode_kind(control))
        try:
            # Within the client's own deadline, which the worker checks again just before it opens the episode,
            # and without a thread of its own, so the start takes one executor thread (the socket's), as on main.
            status = await self.bus.request_in_loop(
                dataset_rpc.START, tagged, RecordingStatus, timeout=_COMMAND_WAIT_S, deadline=DEADLINE.get()
            )
        except BusRequestError as error:
            raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
        except NoResponderError as error:
            raise RuntimeSessionCommandError(
                "Nothing can start_episode right now; load what it needs first.", error_code="command_unavailable"
            ) from error
        except TimeoutError as error:
            raise RuntimeSessionCommandError(
                "start_episode did not finish in time", error_code="command_timeout"
            ) from error
        if fence.active or fence.generation != generation:
            # A control transition overlapped the start: its discard may have come before the episode opened, or the
            # new control is still loading, and the episode would carry a control it does not have. Undo exactly
            # this start: by its token, so a later episode that replaced it is never touched.
            await self._discard_started_episode(command, status.start_token)
            raise RuntimeSessionCommandError(
                "The control changed while the episode started, so it was not recorded. Start it again.",
                error_code="control_changed",
            )
        return status

    async def start_model_episode(self, command: StartModelEpisodeCommand) -> ModelEpisodeStarted:
        """Open a model episode, then hand the follower to the loaded model: one step, under the session's lock.

        The episode opens first (tagged as driven by the model), so the run is recorded from its first moment;
        then the model control loads. Refused before anything opens if the loaded model is not ``expect``. If the
        control fails, the episode is discarded by its token and the follower holds.

        Raises:
            RuntimeSessionCommandError: ``model_mismatch``, ``dataset_mismatch``, ``episode_open``,
                ``environment_failed``, ``autopilot_running``; ``episode_start_failed`` or ``control_start_failed``
                (the half that failed; nothing is left open and nothing drives).
        """
        async with self._locked_until(command.deadline, command.episode_id):
            loaded = self._environment.require("Load an environment first.")
            environment = loaded.environment
            if (command.follower_id is not None and loaded.state.robot_id != command.follower_id) or (
                command.environment_generation is not None and command.environment_generation != self._epoch
            ):
                raise RuntimeSessionCommandError(
                    "Another robot or environment is loaded than the one this run checked; prepare it again.",
                    error_code="environment_mismatch",
                )
            if environment.failure is not None:
                raise RuntimeSessionCommandError(
                    f"The environment failed ({environment.failure}). Reload it first.",
                    error_code="environment_failed",
                )
            if self._autopilot is not None:
                raise RuntimeSessionCommandError("Autopilot recording runs.", error_code="autopilot_running")
            self._refuse_departing()
            self._check_follower_reading()
            self._disarm_takeover(None)
            model = self._start_model(command)
            if command.control.execution.mode == "rtc":
                check_execution(model, command.control)
            try:
                with self._control_fence.changing():
                    # From here on the Start has taken the follower from what drove it: whatever fails later, only
                    # a hold receipt (or a verified teardown) says the arm holds.
                    self._start_touched.add(command.episode_id)
                    await self._control.unload()
                    _hold(environment.store)
                    token = await self._open_model_episode(command)
                    self._opened_starts[command.episode_id] = token  # kept until discarded or handed over
                    try:
                        await self._load_and_grant(command, loaded, token)
                    except asyncio.CancelledError:
                        # Cancelled (the runner's Start budget ran out): nothing awaited here any more. The control's
                        # writes stop and the arm latches now; the opened episode is kept by its token for the
                        # runner to discard once the arm holds (``discard_opened``).
                        self._model_grant = None
                        if (started := self._control.value) is not None:
                            started.gate.revoke()
                        self.latch_now()
                        raise
                    except Exception as error:
                        await self._roll_back_start(command, environment, token)
                        if isinstance(error, RuntimeSessionCommandError) and error.error_code in _START_ENDED:
                            raise
                        raise RuntimeSessionCommandError(
                            f"The model could not take over: {error}", error_code="control_start_failed"
                        ) from error
            finally:
                self._emit(StateMessage(data=self.state()))
            acked = datetime.datetime.now(tz=datetime.UTC)
            logger.info("Session {} started model episode {}: {}", self.id, command.episode_id, command.task)
            return ModelEpisodeStarted(start_token=token, control_acked_at=acked, model=model.state())

    async def _load_and_grant(self, command: StartModelEpisodeCommand, loaded: LoadedEnvironment, token: str) -> None:
        """Hold the lock. Load the model control shut, then grant it, every check made at the grant itself."""
        # Loaded with its gate shut: through release, observer start-up and worker entry, none of its actions reaches
        # the store. Only the grant below opens it.
        self._check_start_alive(command)
        control = await self._control.load(self._watched_control(command.control, loaded.environment, granted=False))
        # The episode it records into must still be open (a lost camera discards it).
        await self._check_episode_open(token, command)
        # The grant: everything checked at the very moment the model may move the arm.
        self._check_start_alive(command)
        self._refuse_departing()
        self._check_still_ours(command, loaded)
        self._check_follower_reading()
        control.gate.grant()
        self._model_grant = (command.episode_id, token, control)  # it drives only while that episode is open
        self._opened_starts.pop(command.episode_id, None)

    async def _roll_back_start(self, command: StartModelEpisodeCommand, environment: Environment, token: str) -> None:
        """Hold the lock. Nothing drives, the arm latches again at once, and the opened episode is discarded."""
        await self._control.unload()
        _hold(environment.store)
        self.latch_now()  # released for the control: latched again at once; the runner asks the receipt
        start = StartEpisodeCommand(request_id="", task=command.task, dataset_id=command.dataset_id)
        await self._discard_started_episode(start, token)
        self._opened_starts.pop(command.episode_id, None)

    def _start_model(self, command: StartModelEpisodeCommand) -> ProcessModel:
        """The loaded model, if it and the recording are what the Start expects, with no episode open.

        Raises:
            RuntimeSessionCommandError: ``model_mismatch``, ``dataset_mismatch``, ``episode_open``.
        """
        model = self._model.value
        expect = command.expect
        if model is None or (model.model.id, model.backend, model.variant, model.device) != (
            expect.model_id,
            expect.backend,
            expect.variant,
            expect.device,
        ):
            raise RuntimeSessionCommandError(
                "The loaded model is not the one this run needs; prepare it again.", error_code="model_mismatch"
            )
        recording = self._dataset.value
        if recording is None or recording.dataset.id != command.dataset_id:
            raise RuntimeSessionCommandError(
                "The run's dataset is not the one loaded; prepare it again.", error_code="dataset_mismatch"
            )
        if recording.status.is_recording:
            raise RuntimeSessionCommandError("An episode is already open.", error_code="episode_open")
        return model

    async def discard_opened(self, episode_id: str, dataset_id: UUID) -> None:
        """Discard the episode a cancelled Start opened, that exact one (by its start token, or its id if the token
        never came back), once the arm holds. Nothing if it is not open.

        Raises:
            RuntimeSessionCommandError: The recorder refused, or the episode is still open after (``episode_open``).
        """
        token = self._opened_starts.get(episode_id)
        async with self._locked_unless_closed():
            status = await self.bus.request(dataset_rpc.STATUS, dataset_rpc.Empty(), RecordingStatus, timeout=5.0)
            if status.is_recording and (status.episode_id == episode_id or status.start_token == token):
                if token is not None:
                    start = StartEpisodeCommand(request_id="", task="", dataset_id=dataset_id)
                    await self._discard_started_episode(start, token)
                else:
                    discard = DiscardEpisodeCommand(request_id="", dataset_id=dataset_id, episode_id=episode_id)
                    await self.bus.request(command_key("discard_episode"), discard, RecordingStatus, timeout=5.0)
                status = await self.bus.request(dataset_rpc.STATUS, dataset_rpc.Empty(), RecordingStatus, timeout=5.0)
                if status.is_recording and status.episode_id == episode_id:
                    raise RuntimeSessionCommandError(
                        "The episode of the cancelled Start is still open.", error_code="episode_open"
                    )
            self._opened_starts.pop(episode_id, None)
        self._emit(StateMessage(data=self.state()))

    def episode_lost(self, episode_id: str) -> str | None:
        """Why the episode a model drove was lost (the recorder discarded it), or ``None``."""
        return self._lost.get(episode_id)

    def start_touched(self, token: str) -> bool:
        """Whether the Start with this token (its episode id) took the follower from what drove it."""
        return token in self._start_touched

    async def _check_episode_open(self, token: str, command: StartModelEpisodeCommand) -> None:
        """Raises: RuntimeSessionCommandError: ``episode_start_failed``: the opened episode is no longer open."""
        budget = 2.0 if command.deadline is None else max(0.1, min(2.0, command.deadline - time.monotonic()))
        try:
            status = await self.bus.request(dataset_rpc.STATUS, dataset_rpc.Empty(), RecordingStatus, timeout=budget)
        except Exception as error:
            raise RuntimeSessionCommandError(
                f"The recording did not say whether the episode is still open: {error}",
                error_code="episode_start_failed",
            ) from error
        if not status.is_recording or status.start_token != token:
            raise RuntimeSessionCommandError(
                "The episode closed before the model could take over (a camera stopped?); nothing moved.",
                error_code="episode_start_failed",
            )

    def cancel_start(self, token: str) -> None:
        """Stop during Start: the Start with this token (its episode id) never hands the follower to the model."""
        self._cancelled_starts.add(token)

    def _check_start_alive(self, command: StartModelEpisodeCommand) -> None:
        """Raises: RuntimeSessionCommandError: ``start_cancelled`` or ``start_expired``."""
        if command.episode_id in self._cancelled_starts:
            raise RuntimeSessionCommandError("The Start was stopped.", error_code="start_cancelled")
        if command.deadline is not None and time.monotonic() > command.deadline:
            raise RuntimeSessionCommandError("The Start expired.", error_code="start_expired")

    def _check_still_ours(self, command: StartModelEpisodeCommand, loaded: LoadedEnvironment) -> None:
        """Raises: RuntimeSessionCommandError: ``session_closed`` or ``environment_mismatch``."""
        if self.closed.is_set():
            raise RuntimeSessionCommandError("The session closed.", error_code="session_closed")
        if self._environment.value is not loaded or (
            command.environment_generation is not None and command.environment_generation != self._epoch
        ):
            raise RuntimeSessionCommandError(
                "The environment changed while the Start ran.", error_code="environment_mismatch"
            )

    def _check_follower_reading(self) -> None:
        """A model takes over only from a present, finite, fresh follower reading.

        Raises:
            RuntimeSessionCommandError: ``follower_stale``.
        """
        reading, age = self.follower_reading()
        if (
            reading is None
            or age is None
            or age > FRESH_S
            or not all(math.isfinite(value) for value in reading.values())
        ):
            raise RuntimeSessionCommandError(
                "No fresh reading of the arm: reconnect it before starting.", error_code="follower_stale"
            )

    @property
    def environment_generation(self) -> int:
        """Which environment load (or reload) this is: a Prepare records it, and its Start must still see it."""
        return self._epoch

    @asynccontextmanager
    async def _locked_until(self, deadline: float | None, token: str) -> AsyncIterator[None]:
        """The session's lock, waited for no longer than ``deadline`` and only while the Start is not cancelled.

        Raises:
            RuntimeSessionCommandError: ``start_expired``, ``start_cancelled`` or ``session_closed``.
        """
        if deadline is None:
            async with self._locked_unless_closed():
                yield
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeSessionCommandError("The Start expired.", error_code="start_expired")
        try:
            await asyncio.wait_for(self._lock.acquire(), remaining)
        except TimeoutError as error:
            raise RuntimeSessionCommandError(
                "The Start expired while the session was busy.", error_code="start_expired"
            ) from error
        try:
            if token in self._cancelled_starts:
                raise RuntimeSessionCommandError("The Start was stopped.", error_code="start_cancelled")
            if self.closed.is_set():
                raise RuntimeSessionCommandError("The session closed.", error_code="session_closed")
            yield
        finally:
            self._lock.release()

    async def _open_model_episode(self, command: StartModelEpisodeCommand) -> str:
        """Hold the lock. Open the episode as a model run; its start token.

        Raises:
            RuntimeSessionCommandError: ``episode_start_failed``.
        """
        loaded = self._environment.value
        kind = EpisodeKind(
            robot=None if loaded is None else ("sim" if loaded.environment.description.simulated else "real"),
            control="model",
        )
        tagged = dataset_rpc.StartTaggedEpisode(
            request_id="",
            task=command.task,
            dataset_id=command.dataset_id,
            episode_id=command.episode_id,
            kind=kind,
        )
        budget = _COMMAND_WAIT_S if command.deadline is None else command.deadline - time.monotonic()
        if budget <= 0:
            raise RuntimeSessionCommandError("The Start expired before the episode opened.", error_code="start_expired")
        try:
            status = await self.bus.request(dataset_rpc.START, tagged, RecordingStatus, timeout=budget)
        except (BusRequestError, NoResponderError, TimeoutError) as error:
            raise RuntimeSessionCommandError(
                f"The episode did not open: {error}", error_code="episode_start_failed"
            ) from error
        return status.start_token or ""

    async def hold(self, episode_id: str = "") -> HeldReply:
        """Take the follower from whatever drives it and hold it, leaving the open episode open.

        Latched at once, before any lock (the early latch). The receipt returned is fresh proof, asked after the
        control is gone and under the lock, of the worker installed then (its instance id), and only if no
        reconnect or release came after that request: otherwise it is asked again, and after ``_HOLD_TRIES`` it is
        ``hold_superseded``, never a success.

        Raises:
            RuntimeSessionCommandError: No environment; ``session_closed`` (it closed while the hold waited);
                ``hold_superseded``; ``follower_changed``.
        """
        self._environment.require("Load an environment first.")
        self._model_grant = None  # a deliberate end: the recording's end is not a loss
        self.latch_now()  # revoked and latched before any lock, join or recorder work
        for _ in range(_HOLD_TRIES):
            async with self._locked_unless_closed():
                # Whatever the recorder's state: holding never waits for, or depends on, the episode. Which episode
                # to save or discard is decided only afterwards (``_end_held_episode``).
                loaded = self._environment.require("Load an environment first.")
                try:
                    with self._control_fence.changing():
                        await self._control.unload()
                        _hold(loaded.environment.store)
                finally:
                    self._emit(StateMessage(data=self.state()))
                instance, releases, epoch = loaded.environment.follower_instance, self._releases, self._epoch
                confirming = asyncio.ensure_future(self._robot_holds(loaded.state.robot_id, instance))
            try:
                held = await confirming
            except BaseException:
                confirming.cancel()
                raise
            current = self._environment.value
            if (
                instance is not None
                and current is loaded
                and self._epoch == epoch
                and self._releases == releases
                and current.environment.follower_instance == held.instance == instance
            ):
                logger.info(
                    "Session {} holds follower worker {} (latch {}, release {}), episode {}",
                    self.id,
                    held.instance,
                    held.latch,
                    held.releases,
                    episode_id,
                )
                return HeldReply(held_at=held.held_at)
            logger.warning("Session {}: the follower changed or was released while it confirmed; asking again", self.id)
        raise RuntimeSessionCommandError(
            "The follower kept changing (a reconnect or a new control) before it confirmed; it is not known to hold.",
            error_code="hold_superseded",
        )

    def _priority_stop(self) -> None:
        """As the session closes, before any teardown lock: no control write lands, and the follower is asked to
        latch (once, unanswered; the teardown confirms by the worker's exit)."""
        if (control := self._control.value) is not None:
            control.gate.revoke()
        if self._environment.value is None or self._bus is None:
            return
        asking = asyncio.ensure_future(
            self.bus.request(
                hold_key(f"{ENVIRONMENT}/follower"), self._hold_request(None), HoldReceipt, timeout=_HOLD_ASK_S
            )
        )
        asking.add_done_callback(_ignore_result)

    def latch_now(self) -> None:
        """Priority stop, outside every lock: no write of the running control lands any more, and the follower's
        worker is asked to latch now. Answers nothing: ``hold`` waits for the receipt."""
        if (control := self._control.value) is not None:
            control.gate.revoke()
        loaded = self._environment.value
        if loaded is None or self.closed.is_set():
            return
        if self._latching is None or self._latching.done():
            self._latching = asyncio.ensure_future(self._robot_holds(loaded.state.robot_id))
            self._latching.add_done_callback(_ignore_result)

    async def _robot_holds(self, robot_id: UUID | None, instance: str | None = None) -> HoldReceipt:
        """Ask the follower's robot worker to hold, and wait for its answer: the only proof the arm holds.

        A frozen or dead worker never answers: this keeps asking until it does or the session closes.

        Raises:
            RuntimeSessionCommandError: ``session_closed``; ``follower_changed``; or what the worker refused.
        """
        key = hold_key(f"{ENVIRONMENT}/follower")
        request = self._hold_request(robot_id)
        request.instance = instance
        warned = False
        while not self.closed.is_set():
            try:
                receipt = await self.bus.request(key, request, HoldReceipt, timeout=_HOLD_ASK_S)
            except (TimeoutError, NoResponderError) as error:
                if not warned:
                    logger.warning("Session {}: the follower has not confirmed its hold yet ({})", self.id, error)
                    warned = True
                with contextlib.suppress(TimeoutError):  # nothing serves it (yet): ask again shortly
                    await asyncio.wait_for(self.closed.wait(), 0.2)
                continue
            except BusRequestError as error:
                raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
            if robot_id is not None and receipt.robot_id != str(robot_id):
                raise RuntimeSessionCommandError("Another follower answered the hold.", error_code="follower_changed")
            return receipt
        raise RuntimeSessionCommandError("The session closed.", error_code="session_closed")

    def _hold_request(self, robot_id: UUID | None = None) -> HoldRequest:
        """How the follower proves a hold is applied, per joint, from each joint's unit; the gripper unchecked."""
        loaded = self._environment.value
        joints = loaded.environment.description.joints if loaded is not None else ()
        names = loaded.environment.description.spec.joint_names if loaded is not None else ()
        by_name = {joint.name: joint for joint in joints}
        near, settle = [], []
        for name in names:
            joint = by_name.get(name)
            if joint is not None and joint.role == "gripper":
                tolerance = (_UNCHECKED, _UNCHECKED)
            else:
                tolerance = _HOLD_TOLERANCE.get(joint.unit if joint is not None else "unknown", _HOLD_TOLERANCE["deg"])
            near.append(tolerance[0])
            settle.append(tolerance[1])
        return HoldRequest(near=near, settle=settle, robot_id=None if robot_id is None else str(robot_id))

    async def release_follower(self) -> None:
        """Let the follower's robot worker follow ``action`` again after a hold: a new control (or a move) drives.

        Raises:
            RuntimeSessionCommandError: ``release_failed``: the worker did not take it, so it stays held.
        """
        self._releases += 1  # from here on, an earlier hold receipt proves nothing
        try:
            await self.bus.request(
                release_key(f"{ENVIRONMENT}/follower"), CommandDone(), CommandDone, timeout=_RELEASE_ASK_S
            )
        except (TimeoutError, NoResponderError, BusRequestError) as error:
            raise RuntimeSessionCommandError(
                f"The arm did not take the new control and stays held: {error}", error_code="release_failed"
            ) from error

    async def hold_and_end(
        self, dataset_id: UUID, episode_id: str, *, save: bool
    ) -> tuple[HeldReply, asyncio.Task[EpisodeEnded]]:
        """Hold, then save (or discard) the episode: the hold's reply at once, and the ending as a task.

        The ending is also published on ``evt/episode_ended``. Teleoperation is never engaged.
        """
        held = await self.hold(episode_id)
        task = asyncio.create_task(self._end_held_episode(dataset_id, episode_id, save=save))
        return held, task

    async def _end_held_episode(self, dataset_id: UUID, episode_id: str, *, save: bool) -> EpisodeEnded:
        command: SaveEpisodeCommand | DiscardEpisodeCommand
        if save:
            command = SaveEpisodeCommand(request_id="", dataset_id=dataset_id, episode_id=episode_id)
        else:
            command = DiscardEpisodeCommand(request_id="", dataset_id=dataset_id, episode_id=episode_id)
        name = "save_episode" if save else "discard_episode"
        try:
            status = await self.bus.request(command_key(name), command, RecordingStatus, timeout=_COMMAND_WAIT_S)
            ended = EpisodeEnded(
                dataset_id=dataset_id, episode_id=episode_id, saved=save, episodes_recorded=status.episodes_recorded
            )
        except Exception as error:
            message = error.message if isinstance(error, BusRequestError) else str(error)
            ended = EpisodeEnded(dataset_id=dataset_id, episode_id=episode_id, saved=False, error=message)
        if self._bus is not None and not self.closed.is_set():
            self._bus.publish(EPISODE_ENDED, ended)
        return ended

    async def _start_model_episode_command(self, command: StartModelEpisodeCommand) -> ModelEpisodeStarted:
        try:
            return await self.start_model_episode(command)
        except Exception as error:
            raise _command_error(error) from error

    async def release_and_hold(self, within: float | None = None) -> HeldReply:
        """Disarm a takeover, take the follower from whatever drives it, and hold it: the worker's receipt.

        Raises:
            RuntimeSessionCommandError: ``hold_unconfirmed`` (no receipt within ``within``), ``no_environment``.
        """
        # Departing from here on: no takeover or Start is granted, even one already queued, until ``resume``.
        self._departing = True
        self._disarm_takeover("the follower was held")
        try:
            return await asyncio.wait_for(self.hold("release_and_hold"), within or _HOLD_COMMAND_S)
        except TimeoutError as error:
            raise RuntimeSessionCommandError(
                "The arm did not confirm it holds; it stays latched. Try again, or end the session.",
                error_code="hold_unconfirmed",
            ) from error

    def resume(self) -> None:
        """End a departure (``release_and_hold``): takeovers and Starts may be granted again."""
        self._departing = False
        self._emit(StateMessage(data=self.state()))

    def _refuse_departing(self) -> None:
        """Raises: RuntimeSessionCommandError: ``session_departing``."""
        if self._departing:
            raise RuntimeSessionCommandError(
                "The operator is leaving this session: nothing drives the arm until it is resumed.",
                error_code="session_departing",
            )

    async def _resume_control_command(self, _command: ResumeControlCommand) -> None:
        self.resume()

    async def _release_and_hold_command(self, _command: ReleaseAndHoldCommand) -> HeldReply:
        try:
            return await self.release_and_hold()
        except Exception as error:
            raise _command_error(error) from error

    async def _hold_and_save_command(self, command: HoldAndSaveCommand) -> HeldReply:
        try:
            held, task = await self.hold_and_end(command.dataset_id, command.episode_id, save=True)
        except Exception as error:
            raise _command_error(error) from error
        self._background.add(task)  # type: ignore[arg-type]
        task.add_done_callback(self._background.discard)  # type: ignore[arg-type]
        return held

    async def _hold_and_discard_command(self, command: HoldAndDiscardCommand) -> HeldReply:
        try:
            held, task = await self.hold_and_end(command.dataset_id, command.episode_id, save=False)
        except Exception as error:
            raise _command_error(error) from error
        self._background.add(task)  # type: ignore[arg-type]
        task.add_done_callback(self._background.discard)  # type: ignore[arg-type]
        return held

    # The leader while the follower holds: its reading, the alignment, and a takeover once they match

    def leader_reading(self) -> tuple[dict[str, float] | None, float | None]:
        """The leader's latest joints by name and their age in seconds, while the monitor reads it."""
        if not self._leader_monitor.running:
            return None, None
        return self._leader_monitor.reading()

    def follower_reading(self) -> tuple[dict[str, float] | None, float | None]:
        """The follower's latest joints by name and their age in seconds."""
        store = self._store
        sample = store.read(STATE) if store is not None else None
        if sample is None:
            return None, None
        return sample.named_values(), max(0.0, time.monotonic() - sample.timestamp)

    def alignment(self, within_deg: float | None = None) -> Alignment | None:
        """The leader against the follower, on the environment's joints; ``None`` without both readings."""
        loaded = self._environment.value
        if loaded is None:
            return None
        follower, follower_age = self.follower_reading()
        leader, leader_age = self.leader_reading()
        within = within_deg if within_deg is not None else (self._takeover.within_deg if self._takeover else 3.0)
        return compare(
            loaded.environment.description.joints, follower, follower_age, leader, leader_age, within_deg=within
        )

    async def _supervise_leader(self) -> None:
        """Keep the leader monitor running exactly while no teleop or autopilot control borrows the leader."""
        while not self.closed.is_set():
            try:
                leader = self.leader
                control = self._control.value
                free = control is None or isinstance(control.config, ModelControlConfig)
                loaded = self._environment.value
                usable = leader is not None and loaded is not None and not loaded.environment.description.autopilot
                if usable and free and not self._control_fence.active and self._autopilot is None:
                    if self._leader_monitor.running and self._leader_monitor_leader is not leader:
                        await self._leader_monitor.stop()
                    self._leader_monitor.start(cast("Robot", leader), store=lambda: self._store)
                    self._leader_monitor_leader = leader
                elif self._leader_monitor.running and not (usable and free):
                    await self._leader_monitor.stop()
            except Exception:
                logger.exception("Session {}: supervising the leader monitor failed", self.id)
            await asyncio.sleep(0.1)

    _leader_monitor_leader: object = None

    async def take_over_when_aligned(self, command: TakeOverWhenAlignedCommand) -> None:
        """Arm the takeover: teleop engages once every arm joint is within ``within_deg`` for 300 ms, on fresh
        readings. Engaging shows as teleop control with ``takeover`` back to ``None``.

        Raises:
            RuntimeSessionCommandError: ``no_leader``, ``not_held``, ``readings_stale`` or ``not_comparable``.
        """
        async with self._lock:
            self._refuse_departing()
            loaded = self._environment.require("Load an environment first.")
            if loaded.environment.description.leader is None or self.leader is None:
                raise RuntimeSessionCommandError("The environment has no leader arm.", error_code="no_leader")
            if self._control.value is not None or self._autopilot is not None:
                raise RuntimeSessionCommandError("Something drives the arm; hold it first.", error_code="not_held")
            alignment = self.alignment(command.within_deg)
            if alignment is None or not alignment.fresh:
                raise RuntimeSessionCommandError(
                    "No fresh readings of the leader and the arm.", error_code="readings_stale"
                )
            if not alignment.comparable:
                raise RuntimeSessionCommandError(
                    "The leader's joints cannot be compared with the arm's (other joints, or not in degrees): "
                    "take over by hand.",
                    error_code="not_comparable",
                )
            self._disarm_takeover(None)
            self._takeover = TakeoverState(within_deg=command.within_deg, since=datetime.datetime.now(tz=datetime.UTC))
            self._takeover_task = asyncio.create_task(
                self._watch_takeover(TakeoverGate(command.within_deg)), name=f"takeover-{self.id}"
            )
        logger.info("Session {}: takeover armed within {} deg", self.id, command.within_deg)
        self._emit(StateMessage(data=self.state()))

    async def cancel_takeover(self) -> None:
        """Disarm the takeover; the follower stays held."""
        self._disarm_takeover("cancelled")

    def _disarm_takeover(self, reason: str | None) -> None:
        task, self._takeover_task = self._takeover_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        if self._takeover is not None:
            self._takeover = None
            if reason is not None:
                logger.info("Session {}: takeover disarmed ({})", self.id, reason)
            self._emit(StateMessage(data=self.state()))

    async def _watch_takeover(self, gate: TakeoverGate) -> None:
        generation = self._generation
        while self._takeover is not None:
            if self._departing:
                self._disarm_takeover("the operator is leaving")
                return
            decision = gate.step(self.alignment(gate.within_deg), stamps=self._reading_stamps())
            if decision.startswith("disarm"):
                self._disarm_takeover(decision.partition(":")[2])
                return
            if decision == "engage" and await self._engage_takeover(gate, generation):
                return
            await asyncio.sleep(0.05)

    def _handoff_refusal(self, generation: int, alignment: Alignment | None) -> str | None:
        """Why the leader may not take over now (the takeover is disarmed), or ``None``. Hold the lock."""
        if self._generation != generation:
            return "the environment changed"
        if self._control.value is not None or self._autopilot is not None:
            return "something else drives the arm"
        if alignment is None or not alignment.fresh:
            return "readings_stale"
        if not alignment.comparable:
            return "not_comparable"
        return None

    def _reading_stamps(self) -> tuple[float, float] | None:
        """When the follower and the leader readings were taken (their own monotonic stamps), for the dwell."""
        store = self._store
        sample = store.read(STATE) if store is not None else None
        leader_at = self._leader_monitor.read_at if self._leader_monitor.running else None
        if sample is None or leader_at is None:
            return None
        return sample.timestamp, leader_at

    def _rearm_after_refusal(self, gate: TakeoverGate) -> None:
        """The handoff was refused at the grant: armed again, the dwell counted again from the next reading."""
        gate.restart()
        self._takeover = TakeoverState(within_deg=gate.within_deg, since=datetime.datetime.now(tz=datetime.UTC))
        self._takeover_task = asyncio.current_task()  # type: ignore[assignment]

    def _teleop_refusal(self, values: Any, observed_at: float | None, within_deg: float) -> str | None:
        """Why teleop's command ``values`` (from a leader reading taken at ``observed_at``) may not reach the arm:
        ``readings_stale`` (either side not fresh) or ``takeover_bound_exceeded`` (an arm joint further than
        ``within_deg`` from a fresh follower reading); ``None`` if it may."""
        loaded = self._environment.value
        joints = loaded.environment.description.joints if loaded is not None else ()
        arm = [index for index, joint in enumerate(joints) if joint.role == "arm"]
        store = self._store
        sample = store.read(STATE) if store is not None else None
        now = time.monotonic()
        if (
            sample is None
            or now - sample.timestamp > FRESH_S
            or observed_at is None
            or now - observed_at > FRESH_S
            or not arm
        ):
            return "readings_stale"
        target = [float(value) for value in values]
        measured = [float(value) for value in sample.value]
        if all(math.isfinite(target[i]) and abs(target[i] - measured[i]) <= within_deg for i in arm):
            return None
        return "takeover_bound_exceeded"

    def _first_teleop_guard(self, within_deg: float) -> Callable[[Any, float | None], bool]:
        """Refuse teleop's first command unless both readings are fresh and every arm joint (the gripper aside) is
        within ``within_deg`` of the follower's."""
        return lambda values, observed_at: self._teleop_refusal(values, observed_at, within_deg) is None

    async def _grant_teleop(self, control: Control, within_deg: float) -> str | None:
        """Hold the lock, with teleop loaded shut. Grant it only on what it would command now, then wait for its
        first write to pass the guard: why it was refused, or ``None`` once that write went through.

        Never a timeout taken for a success: no checked first write in time is ``readings_stale``.
        """
        loaded_at = time.monotonic()
        command = None
        for _ in range(_FIRST_WRITE_POLLS):
            held_back = control.gate.held_back
            if held_back is not None and held_back.written_at > loaded_at:
                command = held_back
                break
            await asyncio.sleep(0.05)
        if command is None:
            return "readings_stale"
        if (refusal := self._teleop_refusal(command.values, command.observed_at, within_deg)) is not None:
            return refusal
        if self._departing:
            return "session_departing"
        control.gate.grant()
        for _ in range(_FIRST_WRITE_POLLS):
            if control.gate.checked:
                return "takeover_bound_exceeded" if control.gate.refused.is_set() else None
            await asyncio.sleep(0.05)
        control.gate.revoke()  # nothing checked in time: it never drives
        return "readings_stale"

    async def _engage_takeover(self, gate: TakeoverGate, generation: int) -> bool:
        """Hand the follower to the leader only if, once the lock is ours, it is still the same environment, still
        held, and the readings are still fresh and within the threshold. Whether the watch is over.

        A dwell interrupted by waiting for the lock starts again: continuity was not observed meanwhile.
        """
        asked = time.monotonic()
        async with self._lock:
            if self._takeover is None:
                return True
            if time.monotonic() - asked > _HANDOFF_WAIT_S:
                gate.restart()
                return False
            loaded = self._environment.value
            alignment = self.alignment(gate.within_deg)
            if loaded is None or (reason := self._handoff_refusal(generation, alignment)) is not None:
                self._disarm_takeover(reason if loaded is not None else "the environment changed")
                return True
            if (
                alignment is None
                or alignment.max_arm is None
                or alignment.max_arm > gate.within_deg
                or any(row.role == "arm" and not row.within for row in alignment.joints)
            ):
                gate.restart()
                return False
            return await self._handoff(gate, generation, loaded)

    async def _handoff(self, gate: TakeoverGate, generation: int, loaded: LoadedEnvironment) -> bool:
        """Hold the lock. Load teleop shut, check again, grant, and check its first command: whether the watch is
        over (``False``: refused at the grant, the dwell counts again)."""
        try:
            # Loaded shut: stopping the monitor, the recorder query and the release all happen before any
            # leader command may reach the arm. The grant comes only after them, on readings taken then.
            await self._switch_control(
                loaded.environment,
                TeleopControlConfig(),
                granted=False,
                first_write_guard=self._first_teleop_guard(gate.within_deg),
            )
            control = self._control.value
            refusal = "the environment changed" if control is None or self._generation != generation else None
            if refusal is None and control is not None:
                refusal = await self._grant_teleop(control, gate.within_deg)
            if refusal is not None:
                await self._switch_control(loaded.environment, None)
                if refusal == "session_departing":
                    self._disarm_takeover("the operator is leaving")
                    return True
                self._rearm_after_refusal(gate)
                return False
            logger.info("Session {}: the leader matches the arm; teleop takes over", self.id)
        except Exception:
            logger.exception("Session {}: the takeover could not start teleop", self.id)
            self._disarm_takeover("teleop failed")
        finally:
            self._emit(StateMessage(data=self.state()))
        return True

    async def _discard_started_episode(self, command: StartEpisodeCommand, token: str | None) -> None:
        """Discard the episode the start with ``token`` opened, only if it is still the open one."""
        if token is None:  # the worker opened nothing it can name: nothing of this start to undo
            logger.warning("Session {} got no start token back; nothing to roll back", self.id)
            return
        discard = dataset_rpc.DiscardStartedEpisode(request_id="", dataset_id=command.dataset_id, start_token=token)
        try:
            await self.bus.request(command_key("discard_episode"), discard, RecordingStatus, timeout=5.0)
        except BusRequestError as error:
            if error.error_code not in {"episode_changed", "dataset_changed"}:  # already ended or replaced
                logger.warning("Session {} could not discard the episode it started: {}", self.id, error.message)
        except Exception:  # the dataset worker reports its own failure
            logger.exception("Session {} could not discard the episode it started", self.id)

    def _episode_kind(self, control: Control | None) -> EpisodeKind:
        """How an episode starting under ``control`` is recorded: on which robot, and what drives it.

        A control switch discards the open episode (``_switch_control``), and a start that overlaps any control
        transition is undone (``start_episode``), so the control at the start holds for the whole episode.
        """
        loaded = self._environment.value
        return EpisodeKind(
            robot=None if loaded is None else ("sim" if loaded.environment.description.simulated else "real"),
            control=control.config.type if control is not None else None,
        )

    async def _stop_recording(self) -> None:
        """Hold the lock. Discard the episode being recorded, when what it records from changes or fails.

        Asks the worker itself whether an episode is open: ``status`` follows the worker's events, so an episode the
        worker opened a moment ago may not show in it yet.
        """
        dataset = self._dataset.value
        if dataset is None:
            return
        if not dataset.status.is_recording:
            try:
                worker = await self.bus.request(dataset_rpc.STATUS, dataset_rpc.Empty(), RecordingStatus, timeout=5.0)
            except Exception:  # no worker answering has no episode open; it reports its own failure
                return
            if not worker.is_recording:
                return
        try:
            await self.bus.request(
                command_key("discard_episode"), DiscardEpisodeCommand(request_id=""), RecordingStatus, timeout=5.0
            )
        except Exception:  # the dataset worker reports its own failure
            logger.exception("Session {} could not discard the open episode", self.id)

    @asynccontextmanager
    async def _reported(self, component: str, worker: ThreadWorker[Any]) -> AsyncIterator[None]:
        """Run a control, reporting its status for it, as the other parts report their own."""
        publish_status(self.bus, component, "starting")
        try:
            await worker.__aenter__()
        except Exception as error:
            publish_status(self.bus, component, "failed", str(error))
            raise
        publish_status(self.bus, component, "running")
        watch = asyncio.create_task(self._report_death(component, worker))
        try:
            yield
        finally:
            watch.cancel()
            await worker.__aexit__(None, None, None)
            if not worker.failure:
                publish_status(self.bus, component, "stopped")

    async def _report_death(self, component: str, worker: ThreadWorker[Any]) -> None:
        await worker.wait_stopped()
        publish_status(self.bus, component, "failed", worker.failure or "stopped unexpectedly")

    # What the session does when its parts report; each part says why on the bus itself.

    async def _on_environment(self, status: StatusMessage) -> None:
        """A failed environment stays loaded, to be reloaded; nothing drives or records it meanwhile."""
        if status.state == "failed":
            async with self._lock:
                await self._stop_autopilot(f"The environment failed: {status.error}", failed=True)
                await self._control.unload()
                await self._stop_recording()
            self._emit(StateMessage(data=self.state()))

    async def _on_control(self, status: StatusMessage) -> None:
        """A failed control is dropped, and the follower holds; the environment stays loaded."""
        if status.state == "failed":
            async with self._lock:
                recording = self._autopilot
                if recording is not None and self._control.value is recording.control:
                    await self._stop_autopilot(f"Following the demonstrator failed: {status.error}", failed=True)
                if (loaded := self._environment.value) is not None and self._control.value is not None:
                    await self._switch_control(loaded.environment, None)
            self._emit(StateMessage(data=self.state()))

    async def _on_model(self, status: StatusMessage) -> None:
        """A failed model is unloaded, and the follower holds if it was driving it."""
        if status.state == "failed":
            await self.unload_model()

    async def _on_dataset(self, status: StatusMessage) -> None:
        """A failed dataset is unloaded."""
        if status.state == "failed":
            await self._unload_dataset()  # it reported why itself

    def _on_recording(self, status: RecordingStatus) -> None:
        """The dataset worker owns its recording state; show whatever it last announced.

        A model granted for an episode stops with it: if that episode is no longer the open one (a camera stopped, a
        frame failed), the control is revoked and the arm latched at once.
        """
        grant = self._model_grant
        if (
            grant is not None
            and (not status.is_recording or status.start_token != grant[1])
            and self._control.value is grant[2]
            and not grant[2].gate.revoked
        ):
            self._model_grant = None
            self._lost[grant[0]] = status.error or "The recording stopped."
            logger.error("Session {}: episode {} was lost while the model drove; holding", self.id, grant[0])
            self.latch_now()
        if (recording := self._dataset.value) is not None:
            recording.status = status
            if status.error is not None:
                publish_status(self.bus, DATASET, "running", status.error)
            self._emit(StateMessage(data=self.state()))

    def _emit(self, event: StateMessage | ErrorMessage) -> None:
        if self._observer is not None:
            self._observer.emit_session(event)
        if self._bus is not None:
            self._bus.publish(EVENTS, event)
        if event.type == "state":
            self._registry.changed()


def _describe_control(config: ControlConfig) -> str:
    """The control's settings as one line: ``task='pick', hz=30.0, grace_s=3.0, mode='sync', request_threshold=0.5``."""
    fields = config.model_dump(exclude={"type"})
    if (execution := fields.pop("execution", None)) is not None:
        if execution.get("mode") == "rtc":
            fields.update({k: v for k, v in execution.items() if k != "request_threshold" and v is not None})
        else:
            fields["mode"] = execution["mode"]
            fields["request_threshold"] = execution["request_threshold"]
    return ", ".join(f"{name}={value!r}" for name, value in fields.items())


def _abandon(acquire: asyncio.Future[Any], lock: asyncio.Lock) -> None:
    """Give up a queued lock acquisition: cancelled, or released as soon as it turns out to have won."""

    def release_if_won(done: asyncio.Future[Any]) -> None:
        if not done.cancelled() and done.exception() is None and done.result():
            lock.release()

    acquire.add_done_callback(release_if_won)
    acquire.cancel()


def _hold(store: Store) -> None:
    """Command the follower to stay where it is now, not where the last control pointed it."""
    if (state := store.read(STATE)) is not None:
        store.write(ACTION, state.value, timestamp=time.monotonic())


def _model_mismatch(model: ProcessModel, spec: FeatureSpec) -> str | None:
    """Why the loaded model would not fit a store with ``spec``, or ``None``."""
    try:
        model_inputs(model.export_dir, spec)
    except ValueError as error:
        return str(error)
    return None


def _as_command(name: str, run: Callable[[Any], Awaitable[None]]) -> Callable[[Any], Awaitable[CommandDone]]:
    """A bus handler for a session command, failing with an error code its requester can show."""

    async def handle(command: Any) -> CommandDone:
        try:
            await run(command)
        except Exception as error:
            refused = _command_error(error)
            if refused.error_code != "internal_error":  # an internal error is logged with its traceback
                logger.warning("Session command {} refused ({}): {}", name, refused.error_code, refused.message)
            raise refused from error
        return CommandDone()

    return handle


_ERROR_CODES: tuple[tuple[type[Exception], str], ...] = (
    (FeatureSpecMismatchError, "feature_mismatch"),  # before ValueError, which it is
    (TimeoutError, "command_timeout"),
    (ValueError, "invalid_session_command"),
)


def _command_error(error: Exception) -> AppBaseException:
    if isinstance(error, AppBaseException):
        return error
    if isinstance(error, WorkerStartupError):
        return RuntimeSessionCommandError(f"{error.worker_name}: {error.reason}", error_code="device_connection_failed")
    code = next((code for kind, code in _ERROR_CODES if isinstance(error, kind)), None)
    if code is None:
        logger.opt(exception=error).error("Runtime session command failed")
        code = "internal_error"
    return RuntimeSessionCommandError(str(error) or type(error).__name__, error_code=code)


class UnloadDatasetResult(BaseModel):
    """What the ack of ``unload_dataset`` carries when the recording was saved with something to say."""

    warning: str


def _failed_with(failure: str, kind: type[Exception]) -> bool:
    """Whether a worker's reported failure is an exception of ``kind``: the report starts with its full name."""
    return failure.startswith(f"{kind.__module__}.{kind.__qualname__}:")


def _message(failure: str) -> str:
    """A reported failure without the exception's name in front."""
    return failure.partition(": ")[2] or failure


def check_recording_owner(dataset: Dataset, evaluation_id: UUID | None) -> None:
    """Refuse recording into an evaluation's recordings except for the evaluation that owns them.

    Raises:
        RuntimeSessionCommandError: ``dataset_read_only``: not the owner, or the recording has none.
    """
    if not dataset.read_only:
        return
    origin = dataset.origin
    if origin is None or origin.evaluation_deleted or origin.evaluation_id != evaluation_id:
        raise RuntimeSessionCommandError(
            f"{dataset.name!r} holds an evaluation's recordings; only that evaluation records into it.",
            error_code="dataset_read_only",
        )


def _ignore_result(future: asyncio.Future[Any]) -> None:
    """Retrieve a background future's outcome, so an unanswered priority latch is not logged as never retrieved."""
    if not future.cancelled():
        future.exception()

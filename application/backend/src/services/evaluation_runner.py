"""Run evaluation trials in a live runtime session: the model drives while the evaluation's recording records.

A trial is one episode, in three steps the run page follows through ``Evaluation.live``:

1. **Prepare** (``preparing``): load the evaluation's recording (``load_dataset`` with the evaluation's id) and the
   trial's exact model (backend, variant, device) into the session. Idempotent; a model that will not load is
   ``409 model_load_failed``.
2. **Start** (``starting``, then ``running``): one session command, ``start_model_episode``, opens the episode and
   hands the follower to the model, and acknowledges both at once. The trial's ``started_at`` (the clock) is that
   acknowledgement. If either half fails the follower holds, the trial stays pending and its attempt is unchanged
   (``409 start_failed`` with the half).
3. **Stop** (``stopping``, then ``saving``): Success, Fail, Abort (Esc, Stop and leave), the time limit and the
   operator's stop all hold the follower first (``hold_and_save`` / ``hold_and_discard``), and the request returns
   on that hold, before the episode is saved or discarded. The save finishes in the background and its episode
   index is written to the trial; ``live`` goes back to ``None``.

After a trial the follower stays held: the leader takes it only through a takeover (``take_over_when_aligned``) or
``set_control``. The runner keeps which trial runs in which session in memory, as the session itself lives in
memory: after a restart a trial still marked running is stopped as lost the next time its evaluation is touched.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger

from db.engine import get_async_db_session_ctx
from exceptions import EvaluationError, ResourceNotFoundError, ResourceType, RuntimeSessionCommandError
from runtime_session.alignment import FRESH_S
from runtime_session.bus import BusRequestError, NoResponderError, command_key
from runtime_session.dataset import dataset_episodes
from schemas.evaluation import (
    LiveTrial,
    PoseOffset,
    PreparedTrial,
    SceneResetDone,
    SceneStart,
    TrialRuntime,
    TrialScore,
    derive_multi_eval_result,
    normalize_item_outcomes,
    trial_model_entry,
    trial_target_count,
)
from schemas.runtime_session import ExpectedModel, LoadDatasetCommand, LoadModelCommand, StartModelEpisodeCommand
from services.dataset_service import DatasetService
from services.evaluation_service import EvaluationService, check_label_ids, check_timeout_not_added
from services.model_service import ModelService
from services.scene_reset import capture_start, move_follower, reset_simulation_objects

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager
    from uuid import UUID

    import httpx
    from pydantic import BaseModel
    from sqlalchemy.ext.asyncio import AsyncSession

    from runtime_session.registry import RuntimeSessionRegistry
    from runtime_session.session import RuntimeSession
    from schemas.evaluation import (
        Evaluation,
        EvaluationModel,
        EvaluationTrial,
        LivePhase,
        ObjectsReset,
        Scene,
        SceneReset,
        StopReason,
        TrialEndedBy,
    )
    from schemas.runtime_session import EpisodeEnded, SessionJoint, SessionModel

_COMMAND_S = 600.0
"""How long one command may take: loading a model or a big dataset takes a while; the socket waits as long."""

_STOP_COMMAND_S = 60.0

_STOP_INTENT_S = 3600.0
"""How long a stop for a Start request id is remembered (a Start sent later than that is not stopped by it)."""

_TEARDOWN_WAIT_S = 25.0
"""How long a stop waits for a closing session's teardown to be confirmed before it answers 409."""

START_BUDGET_S = 30.0
"""How long a Start may take, lock wait and both halves included; past it nothing hands over."""

_START_GRACE_S = 5.0
"""How much longer the runner waits for the session's answer before it calls the Start lost."""
"""How long holding the follower another way may take, when the session's own hold failed."""

type DbFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class _Running:
    """A trial between Start and the end of its save, in this process."""

    project_id: UUID
    evaluation_id: UUID
    index: int
    attempt: int
    """The attempt it runs as (the trial's attempt once started)."""
    session_id: str
    dataset_id: UUID
    episode_id: str
    phase: LivePhase = "starting"
    since: datetime = field(default_factory=_now)
    control_acked_at: datetime | None = None
    held_at: datetime | None = None
    stop_reason: StopReason | None = None
    timer: asyncio.Task[None] | None = None
    watcher: asyncio.Task[None] | None = None
    ending: asyncio.Task[EpisodeEnded] | None = None
    """The save or discard after the hold."""
    stop_requested: bool = False
    """A stop arrived while it was starting."""
    request_id: str = ""
    """The client's id for the Start that made this attempt."""
    owner: str | None = None
    """The stop that holds the trial now (``operator``, ``abort``, ``time_limit``, ``start``): only it may let the
    trial go, and only after a hold receipt or a verified teardown. ``None`` while nothing stops it, or after a stop
    that could not confirm (it may be tried again)."""
    finishing: asyncio.Task[None] | None = None
    """Writes the episode's index to the trial once ``ending`` is done, then lets the trial go."""

    def enter(self, phase: LivePhase) -> None:
        self.phase = phase
        self.since = _now()

    def live(self) -> LiveTrial:
        return LiveTrial(
            index=self.index,
            attempt=self.attempt,
            session_id=self.session_id,
            phase=self.phase,
            since=self.since,
            control_acked_at=self.control_acked_at,
            held_at=self.held_at,
            stop_reason=self.stop_reason,
        )


_START_FAILED = {"episode_start_failed": "episode", "control_start_failed": "control"}
"""The session's refusals of ``start_model_episode`` that leave the follower held and the trial pending."""

_MAY_HAVE_MOVED = frozenset(
    {"episode_start_failed", "control_start_failed", "start_cancelled", "start_expired", "session_closed"}
)
"""Refusals that come after the session took the follower from what drove it: only a receipt says it holds."""

_NOT_READY = frozenset({"model_mismatch", "dataset_mismatch", "command_unavailable"})


@dataclass(frozen=True)
class _Prepared:
    """What a Prepare checked: a Start with its token drives exactly this, or nothing."""

    evaluation_id: UUID
    index: int
    session_id: str
    follower_id: UUID | None
    epoch: int
    model: tuple[UUID, str, str, str]
    dataset_id: UUID


class _KeptStopError(EvaluationError):
    """A stop that could not be confirmed: the trial stays Stopping… and the runner keeps it."""


class EvaluationRunner:
    """Prepares, starts and stops evaluation trials in runtime sessions; one per API process."""

    def __init__(self, registry: RuntimeSessionRegistry, db: DbFactory = get_async_db_session_ctx) -> None:
        self._registry = registry
        self._db = db
        self._running: dict[UUID, _Running] = {}
        """The trial in progress in each evaluation, from Start until its save is done: at most one."""
        self._preparing: dict[UUID, LiveTrial] = {}
        self._locks: defaultdict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        """One per evaluation: its trials prepare, start, stop and are scored one at a time."""
        self._prepared: dict[str, _Prepared] = {}
        """Prepare tokens: what each Prepare checked."""
        self._stop_intents: dict[str, float] = {}
        """Start request ids a stop named, when (monotonic): such a Start never hands over, even if it comes later."""
        self._started_requests: set[str] = set()
        """Start request ids already used: each attempt has its own."""
        self._starting: set[str] = set()
        """Sessions a trial is being started in; with ``_running``, a session runs one trial at a time."""

    def running_trial(self, evaluation_id: UUID) -> int | None:
        """The index of the trial in progress in the evaluation (running, stopping or saving), if any."""
        running = self._running.get(evaluation_id)
        return running.index if running is not None else None

    def live(self, evaluation_id: UUID) -> LiveTrial | None:
        """What the trial in progress does now; ``None`` between trials."""
        if (running := self._running.get(evaluation_id)) is not None:
            return running.live()
        return self._preparing.get(evaluation_id)

    async def close(self) -> None:
        """Stop the time limits; the sessions closing discard the open episodes."""
        for running in self._running.values():
            for task in (running.timer, running.watcher, running.finishing):
                if task is not None:
                    task.cancel()
        self._running.clear()

    async def refresh(self, project_id: UUID, evaluation: Evaluation) -> Evaluation:
        """The evaluation with its live trial, and with a trial marked running that no live session runs stopped as
        lost.

        Polling the evaluation is how a client learns a trial ended: a trial whose session closed (its page lost
        its connection) or that a restart left behind reads stopped by ``session_closed`` at once.
        """
        if self._stale(evaluation):
            async with self._locks[evaluation.id]:
                async with self._db() as db:
                    evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation.id)
                evaluation = await self._recover(project_id, evaluation)
        return evaluation.model_copy(update={"live": self.live(evaluation.id)})

    def _stale(self, evaluation: Evaluation) -> bool:
        running = self._running.get(evaluation.id)
        if running is not None and running.phase in {"running", "stopping"} and self._closed(running.session_id):
            return True
        for trial in evaluation.trials:
            if trial.status != "running":
                continue
            if running is None or running.index != trial.index:
                return True
            if self._closed(running.session_id):
                return True
        return False

    def _closed(self, session_id: str) -> bool:
        """Whether the session is gone for good: its teardown confirmed, not merely begun."""
        session = self._registry.get(session_id)
        return session is None or session.finished.is_set()

    async def _read(self, project_id: UUID, evaluation_id: UUID, index: int) -> tuple[Evaluation, EvaluationTrial]:
        async with self._db() as db:
            evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation_id)
        evaluation = await self._recover(project_id, evaluation)
        if not 0 <= index < len(evaluation.trials):
            raise ResourceNotFoundError(ResourceType.EVALUATION_TRIAL, f"{evaluation_id}/{index}")
        return evaluation, evaluation.trials[index]

    async def _recover(self, project_id: UUID, evaluation: Evaluation) -> Evaluation:
        """Stop, as lost, a trial marked running that no session runs: Studio restarted, or its session closed.

        Hold the evaluation's lock.
        """
        running = self._running.get(evaluation.id)
        if running is not None and running.phase in {"running", "stopping"} and self._closed(running.session_id):
            trial = evaluation.trials[running.index] if running.index < len(evaluation.trials) else None
            if trial is not None and trial.status == "running":
                await self._lost(running, trial)
            else:
                self._let_go(running)
            async with self._db() as db:
                evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation.id)
            running = None
        running = self._running.get(evaluation.id)
        stale = [
            trial
            for trial in evaluation.trials
            if trial.status == "running" and (running is None or running.index != trial.index)
        ]
        if not stale:
            return evaluation
        async with self._db() as db:
            service = EvaluationService(db)
            for trial in stale:
                logger.warning(
                    "Evaluation {} trial {} was left running; stopped once, it runs again", evaluation.id, trial.index
                )
                await service.trial_reset(project_id, evaluation.id, trial)
            return await service.get_evaluation(project_id, evaluation.id)

    async def _lost(self, running: _Running, trial: EvaluationTrial) -> None:
        """The session of a running trial ended (End session, or lost) before a result: the attempt counts as stopped
        once (``aborts``) and the trial is pending again, so Resume runs it."""
        self._let_go(running)
        async with self._db() as db:
            await EvaluationService(db).trial_reset(running.project_id, running.evaluation_id, trial)
        logger.warning(
            "Evaluation {} trial {}: its session closed; stopped once, it runs again",
            running.evaluation_id,
            running.index,
        )

    def _let_go(self, running: _Running) -> None:
        """Forget the trial: no timer, no watcher; its save, if any, finishes on its own."""
        if self._running.get(running.evaluation_id) is running:
            del self._running[running.evaluation_id]
        for task in (running.timer, running.watcher):
            if task is not None and task is not asyncio.current_task():
                task.cancel()

    def _session(self, project_id: UUID, session_id: str) -> RuntimeSession:
        session = self._registry.get(session_id)
        if session is None or session.closed.is_set() or session.project_id != project_id:
            raise ResourceNotFoundError(ResourceType.RUNTIME_SESSION, session_id)
        return session

    def _busy(self, evaluation_id: UUID) -> EvaluationError | None:
        running = self._running.get(evaluation_id)
        if running is None:
            return None
        if running.phase == "saving":
            return EvaluationError(f"Trial {running.index} is still saving.", error_code="session_busy")
        return EvaluationError(f"Trial {running.index} is running; stop it first.", error_code="trial_running")

    # Prepare

    async def prepare_trial(self, project_id: UUID, evaluation_id: UUID, index: int, session_id: str) -> PreparedTrial:
        """Load the trial's recording and exact model into the session; a no-op for what is loaded already.

        Raises:
            ResourceNotFoundError: No such evaluation, trial or live session in the project.
            EvaluationError: ``trial_not_pending``, ``trial_running``, ``environment_mismatch``, ``dataset_missing``,
                ``evaluation_finished``; ``model_load_failed`` with the session's message.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            if evaluation.status == "finished":
                raise EvaluationError("The evaluation is finished.", error_code="evaluation_finished")
            if trial.status != "pending":
                raise EvaluationError(f"Trial {index} is not waiting to run.", error_code="trial_not_pending")
            running = self._running.get(evaluation_id)
            if running is not None and running.phase != "saving":
                raise EvaluationError(f"Trial {running.index} is running; stop it first.", error_code="trial_running")
            session = self._session(project_id, session_id)
            self._check_session(session, evaluation, episode_may_be_open=running is not None)
            dataset_id = evaluation.dataset_id
            if dataset_id is None:
                raise EvaluationError("The evaluation's recording was deleted.", error_code="dataset_missing")
            model = trial_model_entry(evaluation.models, trial)
            self._preparing[evaluation_id] = LiveTrial(
                index=index, attempt=trial.attempt, session_id=session_id, phase="preparing", since=_now()
            )
            try:
                state = session.state()
                if state.dataset is None or state.dataset.dataset_id != dataset_id:
                    await _command(
                        session,
                        "load_dataset",
                        LoadDatasetCommand(request_id="", dataset_id=dataset_id, evaluation_id=evaluation_id),
                    )
                if not _is_loaded(session.state().model, model):
                    try:
                        await _command(
                            session,
                            "load_model",
                            LoadModelCommand(
                                request_id="",
                                model_id=model.model_id,
                                backend=model.backend,
                                device=model.device,
                                variant=model.variant,
                            ),
                        )
                    except RuntimeSessionCommandError as error:
                        raise EvaluationError(
                            f"{model.name} could not be loaded: {error.message}",
                            error_code="model_load_failed",
                            details={"session_error": error.error_code},
                        ) from error
            finally:
                self._preparing.pop(evaluation_id, None)
            state = session.state()
            loaded = state.model
            if loaded is None:
                raise EvaluationError(f"{model.name} is not loaded.", error_code="model_load_failed")
            token = uuid4().hex
            self._prepared[token] = _Prepared(
                evaluation_id=evaluation_id,
                index=index,
                session_id=session.id,
                follower_id=state.environment.robot_id if state.environment is not None else None,
                epoch=session.environment_generation,
                model=(loaded.model_id, loaded.backend, loaded.variant, loaded.device),
                dataset_id=dataset_id,
            )
            await self._prefetch_next_model(session, evaluation, index)
            return PreparedTrial(trial=trial, model=loaded, prepare_token=token)

    async def _prefetch_next_model(self, session: RuntimeSession, evaluation: Evaluation, current_index: int) -> None:
        """Kick off a best-effort background preload of the next distinct model in the schedule, if RAM allows."""
        current = next((t for t in evaluation.trials if t.index == current_index), None)
        if current is None:
            return
        next_trial = next(
            (
                t
                for t in evaluation.trials
                if t.index > current_index and t.status == "pending" and t.model_id != current.model_id
            ),
            None,
        )
        if next_trial is None:
            return
        entry = trial_model_entry(evaluation.models, next_trial)
        try:
            async with self._db() as db:
                next_model = await ModelService(db).get_model_by_id(entry.model_id)
            session.schedule_prefetch(next_model, entry.backend, entry.device, entry.variant)
        except Exception:
            logger.debug("Evaluation {}: could not schedule prefetch of next model {}", evaluation.id, entry.name)

    # Start

    async def start_trial(
        self,
        project_id: UUID,
        evaluation_id: UUID,
        index: int,
        session_id: str,
        attempt: int | None = None,
        *,
        request_id: str,
        prepare_token: str,
    ) -> EvaluationTrial:
        """Start the prepared trial: the episode opens and the model drives, acknowledged together.

        Raises:
            ResourceNotFoundError: No such evaluation, trial or live session in the project.
            EvaluationError: ``model_not_ready`` (prepare first), ``session_busy``, ``trial_running``,
                ``environment_mismatch``, ``episode_open``, ``stale_attempt``, ``trial_not_pending``; ``start_failed``
                with ``half`` (the follower holds, the trial stays pending with the same attempt).
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            if evaluation.status == "finished":
                raise EvaluationError("The evaluation is finished.", error_code="evaluation_finished")
            if (busy := self._busy(evaluation_id)) is not None:
                raise busy
            if trial.status != "pending":
                raise EvaluationError(f"Trial {index} is not waiting to run.", error_code="trial_not_pending")
            if attempt is not None and attempt != trial.attempt:
                raise EvaluationError(
                    f"Trial {index} is on attempt {trial.attempt}, not {attempt}; reload it.",
                    error_code="stale_attempt",
                )
            session = self._session(project_id, session_id)
            if session_id in self._starting or any(r.session_id == session_id for r in self._running.values()):
                raise EvaluationError("Another trial runs in this session.", error_code="session_busy")
            if request_id in self._stop_intents:
                raise EvaluationError("This Start was stopped before it began.", error_code="start_cancelled")
            if request_id in self._started_requests:
                raise EvaluationError("This Start was sent already; send a new one.", error_code="start_request_used")
            prepared = self._prepared.get(prepare_token)
            if (
                prepared is None
                or (prepared.evaluation_id, prepared.index, prepared.session_id) != (evaluation_id, index, session_id)
                or prepared.epoch != session.environment_generation
            ):
                raise EvaluationError(
                    "Prepare the trial again: the robot, session or environment changed since.",
                    error_code="model_not_ready",
                )
            self._started_requests.add(request_id)
            self._starting.add(session_id)
            try:
                return await self._start(project_id, evaluation, trial, session, prepared, request_id)
            finally:
                self._starting.discard(session_id)

    async def _start(
        self,
        project_id: UUID,
        evaluation: Evaluation,
        trial: EvaluationTrial,
        session: RuntimeSession,
        prepared: _Prepared,
        request_id: str,
    ) -> EvaluationTrial:
        """Hold the evaluation's lock, with the session reserved."""
        self._check_session(session, evaluation)
        model = trial_model_entry(evaluation.models, trial)
        state = session.state()
        dataset_id = evaluation.dataset_id
        if dataset_id is None or state.dataset is None or state.dataset.dataset_id != dataset_id:
            raise EvaluationError("Prepare the trial first: its recording is not loaded.", error_code="model_not_ready")
        if not _is_loaded(state.model, model):
            raise EvaluationError(f"Prepare the trial first: {model.name} is not loaded.", error_code="model_not_ready")
        loaded = state.model
        assert loaded is not None  # noqa: S101 - checked by _is_loaded
        if (loaded.model_id, loaded.backend, loaded.variant, loaded.device) != prepared.model or (
            dataset_id != prepared.dataset_id
        ):
            raise EvaluationError("Prepare the trial again: its model changed.", error_code="model_not_ready")
        # Measured as Start is pressed: how far the arm is from the scene's start pose (never a gate).
        scene = next((s for s in evaluation.scenes if s.id == trial.scene_id), None)
        reading, age = session.follower_reading()
        offset = pose_offset(scene, state.environment.joints if state.environment else [], reading, age)
        attempt = trial.attempt + 1
        running = _Running(
            project_id=project_id,
            evaluation_id=evaluation.id,
            index=trial.index,
            attempt=attempt,
            session_id=session.id,
            dataset_id=dataset_id,
            episode_id=f"eval-{evaluation.id.hex[:8]}-{trial.index}-{request_id}"[:64],
            request_id=request_id,
        )
        self._running[evaluation.id] = running
        try:
            if request_id in self._stop_intents:  # a stop that arrived while the trial was read
                raise EvaluationError("This Start was stopped before it began.", error_code="start_cancelled")
            started = await self._start_episode(
                project_id, evaluation, trial, session, running, loaded, offset, prepared=prepared
            )
        except _KeptStopError:
            raise  # unconfirmed: the trial stays Stopping…, owned by nobody, for a retry or End session
        except BaseException:
            self._let_go(running)
            raise
        running.control_acked_at = started.started_at
        running.enter("running")
        running.watcher = asyncio.create_task(self._watch_session(running, session))
        logger.info(
            "Evaluation {} trial {} started in session {}: {} on scene {} ({!r})",
            evaluation.id,
            trial.index,
            session.id,
            model.name,
            trial.scene_id,
            trial.prompt,
        )
        return started

    async def _start_episode(  # noqa: PLR0913 - what the Start checked, all of it
        self,
        project_id: UUID,
        evaluation: Evaluation,
        trial: EvaluationTrial,
        session: RuntimeSession,
        running: _Running,
        loaded: SessionModel,
        offset: PoseOffset | None,
        *,
        prepared: _Prepared,
    ) -> EvaluationTrial:
        model = trial_model_entry(evaluation.models, trial)
        command = StartModelEpisodeCommand(
            dataset_id=running.dataset_id,
            episode_id=running.episode_id,
            task=trial.prompt,
            control=evaluation.control.for_prompt(trial.prompt, execution=model.execution),
            expect=ExpectedModel(
                model_id=loaded.model_id, backend=loaded.backend, variant=loaded.variant, device=loaded.device
            ),
            follower_id=prepared.follower_id,  # what the Prepare checked, never what is loaded now
            environment_generation=prepared.epoch,
            deadline=time.monotonic() + START_BUDGET_S,
        )
        try:
            reply = await asyncio.wait_for(session.start_model_episode(command), START_BUDGET_S + _START_GRACE_S)
        except TimeoutError as error:
            # No answer in time: whatever the session does later, it must not hand over. Cancel it, and keep
            # the trial (Stopping…) until the arm confirms it holds.
            session.cancel_start(running.episode_id)
            await self._secure_after_start(session, running)
            # The arm holds: now the episode that Start opened, that exact one, before a retry is offered.
            try:
                await session.discard_opened(running.episode_id, running.dataset_id)
            except Exception as discard_error:
                raise EvaluationError(
                    f"The trial did not start in time; the arm holds, but its episode could not be discarded "
                    f"({discard_error}). End the session.",
                    error_code="episode_open",
                ) from error
            raise EvaluationError(
                "The trial did not start in time; the arm holds. Start again.",
                error_code="start_failed",
                details={"half": "control"},
            ) from error
        except Exception as error:
            # Decided by what the Start already did, not by how it failed: once it took the follower from what drove
            # it (its latch or the previous control), only the worker's receipt (or a verified teardown) says the
            # arm holds; until then the trial stays Stopping….
            code = error.error_code if isinstance(error, RuntimeSessionCommandError) else None
            if session.start_touched(running.episode_id) or code in _MAY_HAVE_MOVED:
                await self._secure_after_start(session, running)
            if not isinstance(error, RuntimeSessionCommandError):
                raise
            if error.error_code in _START_FAILED:
                raise EvaluationError(
                    f"The trial did not start ({error.message}); the arm holds. Start again.",
                    error_code="start_failed",
                    details={"half": _START_FAILED[error.error_code]},
                ) from error
            if error.error_code in {
                "start_cancelled",
                "start_expired",
                "follower_stale",
                "environment_mismatch",
                "session_departing",
            }:
                raise EvaluationError(error.message, error_code=error.error_code) from error
            if error.error_code in _NOT_READY:
                raise EvaluationError(
                    f"Prepare the trial again: {error.message}", error_code="model_not_ready"
                ) from error
            raise EvaluationError(error.message, error_code=error.error_code) from error
        # The time limit runs from the control's acknowledgement, not from when the trial was written down.
        if evaluation.time_limit_s is not None:
            running.timer = asyncio.create_task(self._time_limit(running, evaluation.time_limit_s))
        runtime = trial_runtime(reply.model)
        try:
            async with self._db() as db:
                return await EvaluationService(db).trial_started(
                    project_id,
                    evaluation,
                    trial,
                    started_at=reply.control_acked_at,
                    runtime=runtime,
                    start_pose_offset=offset,
                )
        except BaseException:
            # The model drives and records, but the trial could not say so: hold (on a receipt, else the trial stays
            # Stopping…) and drop the episode.
            if running.timer is not None:
                running.timer.cancel()
            await self._secure_after_start(session, running, discard=True)
            raise

    async def _secure_after_start(self, session: RuntimeSession, running: _Running, *, discard: bool = False) -> None:
        """Hold the follower after a Start that did not go through, and wait for the worker's receipt.

        Raises:
            _KeptStopError: ``hold_unconfirmed`` or ``teardown_unconfirmed``: the trial stays Stopping….
        """
        running.enter("stopping")
        running.owner = "start"
        try:
            if discard:
                held, ending = await _unless_closed(
                    session, session.hold_and_end(running.dataset_id, running.episode_id, save=False)
                )
                with contextlib.suppress(Exception):
                    await ending
            else:
                held = await _unless_closed(session, session.hold(running.episode_id))
            running.held_at = held.held_at
        except _SessionClosedError:
            try:
                await self._until_torn_down(session, running)
            except EvaluationError as error:
                running.owner = None
                raise _KeptStopError(error.message, error_code=error.error_code) from error
        except Exception as error:
            running.owner = None
            raise _KeptStopError(
                f"The trial did not start, and the arm did not confirm it holds: {error}. End the session.",
                error_code="hold_unconfirmed",
            ) from error

    @staticmethod
    def _check_session(session: RuntimeSession, evaluation: Evaluation, *, episode_may_be_open: bool = False) -> None:
        """Refuse what would lose or mix up work in the session; changes nothing.

        Raises:
            EvaluationError: Why the trial cannot run in it.
            RuntimeSessionCommandError: Automatic recording runs.
        """
        session.check_command("start_episode")
        state = session.state()
        if state.environment is None:
            raise EvaluationError("Load an environment in the session first.", error_code="no_environment")
        if evaluation.environment_id is not None and state.environment.environment_id != evaluation.environment_id:
            raise EvaluationError(
                f"The session has environment {state.environment.name!r} loaded, not the evaluation's.",
                error_code="environment_mismatch",
            )
        if not episode_may_be_open and state.dataset is not None and state.dataset.is_recording:
            raise EvaluationError(
                "An episode is being recorded in the session; save or discard it first.", error_code="episode_open"
            )

    # Stop: hold first, then save or discard

    async def _hold(self, running: _Running, *, save: bool, reason: StopReason | None, owner: str = "operator") -> None:
        """Take the follower from the model and hold it; the save (or discard) goes on in ``running.ending``.

        Returns on the hold receipt (or a verified teardown). Hold the evaluation's lock. A stop that cannot confirm
        leaves the trial Stopping… with no owner, for a retry or End session.

        Raises:
            EvaluationError: ``trial_stopping`` (another stop owns it), ``hold_unconfirmed``, ``teardown_unconfirmed``.
        """
        if running.owner is not None and running.owner != owner:
            raise EvaluationError(f"Trial {running.index} is stopping already.", error_code="trial_stopping")
        running.owner = owner
        try:
            await self._hold_owned(running, save=save, reason=reason)
        except BaseException:
            running.owner = None  # nothing confirmed: whoever retries takes it over
            raise

    async def _hold_owned(self, running: _Running, *, save: bool, reason: StopReason | None) -> None:
        if running.timer is not None and running.timer is not asyncio.current_task():
            running.timer.cancel()
        running.stop_reason = reason
        running.enter("stopping")
        session = self._registry.get(running.session_id)
        if session is None or session.closed.is_set():
            if session is not None:
                await self._until_torn_down(session, running)
            running.held_at = None
            return
        try:
            held, running.ending = await _unless_closed(
                session, session.hold_and_end(running.dataset_id, running.episode_id, save=save)
            )
            running.held_at = held.held_at
        except _SessionClosedError:
            # Ended (End session) or lost while the hold waited: nothing to save; the caller writes it off, but
            # only once the teardown is confirmed (the follower's worker has exited).
            await self._until_torn_down(session, running)
            running.held_at = None
            running.ending = None
            running.enter("saving")
            return
        except Exception as error:
            # Only the robot worker's answer proves a hold: without it the trial stays Stopping…, held_at null,
            # until the arm answers a later stop or End session ends the session.
            logger.exception("Evaluation {} trial {}: the hold failed", running.evaluation_id, running.index)
            running.held_at = None
            raise EvaluationError(
                f"The arm did not confirm it holds: {error}. Try again, or end the session.",
                error_code="hold_unconfirmed",
            ) from error
        running.enter("saving")

    async def _until_torn_down(self, session: RuntimeSession, running: _Running) -> None:
        """Wait for a closing session's teardown to be confirmed; until then the trial stays Stopping….

        Raises:
            EvaluationError: ``teardown_unconfirmed`` (409): not within ``_TEARDOWN_WAIT_S``; nothing is written.
        """
        deadline = time.monotonic() + _TEARDOWN_WAIT_S
        while not session.finished.is_set():
            if time.monotonic() > deadline:
                raise EvaluationError(
                    "The session is still shutting down the arm; end it again.", error_code="teardown_unconfirmed"
                )
            await asyncio.sleep(0.05)
        running.enter("stopping")

    async def _ended(self, running: _Running) -> tuple[int | None, str | None]:
        """Wait for the save after the hold: the episode's index in the recording, or why it has none."""
        if running.ending is None:
            return None, "The episode was not saved: the runtime session closed or the arm could not be held."
        try:
            ended = await running.ending
        except Exception as error:
            return None, f"The episode was not saved: {error}"
        if ended.error is not None or not ended.saved:
            return None, f"The episode was not saved: {ended.error or 'discarded'}"
        try:
            return await self._episode_index(running.dataset_id, ended.episodes_recorded or 0), None
        except Exception:
            logger.exception(
                "Evaluation {} trial {}: reading the episode index failed", running.evaluation_id, running.index
            )
            return None, "The episode was saved, but Studio could not tell its index in the dataset."

    def _finish_in_background(self, running: _Running) -> None:
        """Once the save is done, write the episode's index to the stopped (or scored) trial and let it go."""

        async def finish() -> None:
            try:
                episode_index, error = await self._ended(running)
                async with self._db() as db:
                    await EvaluationService(db).trial_episode(
                        running.project_id, running.evaluation_id, running.index, running.attempt, episode_index, error
                    )
                logger.info(
                    "Evaluation {} trial {}: episode {} ({})",
                    running.evaluation_id,
                    running.index,
                    episode_index,
                    error or "saved",
                )
            except Exception:
                logger.exception(
                    "Evaluation {} trial {}: finishing the save failed", running.evaluation_id, running.index
                )
            finally:
                self._let_go(running)

        running.finishing = asyncio.create_task(finish())

    async def _episode_index(self, dataset_id: UUID, episodes_recorded: int) -> int:
        """Where the episode just saved lands in the dataset: after those on disk and those saved before it."""
        async with self._db() as db:
            dataset = await DatasetService(db).get_dataset_by_id(dataset_id)
        return dataset_episodes(dataset) + episodes_recorded - 1

    def _running_attempt(self, evaluation: Evaluation, trial: EvaluationTrial) -> _Running:
        running = self._running.get(evaluation.id)
        if trial.status != "running" or running is None or running.index != trial.index:
            raise EvaluationError(f"Trial {trial.index} is not running.", error_code="trial_not_running")
        if running.phase != "running" and not _retryable(running):
            raise EvaluationError(f"Trial {trial.index} is stopping already.", error_code="trial_stopping")
        return running

    async def stop_trial(
        self, project_id: UUID, evaluation_id: UUID, index: int, ended_by: TrialEndedBy = "operator"
    ) -> EvaluationTrial:
        """Hold, then save the running trial's episode in the background; the trial waits for its result.

        Raises:
            EvaluationError: The trial is not running.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            return await self._stop(evaluation, trial, ended_by)

    async def _stop(self, evaluation: Evaluation, trial: EvaluationTrial, ended_by: TrialEndedBy) -> EvaluationTrial:
        """Hold, write the trial stopped (its episode to follow), and save in the background; hold the lock."""
        running = self._running_attempt(evaluation, trial)
        await self._hold(running, save=True, reason=None)
        if running.ending is None:
            await self._lost(running, trial)
            async with self._db() as db:
                return (await EvaluationService(db).trial(running.project_id, evaluation.id, trial.index))[1]
        async with self._db() as db:
            stopped = await EvaluationService(db).trial_stopped(
                running.project_id,
                evaluation.id,
                trial,
                ended_by=ended_by,
                episode_index=None,
                error=None,
                held_at=running.held_at,
            )
        self._finish_in_background(running)
        logger.info("Evaluation {} trial {} held ({}); saving", evaluation.id, trial.index, ended_by)
        return stopped

    async def _time_limit(self, running: _Running, seconds: float) -> None:
        """Hold, then save, then score Fail + Timeout; a failed save leaves the trial stopped and unscored.

        A motion deadline: at expiry the arm stops at once (revoked and latched, outside both locks, even while the
        Start still writes the trial down); the receipted hold, the save and the score follow under the lock.
        """
        await asyncio.sleep(seconds)
        live = self._running.get(running.evaluation_id) is running and running.phase in {"starting", "running"}
        if live and (session := self._registry.get(running.session_id)) is not None:
            session.latch_now()
        try:
            async with self._locks[running.evaluation_id]:
                if self._running.get(running.evaluation_id) is not running or running.phase != "running":
                    return
                evaluation, trial = await self._read(running.project_id, running.evaluation_id, running.index)
                if trial.status != "running" or self._running.get(running.evaluation_id) is not running:
                    return
                await self._hold(running, save=True, reason="time_limit", owner="time_limit")
                if running.held_at is not None and running.ending is not None:
                    async with self._db() as db:
                        await EvaluationService(db).trial_held(
                            running.project_id, evaluation.id, trial, running.held_at
                        )
            episode_index, error = await self._ended(running)
            async with self._locks[running.evaluation_id], self._db() as db:
                service = EvaluationService(db)
                evaluation, trial = await service.trial(running.project_id, running.evaluation_id, running.index)
                if trial.status != "running" or trial.attempt != running.attempt:
                    return
                if error is None:
                    try:
                        await service.trial_timed_out(
                            running.project_id, evaluation, trial, episode_index=episode_index
                        )
                        self._let_go(running)
                        return
                    except Exception:
                        # The episode is saved: keep it, stopped and unscored, for the operator to score.
                        logger.exception(
                            "Evaluation {} trial {}: saving it as Fail + Timeout failed; left for the operator",
                            evaluation.id,
                            trial.index,
                        )
                if running.ending is None:  # the session ended before the arm held: stopped once, runs again
                    await service.trial_reset(running.project_id, evaluation.id, trial)
                    self._let_go(running)
                    return
                await service.trial_stopped(
                    running.project_id,
                    evaluation.id,
                    trial,
                    ended_by="time_limit",
                    episode_index=episode_index,
                    error=error,
                    held_at=running.held_at,
                )
                self._let_go(running)
                logger.warning(
                    "Evaluation {} trial {}: not scored at the time limit ({})", evaluation.id, trial.index, error
                )
        except Exception:
            # Nothing is let go here: only the stop that got a receipt (or a verified teardown) clears the trial.
            logger.exception(
                "Evaluation {} trial {}: stopping at the time limit failed", running.evaluation_id, running.index
            )

    async def _watch_session(self, running: _Running, session: RuntimeSession) -> None:
        """Stop the trial as soon as its session closes (its page lost the connection), not at its time limit, or as
        soon as its recording is lost (the session already stopped the arm): interrupted, unscored."""
        while not session.finished.is_set():
            if (reason := session.episode_lost(running.episode_id)) is not None:
                await self._stop_lost_recording(running, reason)
                return
            await asyncio.sleep(0.2)
        try:
            async with self._locks[running.evaluation_id]:
                if self._running.get(running.evaluation_id) is not running or running.phase != "running":
                    return
                await self._read(running.project_id, running.evaluation_id, running.index)  # recovers it
        except Exception:
            logger.exception(
                "Evaluation {} trial {}: stopping after its session closed failed", running.evaluation_id, running.index
            )

    async def _stop_lost_recording(self, running: _Running, reason: str) -> None:
        """The recorder lost the episode while the model drove: hold on a receipt, and stop the attempt as
        interrupted (``recording_lost``), unscored; Prepare retry runs it again."""
        async with self._locks[running.evaluation_id]:
            if self._running.get(running.evaluation_id) is not running or running.phase != "running":
                return
            evaluation, trial = await self._read(running.project_id, running.evaluation_id, running.index)
            if trial.status != "running" or trial.attempt != running.attempt:
                return
            try:
                await self._hold(running, save=False, reason=None, owner="recording_lost")
            except EvaluationError:
                logger.exception(
                    "Evaluation {} trial {}: its recording was lost and the arm did not confirm it holds",
                    running.evaluation_id,
                    running.index,
                )
                return  # Stopping…, unowned: the operator's stop or End session takes it over
            if running.ending is not None:
                with contextlib.suppress(Exception):
                    await running.ending
            async with self._db() as db:
                await EvaluationService(db).trial_stopped(
                    running.project_id,
                    evaluation.id,
                    trial,
                    ended_by="recording_lost",
                    episode_index=None,
                    error=f"The recording was lost while the model drove: {reason}",
                    held_at=running.held_at,
                )
            self._let_go(running)
            logger.warning(
                "Evaluation {} trial {}: its recording was lost ({}); interrupted",
                running.evaluation_id,
                running.index,
                reason,
            )

    async def score_trial(
        self, project_id: UUID, evaluation_id: UUID, index: int, score: TrialScore
    ) -> EvaluationTrial:
        """Record the trial's result. A running trial is held first and scored on the hold, its episode saved after.

        Raises:
            EvaluationError: A label is not one of the evaluation's (400); the trial has not run, was interrupted,
                or ``score.attempt`` is not the attempt it is on (409). A refused score never stops the trial.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            check_label_ids(evaluation, [*(score.label_ids or []), *score.add_label_ids, *score.remove_label_ids])
            if score.attempt != trial.attempt:
                raise EvaluationService._refusal(trial, score.attempt)
            # Before a running trial is stopped: a refused score never stops it, and the operator's stop is no timeout.
            check_timeout_not_added(evaluation, trial, label_ids=score.label_ids, add_label_ids=score.add_label_ids)
            stop_reason_result = score.result
            if evaluation.multi_eval is not None:
                target = trial_target_count(evaluation.multi_eval, trial.scene_id)
                sent_items = "item_outcomes" in score.model_fields_set and score.item_outcomes is not None
                raw_items = score.item_outcomes if sent_items else trial.item_outcomes
                normalized = normalize_item_outcomes(raw_items, target_count=target, pad_missing_as_fail=True)
                if stop_reason_result is None or sent_items:
                    stop_reason_result = derive_multi_eval_result(normalized, target)
            elif "item_outcomes" in score.model_fields_set and score.item_outcomes is not None:
                raise EvaluationError(
                    "item_outcomes can only be set on a multi-eval evaluation.",
                    error_code="not_multi_eval",
                    http_status=400,
                )
            elif score.result is None and trial.status != "scored":
                raise EvaluationError(
                    f"Trial {trial.index} has no result yet: send Success or Fail.",
                    error_code="result_required",
                    http_status=400,
                )
            if trial.status == "running":
                running = self._running_attempt(evaluation, trial)
                await self._hold(running, save=True, reason=stop_reason_result or "fail")
                async with self._db() as db:
                    # The result stands even if the session ended meanwhile: then the trial has no recording.
                    trial = await EvaluationService(db).trial_stopped(
                        project_id,
                        evaluation_id,
                        trial,
                        ended_by="operator",
                        episode_index=None,
                        error=None if running.ending is not None else "The session ended; no recording was saved.",
                        held_at=running.held_at,
                    )
                if running.ending is not None:
                    self._finish_in_background(running)
                else:
                    self._let_go(running)
            async with self._db() as db:
                return await EvaluationService(db).trial_scored(project_id, evaluation, trial, score)

    async def abort_trial(
        self,
        project_id: UUID,
        evaluation_id: UUID,
        index: int,
        attempt: int | None = None,
        *,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> EvaluationTrial:
        """Abort: hold, then discard the episode; the trial is pending again. Returns on the hold receipt.

        ``request_id`` names a Start: a stop for it wins wherever that Start is (not sent yet, waiting, starting,
        or through): it never hands over, or what it started is held. A Start that never handed over still holds
        ``session_id``'s follower (whatever drove it, teleop too). ``attempt`` aborts a running attempt.

        Raises:
            EvaluationError: The attempt is not running (409); ``hold_unconfirmed`` / ``teardown_unconfirmed``.
        """
        if request_id is not None:
            await self._check_start_named(project_id, evaluation_id, index)
        early, during_start = self._stop_first(evaluation_id, index, attempt, request_id, session_id)
        async with self._locks[evaluation_id]:
            _evaluation, trial = await self._read(project_id, evaluation_id, index)
            running = self._running.get(evaluation_id)
            ours = running is not None and running.index == index
            if request_id is not None:
                if ours and running is not None and running.request_id != request_id:
                    raise _start_mismatch(index)
                if not ours:
                    if trial.status != "pending":
                        raise _start_mismatch(index)
                    # That Start never handed over (or never came): stop wins; hold the follower it would drive.
                    return await self._hold_unstarted(trial, session_id or (early.session_id if early else None))
                if running is not None and running.phase == "stopping" and trial.status == "pending":
                    return await self._retry_unstarted(running, trial)  # its own unconfirmed stop: hold again
            if (request_id is not None or during_start) and running is not None and ours:
                attempt = running.attempt  # it handed over first: abort the attempt it started
            elif during_start:
                return await self._hold_unstarted(trial, early.session_id if early else session_id)
            if (
                trial.attempt == attempt
                and running is not None
                and ours
                and running.phase != "running"
                and not _retryable(running)
            ):
                raise EvaluationError(f"Trial {index} is stopping already.", error_code="trial_stopping")
            if trial.attempt != attempt or trial.status != "running" or running is None or not ours:
                raise _not_abortable(trial, attempt or 0)
            if not await self._discard(running):
                # The session ended (teardown verified): stopped once, pending again.
                await self._lost(running, trial)
                async with self._db() as db:
                    return (await EvaluationService(db).trial(project_id, evaluation_id, index))[1]
            async with self._db() as db:
                return await EvaluationService(db).trial_reset(project_id, evaluation_id, trial)

    async def _check_start_named(self, project_id: UUID, evaluation_id: UUID, index: int) -> None:
        """Before anything is latched: a stop naming a Start of trial ``index`` while another trial runs, or for a
        trial that is no longer waiting to run, names no Start that could be driving.

        Raises:
            EvaluationError: ``start_mismatch``.
        """
        live = self._running.get(evaluation_id)
        if live is not None and live.index != index:
            raise _start_mismatch(index)
        if live is None:
            async with self._db() as db:
                _evaluation, trial = await EvaluationService(db).trial(project_id, evaluation_id, index)
            if trial.status != "pending":
                raise _start_mismatch(index)

    def _stop_first(
        self, evaluation_id: UUID, index: int, attempt: int | None, request_id: str | None, session_id: str | None
    ) -> tuple[_Running | None, bool]:
        """Before either lock: whatever drives the follower this stop is for stops now (revoked and latched), even
        while the Start waits for the session or writes the trial down. The live entry seen, and whether it is a
        Start this stop cancels.

        Raises:
            EvaluationError: ``start_mismatch``: another Start runs this trial (the caller's session is not held).
        """
        if request_id is not None:
            self._remember_stop(request_id)
        early = self._running.get(evaluation_id)
        live = early if early is not None and early.index == index else None
        if request_id is not None and live is not None and live.request_id != request_id:
            raise _start_mismatch(index)
        during_start = (
            live is not None
            and live.phase == "starting"
            and (request_id is not None or (attempt is not None and attempt in {live.attempt, live.attempt - 1}))
        )
        if live is not None and (request_id is not None or during_start):
            live.stop_requested = True
            if (bound := self._registry.get(live.session_id)) is not None:
                if live.phase == "starting":
                    bound.cancel_start(live.episode_id)
                bound.latch_now()
        elif request_id is not None and session_id is not None and (caller := self._registry.get(session_id)):
            caller.latch_now()  # the Start never came: stop wins over whatever drives this session (teleop too)
        return early, during_start

    async def _retry_unstarted(self, running: _Running, trial: EvaluationTrial) -> EvaluationTrial:
        """A Start that never handed over left the trial Stopping… without a receipt: hold again; on the receipt
        (or a verified teardown) the trial is let go, pending on the same attempt.

        Raises:
            EvaluationError: ``trial_stopping`` (another stop owns it), ``hold_unconfirmed``, ``teardown_unconfirmed``.
        """
        if running.owner is not None:
            raise EvaluationError(f"Trial {trial.index} is stopping already.", error_code="trial_stopping")
        running.owner = "operator"
        try:
            held = await self._hold_unstarted(trial, running.session_id)
        except BaseException:
            running.owner = None
            raise
        self._let_go(running)
        return held

    def _remember_stop(self, request_id: str) -> None:
        now = time.monotonic()
        self._stop_intents = {key: at for key, at in self._stop_intents.items() if now - at < _STOP_INTENT_S}
        self._stop_intents[request_id] = now

    async def _hold_unstarted(self, trial: EvaluationTrial, session_id: str | None) -> EvaluationTrial:
        """The Start never handed over: hold the follower of its session anyway (teleop may drive it), and answer
        with the receipt.

        Raises:
            EvaluationError: ``hold_unconfirmed`` or ``teardown_unconfirmed``.
        """
        session = self._registry.get(session_id) if session_id is not None else None
        if session is None or session.finished.is_set():
            return trial  # no live session: nothing drives that follower
        try:
            held = await _unless_closed(session, session.hold())
        except _SessionClosedError:
            deadline = time.monotonic() + _TEARDOWN_WAIT_S
            while not session.finished.is_set():
                if time.monotonic() > deadline:
                    raise EvaluationError(
                        "The session is still shutting down the arm; end it again.", error_code="teardown_unconfirmed"
                    ) from None
                await asyncio.sleep(0.05)
            return trial
        except Exception as error:
            raise EvaluationError(
                f"The arm did not confirm it holds: {error}. Try again, or end the session.",
                error_code="hold_unconfirmed",
            ) from error
        return trial.model_copy(update={"held_at": held.held_at})

    async def reset_trial(self, project_id: UUID, evaluation_id: UUID, index: int, attempt: int) -> EvaluationTrial:
        """Run ``attempt`` again: works for an unscored attempt OR a previously scored trial (re-run).

        Refused if another trial in the evaluation is currently running.

        Raises:
            EvaluationError: Another trial is running, the trial has not run, or another attempt started (409).
        """
        async with self._locks[evaluation_id]:
            _evaluation, trial = await self._read(project_id, evaluation_id, index)
            if trial.attempt != attempt or trial.status not in {"running", "stopped", "scored"}:
                raise _not_abortable(trial, attempt)
            running = self._running.get(evaluation_id)
            if running is not None and running.index != index:
                raise EvaluationError(
                    f"Trial {running.index} is running; stop it before re-running another trial.",
                    error_code="trial_running",
                )
            if trial.status == "running" and running is not None and running.index == index:
                if running.phase != "running":
                    raise EvaluationError(f"Trial {index} is stopping already.", error_code="trial_stopping")
                await self._discard(running)
            async with self._db() as db:
                return await EvaluationService(db).trial_reset(project_id, evaluation_id, trial)

    async def _discard(self, running: _Running) -> bool:
        """Hold, then discard the episode in the background; hold the lock. False if the session was gone."""
        await self._hold(running, save=False, reason="abort")
        if running.ending is None:
            self._let_go(running)
            return False
        self._finish_discard_in_background(running)
        return True

    def _finish_discard_in_background(self, running: _Running) -> None:
        async def finish() -> None:
            try:
                if running.ending is not None:
                    ended = await running.ending
                    if ended.error is not None:
                        logger.warning("Evaluation {} trial {}: {}", running.evaluation_id, running.index, ended.error)
            except Exception:
                logger.exception("Evaluation {} trial {}: discarding failed", running.evaluation_id, running.index)
            finally:
                self._let_go(running)

        running.finishing = asyncio.create_task(finish())

    async def skip_model(self, project_id: UUID, evaluation_id: UUID, model_id: UUID) -> Evaluation:
        """Skip a model's pending trials: they become ``skipped`` and never run.

        Raises:
            EvaluationError: A trial of that model is in progress (``trial_running``).
        """
        async with self._locks[evaluation_id]:
            async with self._db() as db:
                evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation_id)
            evaluation = await self._recover(project_id, evaluation)
            running = self._running.get(evaluation_id)
            if running is not None and evaluation.trials[running.index].model_id == model_id:
                raise EvaluationError(
                    "A trial of this model is in progress; stop it first.", error_code="trial_running"
                )
            async with self._db() as db:
                skipped = await EvaluationService(db).skip_model(project_id, evaluation_id, model_id)
            return skipped.model_copy(update={"live": self.live(evaluation_id)})

    def follower_of(self, project_id: UUID, session_id: str) -> UUID:
        """The follower robot of a live session's environment.

        Raises:
            ResourceNotFoundError: No such live session in the project.
            EvaluationError: The session has no environment loaded.
        """
        environment = self._session(project_id, session_id).state().environment
        if environment is None:
            raise EvaluationError("Load an environment in the session first.", error_code="no_environment")
        return environment.robot_id

    def capture_start(self, project_id: UUID, session_id: str, sim_status: dict[str, Any] | None) -> SceneStart:
        """How a scene starts now in a live session: its follower's pose and the simulation's seed and objects."""
        return capture_start(self._session(project_id, session_id).store, sim_status)

    async def reset_scene(
        self,
        project_id: UUID,
        evaluation_id: UUID,
        index: int,
        request: SceneReset,
        *,
        sim_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> SceneResetDone:
        """Reset a scene for a pending trial: smoothly move the follower to the scene's start pose, and (when
        ``request.objects`` is set on a simulated follower) reset the simulation's objects.

        The follower moves only while it holds (no control drives it) and nothing records.

        Raises:
            ResourceNotFoundError: No such evaluation, trial or live session in the project.
            EvaluationError: A trial runs, the trial has run, the session is driving or recording, or the scene has
                no start pose for the arm.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            if (running := self._running.get(evaluation_id)) is not None:
                raise EvaluationError(f"Trial {running.index} is running; stop it first.", error_code="trial_running")
            if trial.status != "pending":
                raise EvaluationError(
                    f"Trial {index} has run already; reset it to run it again.", error_code="trial_not_pending"
                )
            session = self._session(project_id, request.session_id)
            self._check_session(session, evaluation)
            if session.state().control is not None:
                raise EvaluationError(
                    "Something drives the arm (teleoperation or a model); hold it first.", error_code="control_active"
                )
            scene = next((s for s in evaluation.scenes if s.id == trial.scene_id), None)
            start = scene.start if scene is not None else None
            arm: Literal["moved", "skipped"] = "skipped"
            moved_s = 0.0
            if request.arm:
                if start is None or not start.joints:
                    raise EvaluationError(
                        "This scene has no start pose yet: it is kept when its photo is taken in a session, "
                        "or when its first trial starts.",
                        error_code="no_start_pose",
                    )
                store = session.store
                if store is None:
                    raise EvaluationError("The session has no follower.", error_code="no_environment")
                try:
                    await session.release_follower()  # a latched hold ignores the move otherwise
                except RuntimeSessionCommandError as error:
                    raise EvaluationError(error.message, error_code=error.error_code) from error
                moved_s = await move_follower(store, start.joints)
                arm = "moved"
            objects: ObjectsReset = "skipped"
            if request.objects:
                if sim_url is None:
                    raise EvaluationError(
                        "The follower is a real arm: only the arm pose can be reset automatically.",
                        error_code="not_simulated",
                    )
                objects = await reset_simulation_objects(sim_url, start, transport=transport)
            logger.info(
                "Evaluation {} trial {}: scene {} reset (arm {}, objects {})",
                evaluation_id,
                index,
                trial.scene_id,
                arm,
                objects,
            )
            return SceneResetDone(arm=arm, objects=objects, moved_s=round(moved_s, 2))

    def capture_frame(self, project_id: UUID, session_id: str, camera_key: str) -> Any:
        """The latest frame (RGB, HxWx3) of a camera of a live session.

        Raises:
            ResourceNotFoundError: No such live session in the project.
            EvaluationError: The session has no such camera, or no frame from it yet.
        """
        session = self._session(project_id, session_id)
        store = session.store
        if store is None or camera_key not in store.spec.observations:
            raise EvaluationError(
                f"The session has no camera {camera_key!r}.", error_code="camera_not_found", http_status=404
            )
        frame = store.read_observation(camera_key)
        if frame is None:
            raise EvaluationError(f"Camera {camera_key!r} has no frame yet.", error_code="no_frame")
        return frame.value.copy()

    def capture_frames(self, project_id: UUID, session_id: str) -> dict[str, Any]:
        """The latest frame (RGB, HxWx3) of every camera of a live session that has one, by camera key.

        Raises:
            ResourceNotFoundError: No such live session in the project.
        """
        store = self._session(project_id, session_id).store
        if store is None:
            return {}
        frames = {key: store.read_observation(key) for key in store.spec.observations}
        return {key: frame.value.copy() for key, frame in frames.items() if frame is not None}


class _SessionClosedError(Exception):
    """The session closed before what was asked of it finished."""


async def _unless_closed[T](session: RuntimeSession, work: Awaitable[T]) -> T:
    """``work``, unless the session closes first: then it is cancelled.

    Raises:
        _SessionClosedError: The session closed first.
    """
    task = asyncio.ensure_future(work)
    closed = asyncio.ensure_future(session.closed.wait())
    try:
        await asyncio.wait({task, closed}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        closed.cancel()
    if task.done():
        error = task.exception()
        if isinstance(error, RuntimeSessionCommandError) and error.error_code == "session_closed":
            raise _SessionClosedError from error
        return task.result()
    task.cancel()
    raise _SessionClosedError


def pose_offset(
    scene: Scene | None,
    joints: Sequence[SessionJoint],
    reading: Mapping[str, float] | None,
    age_s: float | None,
) -> PoseOffset | None:
    """The follower against the scene's start pose, over the arm joints both have; ``None`` = not measured.

    Not measured: the scene has no start pose, or there is no fresh follower reading, or no arm joint in common.
    """
    pose = scene.start.joints if scene is not None and scene.start is not None else None
    if not pose or reading is None or age_s is None or age_s > FRESH_S:
        return None
    arm = [joint for joint in joints if joint.role == "arm" and joint.name in pose and joint.name in reading]
    if not arm:
        return None
    offsets = {joint.name: round(float(reading[joint.name]) - float(pose[joint.name]), 3) for joint in arm}
    worst = max(offsets, key=lambda name: abs(offsets[name]))
    units = {joint.unit for joint in arm}
    return PoseOffset(
        unit=units.pop() if len(units) == 1 else "unknown", max=abs(offsets[worst]), worst=worst, joints=offsets
    )


def trial_runtime(model: SessionModel) -> TrialRuntime:
    """How the model ran, as the session acknowledged it; the resolved device only if the worker reported one."""
    return TrialRuntime(
        backend=model.backend,
        variant=model.variant,
        device_requested=model.device,
        device_resolved=model.resolved_device,
    )


def _is_loaded(loaded: SessionModel | None, wanted: EvaluationModel) -> bool:
    """Whether the session's model is exactly the one the trial runs: model, format, variant and device."""
    if loaded is None:
        return False
    return (
        loaded.model_id == wanted.model_id
        and loaded.backend == wanted.backend
        and loaded.variant == wanted.variant
        and loaded.device == wanted.device
    )


async def _command[R](
    session: RuntimeSession,
    name: str,
    command: BaseModel,
    reply: type[R] | Any = dict[str, Any],
    *,
    timeout: float = _COMMAND_S,  # noqa: ASYNC109 - the bus enforces it
) -> R:
    """Send ``command`` onto the session's bus, as its websocket forwards a client's command.

    Raises:
        RuntimeSessionCommandError: Refused, nothing serves it now, or it timed out (409).
    """
    session.check_command(name)
    try:
        return await session.bus.request(command_key(name), command, reply, timeout=timeout)
    except BusRequestError as error:
        raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
    except NoResponderError as error:
        raise RuntimeSessionCommandError(
            f"Nothing can {name} right now; load what it needs first.", error_code="command_unavailable"
        ) from error
    except TimeoutError as error:
        raise RuntimeSessionCommandError(f"{name} did not finish in time", error_code="command_timeout") from error


def _retryable(running: _Running) -> bool:
    """A stop that could not confirm the hold (nothing owns it): it may be tried again."""
    return running.phase == "stopping" and running.owner is None and running.held_at is None


def _start_mismatch(index: int) -> EvaluationError:
    return EvaluationError(
        f"That Start is not the one running trial {index} (another Start or session runs it); reload the trial.",
        error_code="start_mismatch",
    )


def _not_abortable(trial: EvaluationTrial, attempt: int) -> EvaluationError:
    if trial.status == "scored":
        return EvaluationError(
            f"Trial {trial.index} is scored already ({trial.result}); edit its result instead.",
            error_code="trial_scored",
        )
    if trial.attempt > attempt:
        return EvaluationError(
            f"Trial {trial.index} has started again since (attempt {trial.attempt}, not {attempt}).",
            error_code="stale_attempt",
        )
    return EvaluationError(f"Trial {trial.index} is not running.", error_code="trial_not_running")

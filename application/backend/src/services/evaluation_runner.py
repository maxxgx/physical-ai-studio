"""Run evaluation trials in a live runtime session: the model drives while the evaluation's dataset records.

A trial is one episode. Starting one sends the session the commands its websocket client would send, onto the
session's bus, in this order:

1. ``load_dataset`` (the evaluation's dataset), if another one or none is loaded;
2. ``load_model`` (the trial's model, backend, device and variant), if another one or none is loaded;
3. ``set_control`` (the model, with the trial's prompt as its task);
4. ``start_episode`` (the prompt as the task).

The control starts before the episode because ``set_control`` discards an open episode (an episode records one
way of driving), so the first moment of the run, before the episode opens, is not recorded.

Stopping (the operator, the time limit, or the result of a running trial) sends ``save_episode`` and then
``set_control`` back to teleoperation (or to hold), and records the episode's index on the trial. The model drives
until the episode is saved, for the same reason. A failed save is kept as the trial's ``error``.

The runner holds which trial runs in which session in memory, as the session itself lives in memory: after a
restart a trial still marked running is stopped as lost the next time its evaluation is touched.

What the session API makes awkward (prototype notes):

- ``set_control`` discards an open episode, so an episode cannot span "model starts" or "hand back": the model
  starts unrecorded, and keeps driving while the episode is saved (a video encode can take seconds). A session
  command that saves and switches in one step, or holds before it saves, would fix both.
- ``save_episode`` does not say which episode it saved. The index is worked out from the dataset on disk plus the
  episodes the session has saved since it loaded it; the episode shows in the dataset only once the session
  unloads the dataset (copies it back).
- The session belongs to its websocket, so a trial needs a live session the UI opened (``session_id`` from its
  ``state`` message) and dies with it.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from db.engine import get_async_db_session_ctx
from exceptions import EvaluationError, ResourceNotFoundError, ResourceType, RuntimeSessionCommandError
from runtime_session.bus import BusRequestError, NoResponderError, command_key
from runtime_session.dataset import dataset_episodes
from schemas.evaluation import SceneResetDone, SceneStart, TrialScore
from schemas.runtime_session import (
    DiscardEpisodeCommand,
    LoadDatasetCommand,
    LoadModelCommand,
    SaveEpisodeCommand,
    SetControlCommand,
    StartEpisodeCommand,
    TeleopControlConfig,
)
from services.dataset_service import DatasetService
from services.evaluation_service import EvaluationService, check_label_ids, check_timeout_not_added
from services.scene_reset import capture_start, follower_joints, move_follower, reset_simulation_objects
from workers.dataset_worker import RecordingStatus

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager
    from uuid import UUID

    import httpx
    from pydantic import BaseModel
    from sqlalchemy.ext.asyncio import AsyncSession

    from runtime_session.registry import RuntimeSessionRegistry
    from runtime_session.session import RuntimeSession
    from schemas.evaluation import Evaluation, EvaluationModel, EvaluationTrial, ObjectsReset, SceneReset, TrialEndedBy
    from schemas.runtime_session import SessionModel

_COMMAND_S = 600.0
"""How long one command may take: loading a model or a big dataset takes a while; the socket waits as long."""

_STOP_COMMAND_S = 60.0
"""How long saving the episode or switching the control back may take before the trial is stopped anyway."""

type DbFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


@dataclass
class _Running:
    project_id: UUID
    evaluation_id: UUID
    index: int
    session_id: str
    dataset_id: UUID
    episode_id: str
    timer: asyncio.Task[None] | None = None
    watcher: asyncio.Task[None] | None = None


class EvaluationRunner:
    """Starts and stops evaluation trials in runtime sessions; one per API process."""

    def __init__(self, registry: RuntimeSessionRegistry, db: DbFactory = get_async_db_session_ctx) -> None:
        self._registry = registry
        self._db = db
        self._running: dict[UUID, _Running] = {}
        """The trial running in each evaluation, at most one."""
        self._locks: defaultdict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        """One per evaluation: its trials start, stop and are scored one at a time."""
        self._starting: set[str] = set()
        """Sessions a trial is being started in; with ``_running``, a session runs one trial at a time."""

    def running_trial(self, evaluation_id: UUID) -> int | None:
        """The index of the trial running in the evaluation, if one runs in this process."""
        running = self._running.get(evaluation_id)
        return running.index if running is not None else None

    async def close(self) -> None:
        """Stop the time limits; the sessions closing discard the open episodes."""
        for running in self._running.values():
            for task in (running.timer, running.watcher):
                if task is not None:
                    task.cancel()
        self._running.clear()

    async def refresh(self, project_id: UUID, evaluation: Evaluation) -> Evaluation:
        """The evaluation, with a trial marked running that no live session runs stopped as lost.

        Polling the evaluation is how a client learns a trial ended: a trial whose session closed (its page lost
        its connection) or that a restart left behind reads stopped by ``session_closed`` at once.
        """
        if not self._stale(evaluation):
            return evaluation
        async with self._locks[evaluation.id]:
            async with self._db() as db:
                evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation.id)
            return await self._recover(project_id, evaluation)

    def _stale(self, evaluation: Evaluation) -> bool:
        running = self._running.get(evaluation.id)
        for trial in evaluation.trials:
            if trial.status != "running":
                continue
            if running is None or running.index != trial.index:
                return True
            session = self._registry.get(running.session_id)
            if session is None or session.closed.is_set():
                return True
        return False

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
        if running is not None:
            session = self._registry.get(running.session_id)
            trial = evaluation.trials[running.index] if running.index < len(evaluation.trials) else None
            if (session is None or session.closed.is_set()) and trial is not None and trial.status == "running":
                await self._stop(evaluation, trial, "session_closed")
                async with self._db() as db:
                    evaluation = await EvaluationService(db).get_evaluation(project_id, evaluation.id)
                running = None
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
                logger.warning("Evaluation {} trial {} was left running; stopped as lost", evaluation.id, trial.index)
                await service.trial_stopped(
                    project_id,
                    evaluation.id,
                    trial,
                    ended_by="session_closed",
                    episode_index=None,
                    error="Studio stopped while the trial ran; its episode was not saved.",
                )
            return await service.get_evaluation(project_id, evaluation.id)

    def _session(self, project_id: UUID, session_id: str) -> RuntimeSession:
        session = self._registry.get(session_id)
        if session is None or session.closed.is_set() or session.project_id != project_id:
            raise ResourceNotFoundError(ResourceType.RUNTIME_SESSION, session_id)
        return session

    async def start_trial(self, project_id: UUID, evaluation_id: UUID, index: int, session_id: str) -> EvaluationTrial:
        """Load what the trial needs into the session, have the model drive, and start recording its episode.

        Raises:
            ResourceNotFoundError: No such evaluation, trial or live session in the project.
            EvaluationError: The trial has run, another trial runs, or the session is not ready for it.
            RuntimeSessionCommandError: The session refused a command; the follower holds or is teleoperated.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            if evaluation.status == "finished":
                raise EvaluationError("The evaluation is finished.", error_code="evaluation_finished")
            if (running := self._running.get(evaluation_id)) is not None:
                raise EvaluationError(f"Trial {running.index} is running; stop it first.", error_code="trial_running")
            if trial.status != "pending":
                raise EvaluationError(
                    f"Trial {index} has run already; reset it to run it again.", error_code="trial_not_pending"
                )
            session = self._session(project_id, session_id)
            if session_id in self._starting or any(r.session_id == session_id for r in self._running.values()):
                raise EvaluationError("Another trial runs in this session.", error_code="session_busy")
            self._starting.add(session_id)
            try:
                return await self._start(project_id, evaluation, trial, session)
            finally:
                self._starting.discard(session_id)

    async def _start(
        self, project_id: UUID, evaluation: Evaluation, trial: EvaluationTrial, session: RuntimeSession
    ) -> EvaluationTrial:
        """Hold the evaluation's lock, with the session reserved."""
        dataset_id = evaluation.dataset_id
        if dataset_id is None:
            raise EvaluationError("The evaluation's dataset was deleted.", error_code="dataset_missing")
        self._check_session(session, evaluation)
        model = next(m for m in evaluation.models if m.model_id == trial.model_id)
        index = trial.index
        evaluation_id = evaluation.id
        session_id = session.id
        state = session.state()
        if state.dataset is None or state.dataset.dataset_id != dataset_id:
            await _command(session, "load_dataset", LoadDatasetCommand(request_id="", dataset_id=dataset_id))
        if not _is_loaded(state.model, model):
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
        await self._keep_start_pose(project_id, evaluation, trial, session)
        episode_id = f"eval-{evaluation_id.hex[:8]}-{index}"
        try:
            await _command(
                session,
                "set_control",
                SetControlCommand(request_id="", control=evaluation.control.for_prompt(trial.prompt)),
            )
            await _command(
                session,
                "start_episode",
                StartEpisodeCommand(request_id="", task=trial.prompt, dataset_id=dataset_id, episode_id=episode_id),
                RecordingStatus,
            )
            async with self._db() as db:
                started = await EvaluationService(db).trial_started(project_id, evaluation, trial)
        except Exception:
            # Back to how the operator drives between trials; switching the control discards an episode that opened.
            await self._release(session, evaluation)
            raise
        running = _Running(project_id, evaluation_id, index, session_id, dataset_id, episode_id)
        self._running[evaluation_id] = running
        if evaluation.time_limit_s is not None:
            running.timer = asyncio.create_task(self._time_limit(running, evaluation.time_limit_s))
        running.watcher = asyncio.create_task(self._watch_session(running, session))
        logger.info(
            "Evaluation {} trial {} started in session {}: {} on scene {} ({!r})",
            evaluation_id,
            index,
            session_id,
            model.name,
            trial.scene_id,
            trial.prompt,
        )
        return started

    @staticmethod
    def _check_session(session: RuntimeSession, evaluation: Evaluation) -> None:
        """Refuse what would lose or mix up work in the session; changes nothing.

        Raises:
            EvaluationError: Why the trial cannot start in it.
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
        if state.dataset is not None and state.dataset.is_recording:
            raise EvaluationError(
                "An episode is being recorded in the session; save or discard it first.", error_code="episode_open"
            )

    async def stop_trial(
        self, project_id: UUID, evaluation_id: UUID, index: int, ended_by: TrialEndedBy = "operator"
    ) -> EvaluationTrial:
        """Save the running trial's episode and hand the follower back.

        Raises:
            EvaluationError: The trial is not running.
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            return await self._stop(evaluation, trial, ended_by)

    async def _stop(
        self, evaluation: Evaluation, trial: EvaluationTrial, ended_by: TrialEndedBy, *, score_timeout: bool = False
    ) -> EvaluationTrial:
        """Save the episode, hand the follower back, and write the trial stopped; hold the evaluation's lock.

        With ``score_timeout`` (the time limit), a trial whose episode was saved is written stopped and scored Fail +
        Timeout in one commit; one whose save failed or whose session closed is written stopped and unscored, for the
        operator to score (``ended_by`` and ``error`` say why). If that commit fails, the trial is still written
        stopped, unscored, with its saved episode: the operator scores it.
        """
        running = self._running.get(evaluation.id)
        if trial.status != "running" or running is None or running.index != trial.index:
            raise EvaluationError(f"Trial {trial.index} is not running.", error_code="trial_not_running")
        for task in (running.timer, running.watcher):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        try:
            episode_index, error, ended_by = await self._end(running, evaluation, trial, ended_by)
            async with self._db() as db:
                service = EvaluationService(db)
                stopped = None
                if score_timeout and ended_by == "time_limit" and error is None:
                    try:
                        stopped = await service.trial_timed_out(
                            running.project_id, evaluation, trial, episode_index=episode_index
                        )
                    except Exception:
                        # The episode is saved: keep it, stopped and unscored, for the operator to score.
                        logger.exception(
                            "Evaluation {} trial {}: saving it as Fail + Timeout failed; left for the operator",
                            evaluation.id,
                            trial.index,
                        )
                if stopped is None:
                    stopped = await service.trial_stopped(
                        running.project_id,
                        evaluation.id,
                        trial,
                        ended_by=ended_by,
                        episode_index=episode_index,
                        error=error,
                    )
        finally:
            # Only once the trial says so: whoever sees no running trial reads it stopped.
            del self._running[evaluation.id]
        logger.info(
            "Evaluation {} trial {} stopped ({}), episode {}", evaluation.id, trial.index, ended_by, episode_index
        )
        return stopped

    async def _end(
        self, running: _Running, evaluation: Evaluation, trial: EvaluationTrial, ended_by: TrialEndedBy
    ) -> tuple[int | None, str | None, TrialEndedBy]:
        """Save the episode and hand the follower back; the episode's index, why it was not saved, and how it ended."""
        session = self._registry.get(running.session_id)
        if session is None or session.closed.is_set():
            return None, "The runtime session closed during the trial; its episode was not saved.", "session_closed"
        episode_index: int | None = None
        error: str | None = None
        try:
            status: RecordingStatus = await _command(
                session,
                "save_episode",
                SaveEpisodeCommand(request_id="", dataset_id=running.dataset_id, episode_id=running.episode_id),
                RecordingStatus,
                timeout=_STOP_COMMAND_S,
            )
        except RuntimeSessionCommandError as failure:
            error = f"The episode was not saved: {failure.message}"
            logger.warning("Evaluation {} trial {}: {}", evaluation.id, trial.index, error)
        else:
            try:
                episode_index = await self._episode_index(running.dataset_id, status)
            except Exception:
                logger.exception("Evaluation {} trial {}: reading the episode index failed", evaluation.id, trial.index)
                error = "The episode was saved, but Studio could not tell its index in the dataset."
        finally:
            await self._release(session, evaluation)
        return episode_index, error, ended_by

    async def _episode_index(self, dataset_id: UUID, status: RecordingStatus) -> int:
        """Where the episode just saved lands in the dataset: after those on disk and those saved before it."""
        async with self._db() as db:
            dataset = await DatasetService(db).get_dataset_by_id(dataset_id)
        return dataset_episodes(dataset) + status.episodes_recorded - 1

    async def _release(self, session: RuntimeSession, evaluation: Evaluation) -> None:
        """Take the model off the follower: back to teleoperation, or hold. Never raises: holding is the fallback."""
        environment = session.state().environment
        teleop = (
            evaluation.after_trial == "teleop"
            and environment is not None
            and environment.leader_id is not None
            and not environment.autopilot
        )
        attempts = [TeleopControlConfig(), None] if teleop else [None]
        for control in attempts:
            try:
                await _command(
                    session, "set_control", SetControlCommand(request_id="", control=control), timeout=_STOP_COMMAND_S
                )
                return
            except Exception:
                logger.exception("Evaluation {}: switching the control to {} failed", evaluation.id, control)

    async def _time_limit(self, running: _Running, seconds: float) -> None:
        await asyncio.sleep(seconds)
        try:
            async with self._locks[running.evaluation_id]:
                if self._running.get(running.evaluation_id) is not running:
                    return
                evaluation, trial = await self._read(running.project_id, running.evaluation_id, running.index)
                stopped = await self._stop(evaluation, trial, "time_limit", score_timeout=True)
                if stopped.status != "scored":
                    # The session closed, or the episode was not saved: the operator looks at it, nothing is assumed.
                    logger.warning(
                        "Evaluation {} trial {}: not scored at the time limit ({}: {})",
                        evaluation.id,
                        trial.index,
                        stopped.ended_by,
                        stopped.error,
                    )
        except Exception:
            logger.exception(
                "Evaluation {} trial {}: stopping at the time limit failed", running.evaluation_id, running.index
            )

    async def _watch_session(self, running: _Running, session: RuntimeSession) -> None:
        """Stop the trial as soon as its session closes (its page lost the connection), not at its time limit."""
        await session.closed.wait()
        try:
            async with self._locks[running.evaluation_id]:
                if self._running.get(running.evaluation_id) is not running:
                    return
                evaluation, trial = await self._read(running.project_id, running.evaluation_id, running.index)
        except Exception:
            logger.exception(
                "Evaluation {} trial {}: stopping after its session closed failed",
                running.evaluation_id,
                running.index,
            )
        else:
            logger.warning(
                "Evaluation {} trial {}: its session {} closed; stopped as {}",
                evaluation.id,
                trial.index,
                running.session_id,
                trial.ended_by,
            )

    async def _keep_start_pose(
        self, project_id: UUID, evaluation: Evaluation, trial: EvaluationTrial, session: RuntimeSession
    ) -> None:
        """Keep the follower's pose as the scene's start pose, if the scene has none: later trials reset to it."""
        scene = next((s for s in evaluation.scenes if s.id == trial.scene_id), None)
        if scene is None or (scene.start is not None and scene.start.joints):
            return
        joints = follower_joints(session.store)
        if not joints:
            return
        start = (scene.start or SceneStart()).model_copy(update={"joints": joints})
        scenes = [s.model_copy(update={"start": start}) if s.id == scene.id else s for s in evaluation.scenes]
        async with self._db() as db:
            await EvaluationService(db).set_evaluation_scenes(project_id, evaluation.id, scenes)
        logger.info("Evaluation {} scene {}: start pose kept from trial {}", evaluation.id, scene.id, trial.index)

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
        sim_url: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> SceneResetDone:
        """Reset a simulated scene for a pending trial: the follower to the scene's start pose, then its objects.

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
                moved_s = await move_follower(store, start.joints)
                arm = "moved"
            objects: ObjectsReset = "skipped"
            if request.objects:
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

    async def score_trial(
        self, project_id: UUID, evaluation_id: UUID, index: int, score: TrialScore
    ) -> EvaluationTrial:
        """Record the trial's result; a running trial is stopped first, its episode saved.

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
            if score.result is None and trial.status != "scored":
                raise EvaluationError(
                    f"Trial {trial.index} has no result yet: send Success or Fail.",
                    error_code="result_required",
                    http_status=400,
                )
            if trial.status == "running":
                trial = await self._stop(evaluation, trial, "operator")
            async with self._db() as db:
                return await EvaluationService(db).trial_scored(project_id, evaluation, trial, score)

    async def abort_trial(self, project_id: UUID, evaluation_id: UUID, index: int, attempt: int) -> EvaluationTrial:
        """Abort ``attempt`` while it runs: discard its episode, hand the follower back, and make the trial pending.

        Checked under the evaluation's lock, after whatever got the lock first: an Abort that queued behind the time
        limit finds the attempt scored and changes nothing.

        Raises:
            EvaluationError: The attempt is not running (scored, stopped, or another attempt started) (409).
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            running = self._running.get(evaluation_id)
            if trial.attempt != attempt or trial.status != "running" or running is None or running.index != index:
                raise _not_abortable(trial, attempt)
            await self._discard(running, evaluation)
            async with self._db() as db:
                return await EvaluationService(db).trial_reset(project_id, evaluation_id, trial)

    async def reset_trial(self, project_id: UUID, evaluation_id: UUID, index: int, attempt: int) -> EvaluationTrial:
        """Run ``attempt`` again (Prepare retry): an unscored attempt that ran (interrupted, stopped, or running).

        A scored trial is never reset: its result stands and the evaluation may be finished.

        Raises:
            EvaluationError: The trial is scored, has not run, or another attempt started (409).
        """
        async with self._locks[evaluation_id]:
            evaluation, trial = await self._read(project_id, evaluation_id, index)
            if trial.attempt != attempt or trial.status not in {"running", "stopped"}:
                raise _not_abortable(trial, attempt)
            running = self._running.get(evaluation_id)
            if trial.status == "running" and running is not None and running.index == index:
                await self._discard(running, evaluation)
            async with self._db() as db:
                return await EvaluationService(db).trial_reset(project_id, evaluation_id, trial)

    async def _discard(self, running: _Running, evaluation: Evaluation) -> None:
        """Stop the running trial's timers, discard its episode and hand the follower back; hold the lock."""
        del self._running[evaluation.id]
        for task in (running.timer, running.watcher):
            if task is not None:
                task.cancel()
        session = self._registry.get(running.session_id)
        if session is None or session.closed.is_set():
            return
        try:
            await _command(
                session,
                "discard_episode",
                DiscardEpisodeCommand(request_id="", dataset_id=running.dataset_id, episode_id=running.episode_id),
                RecordingStatus,
                timeout=_STOP_COMMAND_S,
            )
        except RuntimeSessionCommandError as failure:  # switching the control discards it anyway
            logger.warning("Evaluation {} trial {}: {}", evaluation.id, running.index, failure.message)
        await self._release(session, evaluation)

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


def _is_loaded(loaded: SessionModel | None, wanted: EvaluationModel) -> bool:
    if loaded is None:
        return False
    return (
        loaded.model_id == wanted.model_id
        and loaded.backend == wanted.backend
        and loaded.variant == wanted.variant
        and wanted.device in {"auto", loaded.device}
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

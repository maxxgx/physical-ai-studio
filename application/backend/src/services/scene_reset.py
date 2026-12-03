"""Put a scene back as it started: the follower's pose, and a simulation's objects.

The follower is moved through the session's store, as any control drives it: the robot worker approaches an
action stamped in the future linearly, so writing the start pose stamped a few seconds ahead moves the arm there
smoothly and then holds it. A simulation's own ``POST /home`` cannot do this while a session holds the follower:
the worker sends the held pose every tick and pulls the arm straight back.

A simulation's objects are put back through its HTTP API (the MuJoCo plugin's ``/seed``, ``/reset`` and
``/objects/{joint}/pose``), as the scene's photo saw them.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx
from loguru import logger

from exceptions import EvaluationError
from runtime_session.store import ACTION, STATE
from schemas.evaluation import SceneStart, SimObjectPose

if TYPE_CHECKING:
    from runtime_session.store import Store
    from schemas.evaluation import ObjectsReset

SIM_TIMEOUT_S = 5.0
MIN_MOVE_S = 1.5
MAX_MOVE_S = 6.0
MOVE_SPEED = 30.0
"""Joint units per second of the slowest move (degrees for most arms); the largest joint change sets the time."""
SETTLE_S = 0.3


def follower_joints(store: Store | None) -> dict[str, float] | None:
    """The follower's measured joint positions by name, or ``None`` before the first measurement."""
    if store is None or (state := store.read(STATE)) is None:
        return None
    return {name: float(value) for name, value in state.named_values().items()}


def move_time(current: dict[str, float], target: dict[str, float]) -> float:
    """How long the move takes: the largest joint change at ``MOVE_SPEED``, within ``MIN_MOVE_S``..``MAX_MOVE_S``."""
    largest = max((abs(target[name] - current[name]) for name in target if name in current), default=0.0)
    return min(MAX_MOVE_S, max(MIN_MOVE_S, largest / MOVE_SPEED))


async def move_follower(store: Store, target: dict[str, float]) -> float:
    """Move the held follower to ``target`` (joints by name) and wait until it is there; the seconds it took.

    Joints the target does not name keep their measured position.

    Raises:
        EvaluationError: The follower has not been measured yet, or the target names none of its joints.
    """
    current = follower_joints(store)
    if current is None:
        raise EvaluationError("The follower has not reported its position yet.", error_code="no_follower_state")
    if not any(name in current for name in target):
        raise EvaluationError(
            "The scene's start pose is for another robot: none of its joints match the follower's.",
            error_code="start_pose_mismatch",
        )
    seconds = move_time(current, target)
    values = [target.get(name, current[name]) for name in current]
    store.write(ACTION, values, timestamp=time.monotonic() + seconds)
    await asyncio.sleep(seconds + SETTLE_S)
    return seconds


async def simulation_status(http_url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """The simulation's status (``GET /health``): its seed and objects, among others; empty if it does not answer."""
    try:
        async with httpx.AsyncClient(timeout=SIM_TIMEOUT_S, transport=transport, trust_env=False) as client:
            response = await client.get(f"{http_url}/health")
            response.raise_for_status()
            status = response.json()
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("The simulation at {} did not report its status: {}", http_url, error)
        return {}
    return status if isinstance(status, dict) else {}


def capture_start(store: Store | None, sim_status: dict[str, Any] | None) -> SceneStart:
    """How the scene starts now: the follower's pose and, from a simulation's status, its seed and objects."""
    seed = sim_status.get("seed") if sim_status else None
    objects: list[SimObjectPose] | None = None
    if sim_status and isinstance(sim_status.get("objects"), list):
        objects = []
        for item in sim_status["objects"]:
            try:
                objects.append(SimObjectPose.model_validate(item))
            except ValueError:
                logger.warning("Skipping a simulation object the scene cannot store: {}", item)
    return SceneStart(
        joints=follower_joints(store),
        sim_seed=seed if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 else None,
        sim_objects=objects or None,
    )


async def reset_simulation_objects(
    http_url: str, start: SceneStart | None, *, transport: httpx.AsyncBaseTransport | None = None
) -> ObjectsReset:
    """Put the simulation's objects back: reset with the scene's seed (the simulation's own seed is restored after),
    then place each object where the photo saw it. Without either, a plain reset.

    Raises:
        EvaluationError: The simulation refused or did not answer.
    """
    seed = start.sim_seed if start is not None else None
    poses = start.sim_objects if start is not None else None
    try:
        async with httpx.AsyncClient(timeout=SIM_TIMEOUT_S, transport=transport, trust_env=False) as client:

            async def post(path: str, body: dict[str, Any] | None = None) -> None:
                response = await client.post(f"{http_url}{path}", json=body)
                response.raise_for_status()

            if seed is not None:
                previous = (await client.get(f"{http_url}/health")).json().get("seed")
                # The simulation runs its commands in order: the reset uses the scene's seed, later ones its own.
                await post("/seed", {"seed": seed})
                await post("/reset")
                await post("/seed", {"seed": previous if isinstance(previous, int) else None})
            elif not poses:
                await post("/reset")
            for pose in poses or []:
                await post(
                    f"/objects/{quote(pose.joint, safe='')}/pose", {"position": pose.position, "wxyz": pose.wxyz}
                )
    except (httpx.HTTPError, ValueError) as error:
        raise EvaluationError(
            f"The simulation did not reset its objects: {error}", error_code="simulation_reset_failed"
        ) from error
    if seed is not None and poses:
        return "seed_and_poses"
    if seed is not None:
        return "seed"
    return "poses" if poses else "reset"

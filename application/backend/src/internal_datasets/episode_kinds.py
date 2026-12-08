"""How each episode of a dataset was recorded: on a simulated or real robot, under teleop or a model.

A recording through the runtime session tags each episode it saves (see ``RuntimeSession.start_episode``). The tags
live next to LeRobot's own metadata, in ``meta/studio_episode_kinds.json``, so they travel with every copy of the
dataset Studio makes (a recording's cache, a training snapshot, an export), and LeRobot never reads them. They are
not a column of LeRobot's episodes parquet: its writers append rows with a fixed schema, so a column the older
episodes lack would break reading the dataset back.

Deleting episodes renumbers the rest; ``reindex_after_delete`` carries the tags over in the same way. An episode
without a tag (recorded before tagging, imported, or recorded outside a session) counts as unknown.

A tag file that exists but cannot be read is never replaced: saving an episode then leaves it as it is (the new
episode goes untagged, the episode itself is saved), deleting episodes refuses to go ahead, and the data mix of that
dataset is not shown.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

EPISODE_KINDS_PATH = Path("meta") / "studio_episode_kinds.json"
"""Relative to the dataset's root."""

_VERSION = 1

RobotKind = Literal["sim", "real"]
ControlKind = Literal["teleop", "model", "autopilot"]
MixBucket = Literal["sim_teleop", "real_teleop", "model", "unknown"]


class EpisodeKind(BaseModel):
    """How one episode was recorded; ``None`` where the session did not know."""

    robot: RobotKind | None = None
    """``sim`` when the environment's follower has a simulation, else ``real``."""
    control: ControlKind | None = None
    """What drove the follower: ``teleop`` (a leader arm or headset), ``model`` (an evaluation trial or DAgger) or
    ``autopilot`` (a simulation's scripted demonstrator)."""

    @property
    def bucket(self) -> MixBucket:
        """Where the episode counts in a data-mix bar."""
        if self.control == "model":
            return "model"
        if self.control in {"teleop", "autopilot"} and self.robot is not None:
            return "sim_teleop" if self.robot == "sim" else "real_teleop"
        return "unknown"


class _KindsFile(BaseModel):
    version: int = _VERSION
    episodes: dict[int, EpisodeKind]


class EpisodeKindsUnreadableError(RuntimeError):
    """The tag file exists but cannot be read or parsed. It is never overwritten: the tags it holds may still be
    recovered by hand, and replacing it would drop them."""


def read_episode_kinds(root: Path) -> dict[int, EpisodeKind]:
    """The tags of the dataset at ``root``, by episode index; empty when it has no tag file.

    Raises:
        EpisodeKindsUnreadableError: The file exists but cannot be read (I/O error, not UTF-8, not valid tags).
    """
    path = root / EPISODE_KINDS_PATH
    try:
        text = path.read_bytes().decode("utf-8")
        return _KindsFile.model_validate_json(text).episodes
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, ValueError) as error:  # ValidationError is a ValueError
        raise EpisodeKindsUnreadableError(f"{path} cannot be read ({error})") from error


def write_episode_kinds(root: Path, kinds: Mapping[int, EpisodeKind]) -> None:
    """Replace the tags of the dataset at ``root``; written next to the file first, then swapped in."""
    path = root / EPISODE_KINDS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    document = _KindsFile(episodes=dict(sorted(kinds.items())))
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(document.model_dump_json(indent=1))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def tag_episode(root: Path, episode_index: int, kind: EpisodeKind) -> None:
    """Record how episode ``episode_index`` of the dataset at ``root`` was recorded.

    Raises:
        EpisodeKindsUnreadableError: The existing tag file is unreadable; it is left as it is, untouched.
        OSError: The new file could not be written; the old one stays in place.
    """
    kinds = read_episode_kinds(root)
    kinds[episode_index] = kind
    write_episode_kinds(root, kinds)


def reindex_after_delete(source: Path, destination: Path, deleted: Iterable[int], total: int) -> None:
    """Carry the tags of ``source`` to ``destination``, the copy without ``deleted`` episodes.

    LeRobot renumbers the kept episodes in their order, from 0, so the n-th kept episode takes index n.

    Raises:
        EpisodeKindsUnreadableError: The source's tags cannot be read; the delete must not go ahead without them.
        OSError: The destination's tags could not be written.
    """
    kinds = read_episode_kinds(source)
    if not kinds:
        return
    gone = set(deleted)
    kept = [index for index in range(total) if index not in gone]
    write_episode_kinds(destination, {new: kinds[old] for new, old in enumerate(kept) if old in kinds})


def count_buckets(root: Path) -> dict[MixBucket, int] | None:
    """Episodes of the dataset at ``root`` per data-mix bucket, untagged ones as unknown.

    ``None`` when it cannot be counted: nothing recorded yet, an ``info.json`` without a valid episode count, or an
    unreadable tag file. Reads two small JSON files, never frames or videos.
    """
    total = total_episodes(root)
    if total is None:
        return None
    try:
        kinds = read_episode_kinds(root)
    except EpisodeKindsUnreadableError as error:
        logger.warning("No data mix for {}: {}", root, error)
        return None
    counts: dict[MixBucket, int] = {"sim_teleop": 0, "real_teleop": 0, "model": 0, "unknown": total}
    for index, kind in kinds.items():
        # A tag past the last episode is stale (left by a copy that lost episodes): it is not counted.
        if 0 <= index < total and (bucket := kind.bucket) != "unknown":
            counts[bucket] += 1
            counts["unknown"] -= 1
    return counts


def total_episodes(root: Path) -> int | None:
    """Episodes in the dataset at ``root``, from ``meta/info.json``.

    ``None`` without the file, or when it is unreadable or its ``total_episodes`` is not a non-negative integer.
    """
    try:
        info = json.loads((root / "meta" / "info.json").read_bytes().decode("utf-8"))
    except (OSError, ValueError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    total = info.get("total_episodes") if isinstance(info, dict) else None
    # bool is an int in Python; a count of True episodes is not a count.
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        return None
    return total

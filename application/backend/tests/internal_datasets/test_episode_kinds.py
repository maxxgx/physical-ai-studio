"""Episode kind tags: how each episode was recorded, kept beside the dataset's metadata, counted for the data mix."""

import json
from pathlib import Path

import pytest
from tests.lerobot_datasets import record_dataset

from internal_datasets.episode_kinds import (
    EPISODE_KINDS_PATH,
    EpisodeKind,
    EpisodeKindsUnreadableError,
    count_buckets,
    read_episode_kinds,
    reindex_after_delete,
    tag_episode,
    write_episode_kinds,
)
from internal_datasets.lerobot.lerobot_dataset import InternalLeRobotDataset
from internal_datasets.mutations.delete_episode_mutation import DeleteEpisodesMutation

SIM_TELEOP = EpisodeKind(robot="sim", control="teleop")
REAL_TELEOP = EpisodeKind(robot="real", control="teleop")
SIM_MODEL = EpisodeKind(robot="sim", control="model")
REAL_MODEL = EpisodeKind(robot="real", control="model")


@pytest.mark.parametrize(
    ("kind", "bucket"),
    [
        (SIM_TELEOP, "sim_teleop"),
        (EpisodeKind(robot="sim", control="autopilot"), "sim_teleop"),
        (REAL_TELEOP, "real_teleop"),
        (SIM_MODEL, "model"),
        (REAL_MODEL, "model"),
        (EpisodeKind(robot="real", control=None), "unknown"),  # recorded with nothing driving the follower
        (EpisodeKind(robot=None, control="teleop"), "unknown"),
        (EpisodeKind(), "unknown"),
    ],
)
def test_each_kind_counts_in_one_bucket(kind: EpisodeKind, bucket: str) -> None:
    assert kind.bucket == bucket


def test_tags_round_trip_and_a_missing_file_has_none(tmp_path: Path) -> None:
    assert read_episode_kinds(tmp_path) == {}
    tag_episode(tmp_path, 3, REAL_TELEOP)
    tag_episode(tmp_path, 0, SIM_MODEL)
    assert read_episode_kinds(tmp_path) == {0: SIM_MODEL, 3: REAL_TELEOP}
    assert not list((tmp_path / "meta").glob("*.tmp"))  # the temporary file was swapped in


NOT_UTF8 = b"\xff\xfe{not tags"


@pytest.mark.parametrize("content", [NOT_UTF8, b"{not json", b'{"episodes": {"0": {"robot": "moon"}}}'])
def test_an_unreadable_file_is_an_error_and_is_never_replaced(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / EPISODE_KINDS_PATH).write_bytes(content)
    with pytest.raises(EpisodeKindsUnreadableError):
        read_episode_kinds(tmp_path)
    # Appending a tag would replace every tag it holds with one: refused, and the file is left as it was.
    with pytest.raises(EpisodeKindsUnreadableError):
        tag_episode(tmp_path, 3, SIM_TELEOP)
    assert (tmp_path / EPISODE_KINDS_PATH).read_bytes() == content


def test_a_failed_write_keeps_the_tags_there_were(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_episode_kinds(tmp_path, {0: SIM_TELEOP})
    before = (tmp_path / EPISODE_KINDS_PATH).read_bytes()

    def full_disk(*_args: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("internal_datasets.episode_kinds.os.replace", full_disk)
    with pytest.raises(OSError, match="No space"):
        tag_episode(tmp_path, 1, REAL_TELEOP)
    assert (tmp_path / EPISODE_KINDS_PATH).read_bytes() == before
    assert not list((tmp_path / "meta").glob("*.tmp"))


def test_deleting_episodes_renumbers_the_tags_as_lerobot_renumbers_the_episodes(tmp_path: Path) -> None:
    source, destination = tmp_path / "source", tmp_path / "destination"
    write_episode_kinds(source, {0: SIM_TELEOP, 1: REAL_TELEOP, 2: SIM_MODEL, 4: REAL_MODEL})
    reindex_after_delete(source, destination, deleted=[1, 3], total=5)
    # Kept 0, 2, 4 become 0, 1, 2; the untagged 3 was deleted, so every kept episode keeps its tag.
    assert read_episode_kinds(destination) == {0: SIM_TELEOP, 1: SIM_MODEL, 2: REAL_MODEL}


def _write_info(root: Path, total: int) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": total, "fps": 30}))


def test_the_data_mix_counts_tags_and_the_untagged_rest_as_unknown(tmp_path: Path) -> None:
    _write_info(tmp_path, 6)
    # Episodes 0 and 1 predate tagging; a stale tag past the last episode is not counted.
    write_episode_kinds(tmp_path, {2: SIM_TELEOP, 3: SIM_TELEOP, 4: REAL_TELEOP, 5: REAL_MODEL, 9: SIM_TELEOP})
    assert count_buckets(tmp_path) == {"sim_teleop": 2, "real_teleop": 1, "model": 1, "unknown": 2}


def test_a_dataset_with_nothing_recorded_has_no_data_mix(tmp_path: Path) -> None:
    assert count_buckets(tmp_path) is None


@pytest.mark.parametrize("total", [None, "12", -1, 2.5, True])
def test_an_info_json_without_a_valid_episode_count_has_no_data_mix(tmp_path: Path, total: object) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"total_episodes": total}))
    assert count_buckets(tmp_path) is None


def test_an_unreadable_info_json_or_tag_file_has_no_data_mix(tmp_path: Path) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_bytes(NOT_UTF8)
    assert count_buckets(tmp_path) is None
    _write_info(tmp_path, 2)
    (tmp_path / EPISODE_KINDS_PATH).write_bytes(NOT_UTF8)
    assert count_buckets(tmp_path) is None


def test_saving_tags_the_episode_and_deleting_keeps_the_tags_with_their_episodes(tmp_path: Path) -> None:
    """Through lerobot: tags written by ``save_episode`` follow their episodes through ``delete_episodes``."""
    root = record_dataset(tmp_path / "dataset", ["a", "b", "c", "d"], kinds=[SIM_TELEOP, REAL_TELEOP, None, REAL_MODEL])
    assert read_episode_kinds(root) == {0: SIM_TELEOP, 1: REAL_TELEOP, 3: REAL_MODEL}

    kept = InternalLeRobotDataset(root).delete_episodes([1], tmp_path / "kept")
    assert isinstance(kept, InternalLeRobotDataset)
    assert [episode.tasks for episode in kept.get_episode_infos()] == [["a"], ["c"], ["d"]]
    assert read_episode_kinds(tmp_path / "kept") == {0: SIM_TELEOP, 2: REAL_MODEL}
    assert count_buckets(tmp_path / "kept") == {"sim_teleop": 1, "real_teleop": 0, "model": 1, "unknown": 1}


def test_accept_saves_the_episode_once_when_the_tag_file_is_broken(tmp_path: Path) -> None:
    """Through lerobot: a broken tag file never fails a save, and is left as it was for recovery."""
    root = tmp_path / "dataset"

    def break_tags(episode_index: int) -> None:
        if episode_index == 1:
            (root / EPISODE_KINDS_PATH).write_bytes(NOT_UTF8)

    record_dataset(root, ["a", "b", "c"], kinds=[SIM_TELEOP, REAL_TELEOP, REAL_MODEL], before_save=break_tags)

    episodes = InternalLeRobotDataset(root).get_episode_infos()
    assert [episode.episode_index for episode in episodes] == [0, 1, 2]  # each saved, exactly once
    assert (root / EPISODE_KINDS_PATH).read_bytes() == NOT_UTF8
    assert count_buckets(root) is None


def test_a_delete_whose_tags_cannot_be_carried_over_changes_nothing(tmp_path: Path) -> None:
    root = record_dataset(tmp_path / "dataset", ["a", "b", "c"], kinds=[SIM_TELEOP, REAL_TELEOP, REAL_MODEL])
    (root / EPISODE_KINDS_PATH).write_bytes(NOT_UTF8)
    mutation = DeleteEpisodesMutation(InternalLeRobotDataset(root))

    with pytest.raises(EpisodeKindsUnreadableError):
        mutation.delete_episodes([1])

    assert len(InternalLeRobotDataset(root).get_episode_infos()) == 3  # the source was not replaced
    assert (root / EPISODE_KINDS_PATH).read_bytes() == NOT_UTF8
    assert not mutation.cache_dir.exists()  # and the rebuilt copy is gone


def test_a_delete_whose_tags_cannot_be_written_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = record_dataset(tmp_path / "dataset", ["a", "b", "c"], kinds=[SIM_TELEOP, REAL_TELEOP, REAL_MODEL])
    tags = (root / EPISODE_KINDS_PATH).read_bytes()

    def full_disk(*_args: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("internal_datasets.episode_kinds.write_episode_kinds", full_disk)
    mutation = DeleteEpisodesMutation(InternalLeRobotDataset(root))
    with pytest.raises(OSError, match="No space"):
        mutation.delete_episodes([1])

    assert len(InternalLeRobotDataset(root).get_episode_infos()) == 3
    assert (root / EPISODE_KINDS_PATH).read_bytes() == tags
    assert not mutation.cache_dir.exists()

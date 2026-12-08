"""Review r2 #14: one writer per evaluation recording, until its copy-back is done."""

from __future__ import annotations

from uuid import uuid4

import pytest

from exceptions import RuntimeSessionCommandError
from runtime_session import dataset as recordings
from schemas.dataset import DatasetOrigin
from tests.runtime_session.fixtures import make_environment

from .test_runner import _dataset


async def test_a_second_session_cannot_record_into_an_evaluation_recording(session, seeded, monkeypatch) -> None:
    await session.load_environment(make_environment())
    recording = _dataset(seeded).model_copy(
        update={"kind": "evaluation", "origin": DatasetOrigin(evaluation_id=uuid4())}
    )
    # Another session still has it open (recording, or copying its episodes back after its environment went).
    monkeypatch.setitem(recordings._OPEN, recording.id, ["another-session"])
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.load_dataset(recording)
    assert refused.value.error_code == "recording_in_use"
    assert session.state().dataset is None
    # Once that session has copied back, it is free.
    monkeypatch.setitem(recordings._OPEN, recording.id, [])
    await session.load_dataset(recording)
    assert session.state().dataset.dataset_id == recording.id


async def test_training_datasets_keep_their_old_rule(session, seeded, monkeypatch) -> None:
    await session.load_environment(make_environment())
    training = _dataset(seeded)
    monkeypatch.setitem(recordings._OPEN, training.id, ["another-session"])
    await session.load_dataset(training)  # unchanged for training data
    assert session.state().dataset.dataset_id == training.id

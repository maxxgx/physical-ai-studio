"""Review r3 #2: the ease-in (``grace_s``) starts at the first action that reaches the arm, never earlier: start-up
and a slow first inference must not use it up."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from runtime_session.controls import model as model_control
from runtime_session.controls.base import RevocableStore
from runtime_session.controls.model import ModelControl
from runtime_session.store import ACTION, STATE, Sample


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Store:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.writes: list[tuple[str, np.ndarray, float]] = []

    def read(self, key: str) -> Sample | None:
        assert key == STATE
        return Sample(value=np.zeros(6), names=tuple(f"j{i}.pos" for i in range(6)), timestamp=self.clock())

    def write(self, key: str, values, *, timestamp: float) -> None:
        self.writes.append((key, np.asarray(values), timestamp))


def _control(store: _Store, clock: _Clock, inference_s: float) -> ModelControl:
    """A model control on a fake store and a fake policy whose first inference takes ``inference_s``."""
    control = object.__new__(ModelControl)
    control.gate = RevocableStore(store)  # type: ignore[arg-type]
    control.store = control.gate  # type: ignore[assignment]
    control.hz = 15.0
    control.grace_s = 3.0
    control.step = 0
    control._events = None
    first = [True]

    def update(_observation, _frames, _step):
        if first[0]:
            clock.now += inference_s  # a cold first inference
            first[0] = False
        return np.full(6, 45.0)

    control.source = SimpleNamespace(update=update)  # type: ignore[assignment]
    return control


def test_a_slow_first_inference_still_eases_in_over_the_whole_grace(monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    store = _Store(clock)
    control = _control(store, clock, inference_s=4.0)
    control.on_start = lambda: None  # type: ignore[method-assign]
    started = clock()
    control.on_tick()  # 4 s of inference: the first 45 degree target is computed only now
    assert clock() - started == 4.0
    ((key, _values, due),) = store.writes
    assert key == ACTION
    assert due - clock() >= 3.0 - 1e-9  # due three seconds after it reached the arm, not 67 ms
    clock.now += 1.0
    control.on_tick()
    assert store.writes[-1][2] - clock() >= 2.0 - 1e-9  # the same ease, counted from the first delivery


def test_writes_held_back_by_a_shut_gate_never_start_the_ease(monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    store = _Store(clock)
    control = _control(store, clock, inference_s=0.0)
    control.gate.shut()
    for _ in range(30):  # 6 s of start-up with the gate shut
        control.on_tick()
        clock.now += 0.2
    assert store.writes == []
    control.gate.grant()
    control.on_tick()
    assert store.writes[0][2] - clock() >= 3.0 - 1e-9
    assert model_control.ACTION == ACTION

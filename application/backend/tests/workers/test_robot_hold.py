"""Review r2 #2: a hold is confirmed only by a gap-free window of fresh measurements near the target that, over
the whole window, moved less than the settle bound (so it bounds velocity too)."""

from __future__ import annotations

import numpy as np

from schemas.runtime_session import HoldRequest
from workers.robot_worker import HOLD_CONFIRM_S, _Hold

HZ = 100.0


def _hold(joints: int = 2) -> _Hold:
    hold = _Hold(HoldRequest(near=[3.0] * joints, settle=[0.2] * joints), HZ)
    hold.target = np.zeros(joints)
    hold.sent_at = 0.0
    return hold


def _feed(hold: _Hold, start: float, seconds: float, position) -> float:
    t = start
    while t < start + seconds:
        hold.observe(np.asarray(position(t), dtype=np.float64), t)
        t += 1 / HZ
    return t


def test_a_still_arm_confirms_after_the_window() -> None:
    hold = _hold()
    end = _feed(hold, 0.01, HOLD_CONFIRM_S - 0.05, lambda _t: [0.0, 0.0])
    assert hold.confirmed is None
    _feed(hold, end, 0.1, lambda _t: [0.0, 0.0])
    assert hold.confirmed is not None


def test_an_arm_still_moving_at_two_degrees_per_second_never_confirms() -> None:
    """0.02 degrees a sample passed the old per-sample check; over the window it is 1.2 degrees."""
    hold = _hold()
    _feed(hold, 0.01, 1.4, lambda t: [2.0 * t, 0.0])  # within 3 degrees of the target throughout
    assert hold.confirmed is None


def test_a_gap_in_feedback_restarts_the_window() -> None:
    hold = _hold()
    _feed(hold, 0.01, 0.4, lambda _t: [0.0, 0.0])
    _feed(hold, 5.37, 0.4, lambda _t: [0.0, 0.0])  # 4.97 s without a measurement, then 0.4 s: not enough
    assert hold.confirmed is None
    _feed(hold, 5.77, 0.3, lambda _t: [0.0, 0.0])
    assert hold.confirmed is not None


def test_a_repeated_or_old_sample_never_counts() -> None:
    hold = _hold()
    hold.sent_at = 10.0
    for _ in range(200):
        hold.observe(np.zeros(2), 9.0)  # stamped before the hold was sent
        hold.observe(np.zeros(2), 10.5)  # the same sample again and again
    assert hold.confirmed is None


def test_a_non_finite_or_far_reading_never_counts() -> None:
    hold = _hold()
    _feed(hold, 0.01, 1.0, lambda _t: [float("nan"), 0.0])
    assert hold.confirmed is None
    _feed(hold, 1.02, 1.0, lambda _t: [4.0, 0.0])  # settled, but 4 degrees from the held target
    assert hold.confirmed is None

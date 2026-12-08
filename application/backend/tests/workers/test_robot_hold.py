"""The hold receipt (review r2 #2, r3 #3): a request is answered only by a current, gap-free window of fresh
measurements near the target whose per-joint excursion (max - min) stays within the settle bound."""

from __future__ import annotations

import asyncio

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


async def test_a_still_arm_confirms_after_the_window() -> None:
    hold = _hold()
    asked = hold.ask(0.0)
    end = _feed(hold, 0.01, HOLD_CONFIRM_S - 0.05, lambda _t: [0.0, 0.0])
    assert not asked.done()
    _feed(hold, end, 0.1, lambda _t: [0.0, 0.0])
    assert asked.done()


async def test_an_arm_still_moving_at_two_degrees_per_second_never_confirms() -> None:
    """0.02 degrees a sample passed the old per-sample check; over the window it is 1.2 degrees."""
    hold = _hold()
    asked = hold.ask(0.0)
    _feed(hold, 0.01, 1.4, lambda t: [2.0 * t, 0.0])  # within 3 degrees of the target throughout
    assert not asked.done()


async def test_an_oscillation_wider_than_the_bound_never_confirms() -> None:
    """r3 #3: 0.38 degrees peak to peak around the first sample passed a distance-from-first check."""
    hold = _hold()
    asked = hold.ask(0.0)
    _feed(hold, 0.01, 2.0, lambda t: [0.19 * np.sin(2 * np.pi * 2.0 * t), 0.0])
    assert not asked.done()
    assert not hold.qualifies


async def test_a_new_request_never_gets_an_old_receipt() -> None:
    """r3 #3: after one confirmation, two seconds 12 degrees away; the next request must not be answered."""
    hold = _hold()
    first = hold.ask(0.0)
    end = _feed(hold, 0.01, 1.0, lambda _t: [0.0, 0.0])
    assert first.done()
    end = _feed(hold, end, 2.0, lambda _t: [12.0, 0.0])  # pushed off the held target
    second = hold.ask(end)
    end = _feed(hold, end, 1.0, lambda _t: [12.0, 0.0])
    assert not second.done()
    _feed(hold, end, 1.0, lambda _t: [0.0, 0.0])  # back, and still, on the target: a current window
    assert second.done()
    assert second.result() > first.result()


async def test_a_request_needs_a_full_window_after_it() -> None:
    """r4 (r3 #3): one new sample on top of older history is not proof for a new request, a departure above all."""
    hold = _hold()
    end = _feed(hold, 0.01, 1.0, lambda _t: [0.0, 0.0])
    assert hold.qualifies
    asked = hold.ask(end + 0.005)  # asked between two measurements: everything before it is history
    later = _feed(hold, end, 0.02, lambda _t: [0.0, 0.0])  # new samples, and the window still qualifies
    assert hold.qualifies and not asked.done()
    later = _feed(hold, later, HOLD_CONFIRM_S - 0.05, lambda _t: [0.0, 0.0])
    assert not asked.done()
    _feed(hold, later, 0.1, lambda _t: [0.0, 0.0])  # a whole window after the request
    assert asked.done()


async def test_a_gap_in_feedback_restarts_the_window() -> None:
    hold = _hold()
    asked = hold.ask(0.0)
    _feed(hold, 0.01, 0.4, lambda _t: [0.0, 0.0])
    _feed(hold, 5.37, 0.4, lambda _t: [0.0, 0.0])  # 4.97 s without a measurement, then 0.4 s: not enough
    assert not asked.done()
    _feed(hold, 5.77, 0.3, lambda _t: [0.0, 0.0])
    assert asked.done()


async def test_a_repeated_or_old_sample_never_counts() -> None:
    hold = _hold()
    hold.sent_at = 10.0
    asked = hold.ask(10.0)
    for _ in range(200):
        hold.observe(np.zeros(2), 9.0)  # stamped before the hold was sent
        hold.observe(np.zeros(2), 10.5)  # the same sample again and again
    assert not asked.done()


async def test_a_non_finite_or_far_reading_never_counts() -> None:
    hold = _hold()
    asked = hold.ask(0.0)
    _feed(hold, 0.01, 1.0, lambda _t: [float("nan"), 0.0])
    assert not asked.done()
    _feed(hold, 1.02, 1.0, lambda _t: [4.0, 0.0])  # settled, but 4 degrees from the held target
    assert not asked.done()
    await asyncio.sleep(0)

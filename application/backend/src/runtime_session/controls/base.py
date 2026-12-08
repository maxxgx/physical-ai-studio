"""What drives the follower: one control at a time, writing ``action``.

A control is a thread in the session's process, ticking at its own rate. It
borrows what the session owns (the store, the leader) and never connects or
disconnects anything, so switching controls is cheap and leaves every device
as it was. The robot worker follows whatever ``action`` holds, at its own rate.

Switching still leaves a gap, as the old control is joined before the next
starts. What changes while a control runs is
therefore a command the control serves on the session's bus itself, between
its ticks, rather than a new control.

See the "Controls" section of docs/feature_plans/runtime-inhousing-plan.md.
"""

from __future__ import annotations

import threading
import time
from abc import abstractmethod
from collections.abc import Callable
from contextlib import ExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from loguru import logger

from runtime_session.bus import command_key
from workers.base import ThreadWorker
from workers.rate import Rate

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable

    from pydantic import BaseModel

    from runtime_session.bus import Bus
    from runtime_session.store import Store
    from schemas.runtime_session import ControlConfig


type Commands = dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel | Awaitable[BaseModel]]]]
"""Client commands by name, each with its payload and its handler, as :meth:`Bus.serve` takes them."""

CHANGED = "evt/control"
"""Where a running control publishes its config after one of its commands changed it."""


class HeldBack(NamedTuple):
    """A write dropped while the gate was shut: what the control would command if granted."""

    values: Any
    observed_at: float | None
    """When what it is computed from was measured (monotonic): the leader's capture time for teleop."""
    written_at: float


class RevocableStore:
    """The store as one control sees it: its writes land only while it is granted and not revoked.

    A control's thread may outlive its stop (a model's inference can take longer than the join waits); a write it
    makes after that must never move the arm. ``revoke`` waits for a write in progress, so after it returns no
    write from this control lands. A control can also start shut (``shut``) and be granted later (``grant``), so
    nothing it does while it starts up reaches the arm. ``guard`` checks the first write once granted: refused,
    the gate is revoked and ``refused`` is set.

    A write may ease in (``ease_s``): the first one that is delivered (granted, past the guard) starts the ease, and
    no delivered write is due before it ends. Start-up and a slow first inference never use up the ease.
    """

    def __init__(self, store: Store) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._revoked = False
        self._granted = True
        self.guard: Callable[[Any, float | None], bool] | None = None
        """Checks the first write once granted, with when it was measured."""
        self._checked = False
        self.refused = threading.Event()
        self.held_back: HeldBack | None = None
        """The last write dropped while shut."""
        self.delivered_at: float | None = None
        """When the first write reached the store (monotonic): the start of the ease."""

    def revoke(self) -> None:
        with self._lock:
            self._revoked = True

    def shut(self) -> None:
        with self._lock:
            self._granted = False

    def grant(self) -> None:
        with self._lock:
            self._granted = True

    @property
    def revoked(self) -> bool:
        return self._revoked

    @property
    def checked(self) -> bool:
        """Whether the first write since the grant went through the guard."""
        return self._checked

    def write(
        self,
        key: str,
        values: Any,
        *,
        timestamp: float,
        observed_at: float | None = None,
        ease_s: float | None = None,
    ) -> None:
        with self._lock:
            if self._revoked or not self._granted:
                if self._revoked:
                    logger.warning("A stopped control wrote {!r} late; dropped", key)
                else:
                    self.held_back = HeldBack(values, observed_at, time.monotonic())
                return
            if self.guard is not None and not self._checked:
                passed = self.guard(values, observed_at)
                if not passed:
                    self._revoked = True
                    self.refused.set()
                self._checked = True  # after the verdict: whoever sees ``checked`` sees ``refused`` too
                if not passed:
                    logger.warning("A control's first {!r} was refused by its guard; the arm stays held", key)
                    return
            if ease_s is not None:
                if self.delivered_at is None:
                    self.delivered_at = time.monotonic()
                timestamp = max(timestamp, self.delivered_at + ease_s)
            self._store.write(key, values, timestamp=timestamp)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


class Control(ThreadWorker[None]):
    """Calls :meth:`on_start` once, then :meth:`on_tick` at ``hz`` until stopped.

    Both run on the control's thread. An exception in ``on_start`` fails the
    start (the session then holds); one in ``on_tick`` ends the control.
    """

    def __init__(self, store: Store, config: ControlConfig, *, name: str, hz: float, bus: Bus | None = None) -> None:
        super().__init__(name=name)
        self.gate = RevocableStore(store)
        self.store = cast("Store", self.gate)
        """Writes through ``gate``: none lands once the control is stopped."""
        self.hz = hz
        self.config = config
        """What was asked for, and changed since by its commands; the session reports it in its state."""
        self.bus = bus
        """Where :meth:`commands` are served; without one, nothing is."""

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[None]:
        self.on_start()
        try:
            with ExitStack() as served:
                if self.bus is not None:
                    for name, (model, handler) in self.commands().items():
                        # Served on this thread's loop, so a handler runs between ticks, never during one.
                        served.enter_context(self.bus.serve(command_key(name), model, handler))
                yield
        finally:
            self.on_stop()

    async def _stop_and_join(self) -> None:
        # Revoked first: whatever the thread does after this, it no longer commands the arm.
        self.gate.revoke()
        await super()._stop_and_join()

    async def run_loop(self, context: None) -> None:  # noqa: ARG002
        rate = Rate(self.hz, name=self.name)
        while not self.should_stop():
            self.on_tick()
            await rate.sleep()

    def on_start(self) -> None:
        """Capture what the control starts from, before its first tick. Does nothing by default."""

    def on_stop(self) -> None:
        """Release what :meth:`on_start` set up, on the control's thread. Does nothing by default."""

    def commands(self) -> Commands:
        """The client commands this control serves while it runs, by name, like the session's own. None by default."""
        return {}

    def changed(self, config: ControlConfig) -> None:
        """Take ``config`` as what this control now does, and tell the session so it reports it."""
        self.config = config
        if self.bus is not None:
            self.bus.publish(CHANGED, config)

    @abstractmethod
    def on_tick(self) -> None:
        """Decide and write ``action``."""

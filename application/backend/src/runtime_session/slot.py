"""One optional part of a session: empty, or holding what its context manager yielded.

A session loads and unloads its parts (environment, control, later dataset and
model) independently while it runs, so they cannot nest in one lifecycle. Each
part is an async context manager; a slot enters it on load and exits it on
unload, so every part is acquired and released the same way.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any

from exceptions import RuntimeSessionCommandError
from workers.base import WorkerExitUnconfirmedError

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager


class Slot[T]:
    """Loads and unloads are serialized: an unload waits for a load still acquiring its part (and then releases it),
    and nothing is installed once the slot is sealed (the session closed)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.value: T | None = None
        self._stack: AsyncExitStack | None = None
        self._transition = asyncio.Lock()
        """Held by a load while it acquires and by an unload while it releases."""
        self._closing: asyncio.Future[None] | None = None
        """A release in progress; cleared when it finishes, whoever waits for it."""
        self._sealed = False
        self.unconfirmed: list[Any] = []
        """Workers that were killed and are still alive: their exit is not verified."""

    @property
    def busy(self) -> bool:
        """Whether a part is loaded, being acquired, or being released."""
        return self._stack is not None or self._transition.locked() or self._closing is not None

    def seal(self) -> None:
        """No part is installed from now on: a load still acquiring releases what it got."""
        self._sealed = True

    def _refuse_if_sealed(self) -> None:
        if self._sealed:
            raise RuntimeSessionCommandError("The session is closing.", error_code="session_closed")

    async def _until_released(self) -> None:
        if (closing := self._closing) is not None:
            await asyncio.shield(closing)

    async def load(self, manager: AbstractAsyncContextManager[T]) -> T:
        """Enter ``manager`` and hold what it yields. If entering fails, the slot stays empty.

        Raises:
            RuntimeSessionCommandError: Something is loaded already, or the slot is sealed.
        """
        self._refuse_if_sealed()
        async with self._transition:
            await self._until_released()
            self._refuse_if_sealed()
            if self._stack is not None:
                raise RuntimeSessionCommandError(
                    f"An {self.name} is already loaded; unload it first.", error_code=f"{self.name}_already_loaded"
                )
            try:
                async with AsyncExitStack() as stack:
                    value = await stack.enter_async_context(manager)
                    if self._sealed:  # closed while it was acquired: released at once (this block exits it)
                        raise RuntimeSessionCommandError("The session is closing.", error_code="session_closed")
                    self._stack = stack.pop_all()
            except WorkerExitUnconfirmedError as error:
                self.unconfirmed.append(error.worker)
                raise
            self.value = value
            return value

    def adopt(self, stack: AsyncExitStack, value: T) -> None:
        """Hold ``value``, already entered by its owner on ``stack``; unloading closes ``stack``.

        For a part slow to enter (a model loading), entered without the session's lock and placed under it.

        Raises:
            RuntimeSessionCommandError: Something is loaded already, or the slot is sealed.
        """
        self._refuse_if_sealed()
        if self._stack is not None or self._transition.locked():
            raise RuntimeSessionCommandError(
                f"An {self.name} is already loaded; unload it first.", error_code=f"{self.name}_already_loaded"
            )
        self._stack, self.value = stack, value

    def detach(self) -> tuple[AsyncExitStack, T] | None:
        """Hand back ``(stack, value)`` without closing ``stack``, leaving the slot empty.

        Used to park a warm model worker in the session's LRU cache instead of terminating it.
        """
        if self._stack is None or self.value is None or self._transition.locked():
            return None
        stack, value = self._stack, self.value
        self._stack, self.value = None, None
        return stack, value

    async def unload(self) -> None:
        """Release what is loaded (or still being acquired), and return once it has exited. A no-op when empty.

        A release already in progress is waited for, never skipped. A cancelled waiter never leaves the slot
        thinking a release is in progress: the release clears itself when it ends.

        A worker that was killed and is still alive is kept in ``unconfirmed`` for the caller to wait on.
        """
        await self._until_released()
        async with self._transition:
            # Cleared before the release awaits, so no reader sees a value being released.
            stack, self._stack, self.value = self._stack, None, None
            if stack is None:
                return
            closing = asyncio.ensure_future(stack.aclose())
            self._closing = closing

            def released(done: asyncio.Future[None]) -> None:
                if self._closing is done:
                    self._closing = None

            closing.add_done_callback(released)
            try:
                await asyncio.shield(closing)
            except WorkerExitUnconfirmedError as error:
                self.unconfirmed.append(error.worker)

    def require(self, message: str) -> T:
        """The loaded value.

        Raises:
            RuntimeSessionCommandError: Nothing is loaded; ``message`` says what to do.
        """
        if self.value is None:
            raise RuntimeSessionCommandError(message, error_code=f"no_{self.name}")
        return self.value

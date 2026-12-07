from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def selector_loop_factory(*_args: Any, **_kwargs: Any) -> asyncio.AbstractEventLoop:
    """Create a psycopg-compatible event loop for uvicorn's ``--loop``.

    psycopg's async mode does not support the default ProactorEventLoop on
    Windows. For a custom ``--loop`` import, uvicorn calls this factory and
    uses its return value directly as the event loop, so it must return an
    instance rather than a loop class.
    """
    return asyncio.SelectorEventLoop()


def configure_windows_event_loop() -> None:
    if sys.platform != "win32":
        return
    policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy is not None:
        asyncio.set_event_loop_policy(policy())


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    configure_windows_event_loop()
    return asyncio.run(coro)

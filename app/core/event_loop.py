from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def selector_loop_factory(
    use_subprocess: bool = False,
) -> type[asyncio.AbstractEventLoop]:
    """Return a psycopg-compatible event loop class for uvicorn.

    psycopg's async mode does not support the default ProactorEventLoop on
    Windows. Uvicorn 0.54+ accepts a loop factory via ``--loop``.
    """
    return asyncio.SelectorEventLoop


def configure_windows_event_loop() -> None:
    if sys.platform != "win32":
        return
    policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy is not None:
        asyncio.set_event_loop_policy(policy())


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    configure_windows_event_loop()
    return asyncio.run(coro)

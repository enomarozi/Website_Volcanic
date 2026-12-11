"""Execution timing for simulation services."""

import os
import logging
from functools import wraps
from time import perf_counter
from contextlib import contextmanager
from inspect import iscoroutinefunction

logger = logging.getLogger("uvicorn.error")

ENABLED = os.environ.get(
    "VOLCANIC_EXECUTION_TIME", "1"
) == "1"


@contextmanager
def execution_stage(label):

    if not ENABLED:
        yield
        return

    started = perf_counter()

    try:
        yield

    except BaseException:
        logger.warning(
            "[TIME] %-22s : %10.4f s | FAILED",
            label,
            perf_counter() - started
        )
        raise

    else:
        logger.info(
            "[TIME] %-22s : %10.4f s",
            label,
            perf_counter() - started
        )


def execution_timer(label):

    def decorate(function):

        if iscoroutinefunction(function):

            @wraps(function)
            async def async_wrapper(*args, **kwargs):

                with execution_stage(label):
                    return await function(*args, **kwargs)

            return async_wrapper

        @wraps(function)
        def wrapper(*args, **kwargs):

            with execution_stage(label):
                return function(*args, **kwargs)

        return wrapper

    return decorate


def timed_call(label, function, *args, **kwargs):

    with execution_stage(label):
        return function(*args, **kwargs)


def execution_info(message, *args):

    if ENABLED:
        logger.info(message, *args)

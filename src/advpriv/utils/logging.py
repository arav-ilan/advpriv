"""
advpriv.utils.logging
======================

Centralised logging configuration.

A single :func:`get_logger` helper is used throughout the package so that
log formatting, level, and (optionally) file output are consistent across
every module and script.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

_CONFIGURED = False
_DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> None:
    """Configure the root logger exactly once.

    Parameters
    ----------
    level:
        The minimum log level to emit.
    log_file:
        Optional path; when supplied, logs are mirrored to this file in
        addition to ``stderr``.
    """

    global _CONFIGURED
    if _CONFIGURED:
        return

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    formatter = logging.Formatter(_DEFAULT_FORMAT, datefmt=_DATE_FORMAT)
    for handler in handlers:
        handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Replace any pre-existing handlers to avoid duplicate lines.
    root.handlers = handlers
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, configuring logging on first use."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)


__all__ = ["configure_logging", "get_logger"]

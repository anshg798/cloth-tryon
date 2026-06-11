"""
utils/logger.py
───────────────
Centralised logging setup for the service.
Call setup_logging() once at startup (already called in main.py via basicConfig,
but this module lets individual components get a consistent named logger).
"""

import logging
import sys
from typing import Optional


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """
    Return a named logger. If level is None, inherits the root level
    (set by setup_logging or basicConfig in main.py).
    """
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger


def setup_logging(level: str = "INFO") -> None:
    """
    Configure root logger with a human-readable format.
    Call this once at application startup if not using main.py's basicConfig.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()
    root.addHandler(handler)

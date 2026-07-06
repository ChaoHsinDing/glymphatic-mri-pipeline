"""Logging utilities for glym."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


_logger: Optional[logging.Logger] = None


def setup_logger(
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    name: str = "glym"
) -> logging.Logger:
    """Set up the glym logger with file and console handlers.

    Args:
        log_dir: Directory to write log files. If None, only console output.
        level: Logging level.
        name: Logger name.

    Returns:
        Configured logger instance.
    """
    global _logger

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        log_file = log_dir / f"glym_{timestamp}.log"

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"Log file: {log_file}")

    _logger = logger
    return logger


def get_logger() -> logging.Logger:
    """Get the glym logger, creating a default one if needed."""
    global _logger
    if _logger is None:
        _logger = setup_logger()
    return _logger

"""Logger for the cleaning pipeline (same style as the understanding logs).

Every message goes to the terminal and to logs/cleaning.log.
    2026-11-29 12:31:25 | INFO | Rows before         : 1,465
"""

import logging
import sys
from pathlib import Path

KEY_WIDTH = 20
LOGGER_NAME = "cleaning"


def get_logger(log_file: Path) -> logging.Logger:
    """Create (once) the cleaning logger writing to log_file and the terminal."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)

    # Windows terminals may not use UTF-8 by default (₹ and × would break)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def kv(logger: logging.Logger, key: str, value) -> None:
    """Log an aligned 'Key : value' line."""
    logger.info(f"{key:<{KEY_WIDTH}}: {value}")


def blank_line(logger: logging.Logger) -> None:
    """Write an empty line (no timestamp) to separate steps."""
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler):  # file + terminal
            handler.stream.write("\n")
            handler.flush()

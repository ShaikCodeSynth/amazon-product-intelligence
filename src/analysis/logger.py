"""Logger for the analysis pipeline (same style as the other stages).

Every message goes to the terminal and to logs/analysis.log.
"""

import logging
import sys
from pathlib import Path

KEY_WIDTH = 20
LOGGER_NAME = "analysis"


def get_logger(log_file: Path) -> logging.Logger:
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

    if hasattr(sys.stderr, "reconfigure"):          # ₹ and × on Windows terminals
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
        if isinstance(handler, logging.StreamHandler):
            handler.stream.write("\n")
            handler.flush()

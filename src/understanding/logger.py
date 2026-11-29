"""Shared logger for the data understanding scripts.

Every message goes to two places:
  1. the terminal
  2. logs/understanding.log  (one file for all understanding scripts;
     new runs are added at the end of the file)

Use kv(log, "Key", value) for aligned "Key : value" lines.
"""

import logging
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_DIR / "logs"
LOG_FILE = LOG_DIR / "understanding.log"

KEY_WIDTH = 20


def get_logger(script_file: str) -> logging.Logger:
    """Create a logger named after the script, e.g. '01_load_data'."""
    name = Path(script_file).stem
    LOG_DIR.mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:  # already set up
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)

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

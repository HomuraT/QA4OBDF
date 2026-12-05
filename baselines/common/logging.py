from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def configure_run_logging(output_dir: Path, *, level: str = "INFO") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    logger.remove()
    logger.add(sys.stderr, level=level)
    logger.add(log_path, level=level, encoding="utf-8")
    return log_path

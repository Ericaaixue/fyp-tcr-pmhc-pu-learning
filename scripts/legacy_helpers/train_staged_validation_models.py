"""CLI wrapper for staged validation and best-stage selection."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def log_startup(message: str) -> None:
    """Emit a timestamped startup message for the entry script."""
    timestamp = datetime.now().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def main() -> None:
    """Delegate execution to the staged validation module."""
    log_startup("program start: train_staged_validation_models.py")
    from rn_screener.staged_validation import main as staged_main

    staged_main(program_start_logged=True)


if __name__ == "__main__":
    main()

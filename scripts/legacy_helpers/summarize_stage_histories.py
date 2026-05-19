"""CLI wrapper for stage-history aggregation and overfitting summaries."""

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
    """Delegate execution to the stage-history summary module."""
    log_startup("program start: summarize_stage_histories.py")
    from rn_screener.stage_history_summary import main as summary_main

    summary_main()


if __name__ == "__main__":
    main()

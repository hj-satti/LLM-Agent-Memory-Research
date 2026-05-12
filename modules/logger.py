import json
import os
from datetime import datetime


class Logger:
    """Writes raw per-run JSON logs and per-condition summary JSON logs."""

    def __init__(self, raw_dir: str = "logs/raw", summary_dir: str = "logs/summaries"):
        self.raw_dir = raw_dir
        self.summary_dir = summary_dir
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(summary_dir, exist_ok=True)

    def write_raw(self, condition_id: str, run_idx: int, result: dict) -> None:
        filepath = os.path.join(self.raw_dir, f"{condition_id}_run_{run_idx:03d}.json")
        with open(filepath, "w") as f:
            json.dump(result, f, indent=2)

    def write_summary(self, condition_id: str, summary: dict) -> None:
        filepath = os.path.join(self.summary_dir, f"{condition_id}_summary.json")
        with open(filepath, "w") as f:
            json.dump(summary, f, indent=2)

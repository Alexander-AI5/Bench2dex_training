"""Export only this A100 run's monitor fields to the read-only dashboard relay."""
import json
from pathlib import Path

from server import entries, snapshot

folder = Path(__file__).resolve().parent / "runs"
cfg = next(run for run in entries(folder) if run["id"] == "task26-a100-n17")
cfg.pop("snapshot_file")
report = snapshot(cfg)
report["evaluation"]["status"] = "unreported"
report["stage"] = "complete" if report["training"]["status"] == "completed" else "training"
print(json.dumps(report, separators=(",", ":"), allow_nan=False))

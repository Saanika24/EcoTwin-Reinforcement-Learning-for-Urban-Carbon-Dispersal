"""Save run configs, seeds, timing, and summary metrics for EcoTwin runs."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results" / "experiments"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def hash_config(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Need at least one value to summarize.")

    nums = [float(v) for v in values]
    if any(v != v or abs(v) == float("inf") for v in nums):
        raise ValueError("Values must be finite numbers.")

    low = min(nums)
    high = max(nums)
    return {
        "count": len(nums),
        "mean": sum(nums) / len(nums),
        "min": low,
        "max": high,
        "range": high - low,
    }


class ExperimentTracker:
    def __init__(self, name: str, config: dict[str, Any], seed: int):
        self.name = name
        self.config = config
        self.seed = seed
        self.config_hash = hash_config(config)
        self.metrics: dict[str, Any] = {}
        self._started_at: float | None = None
        self.elapsed_sec: float | None = None

    def start(self) -> None:
        seed_everything(self.seed)
        self._started_at = time.perf_counter()

    def stop(self) -> float:
        if self._started_at is None:
            raise RuntimeError("Tracker was not started.")
        self.elapsed_sec = time.perf_counter() - self._started_at
        return self.elapsed_sec

    def log_metric(self, key: str, value: Any) -> None:
        if not key.strip():
            raise ValueError("Metric name cannot be blank.")
        self.metrics[key] = value

    def log_series(self, key: str, values: list[float]) -> None:
        self.metrics[key] = summarize_values(values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.name,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "config": self.config,
            "metrics": self.metrics,
            "elapsed_sec": self.elapsed_sec,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "env": {
                "python": platform.python_version(),
                "os": platform.system(),
            },
        }

    def save(self, out_dir: Path = RESULTS_DIR) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{self.name}_{stamp}_seed{self.seed}.json"
        path.write_text(
            json.dumps(self.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        return path


if __name__ == "__main__":
    # Quick smoke test with placeholder numbers; swap in real simulator output.
    cfg = {
        "grid_size": 10,
        "steps": 50,
        "mitigation": 0.3,
        "scenario": "normal",
    }

    run = ExperimentTracker("ecotwin_sim", cfg, seed=42)
    run.start()

    sample_co2 = [12.5, 11.8, 10.9, 10.2, 9.7]
    run.log_series("carbon_concentration", sample_co2)
    run.log_metric("scenario", cfg["scenario"])
    run.log_metric("mitigation", cfg["mitigation"])

    run.stop()
    out_file = run.save()

    print(f"Saved {out_file} (hash={run.config_hash})")
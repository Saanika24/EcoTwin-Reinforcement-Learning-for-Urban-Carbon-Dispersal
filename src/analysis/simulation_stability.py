import csv
import math
from pathlib import Path
from statistics import mean, median, stdev

ROOT_DIR = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT_DIR / "results" / "csv"

COLUMNS = [
    "strategy",
    "runs",
    "mean",
    "median",
    "min",
    "max",
    "std_dev",
    "cv_percent",
    "stability",
]


def _check_series(values: list[float]) -> list[float]:
    if len(values) < 2:
        raise ValueError("Need at least two runs to measure stability.")
    for v in values:
        # Exclude bool since isinstance(True, int) is True in Python.
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError("Measurements must be numeric.")
        if not math.isfinite(v):
            raise ValueError("Measurements must be finite.")
    return [float(v) for v in values]


def _stability_label(cv: float | None) -> str:
    if cv is None:
        return "Undefined"
    if cv < 10:
        return "High"
    if cv < 25:
        return "Moderate"
    return "Low"


def analyze_series(values: list[float]) -> dict[str, float | int | str | None]:
    series = _check_series(values)
    avg = mean(series)
    spread = stdev(series)
    cv = None if avg == 0 else (spread / abs(avg)) * 100

    return {
        "runs": len(series),
        "mean": round(avg, 4),
        "median": round(median(series), 4),
        "min": round(min(series), 4),
        "max": round(max(series), 4),
        "std_dev": round(spread, 4),
        "cv_percent": None if cv is None else round(cv, 4),
        "stability": _stability_label(cv),
    }


def compare_strategies(
    results: dict[str, list[float]],
) -> dict[str, dict[str, float | int | str | None]]:
    if not results:
        raise ValueError("Strategy results dictionary is empty.")
    return {name: analyze_series(runs) for name, runs in results.items()}


def write_report(
    comparison: dict[str, dict[str, float | int | str | None]],
    out_dir: Path = CSV_DIR,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "simulation_stability_report.csv"

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for strategy, metrics in comparison.items():
            writer.writerow({"strategy": strategy, **metrics})

    return out_path


if __name__ == "__main__":
    # Placeholder runs for local checks; swap in real EcoTwin outputs.
    sample_runs = {
        "Baseline": [12.5, 12.8, 12.3, 12.6, 12.9, 12.4, 12.7, 12.5, 12.6, 12.8],
        "Heuristic": [9.5, 9.7, 9.4, 9.6, 9.8, 9.5, 9.6, 9.7, 9.4, 9.5],
    }

    summary = compare_strategies(sample_runs)
    for strategy, metrics in summary.items():
        print(f"\n{strategy}:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    report_path = write_report(summary)
    print(f"\nWrote {report_path}")
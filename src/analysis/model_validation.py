
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Locate the project root and simulation module
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

from urban_simulation import UrbanCarbonSimulator


RANDOM_SEEDS = range(1, 21)
MITIGATION_ACTIONS = [0, 1, 2, 3]
STEPS_PER_TEST = 50


def validate_simulation(seed, action):
    """Validate one simulation run."""

    checks = {
        "valid_initial_grid": False,
        "valid_grid_after_steps": False,
        "finite_values": False,
        "valid_grid_dimensions": False,
        "simulation_completed": False
    }

    error_message = ""

    try:
        simulator = UrbanCarbonSimulator(seed=seed)
        simulator.reset()

        initial_grid = np.asarray(simulator.concentration)

        checks["valid_initial_grid"] = initial_grid.size > 0
        checks["valid_grid_dimensions"] = initial_grid.ndim == 2
        checks["finite_values"] = bool(
            np.isfinite(initial_grid).all()
        )

        if not checks["valid_initial_grid"]:
            raise ValueError("Initial concentration grid is empty")

        if not checks["valid_grid_dimensions"]:
            raise ValueError("Concentration grid is not two-dimensional")

        if not checks["finite_values"]:
            raise ValueError("Initial grid contains invalid values")

        for _ in range(STEPS_PER_TEST):
            simulator.step(action)

            current_grid = np.asarray(simulator.concentration)

            if current_grid.shape != initial_grid.shape:
                raise ValueError("Grid dimensions changed during simulation")

            if not np.isfinite(current_grid).all():
                raise ValueError("Grid contains NaN or infinite values")

        checks["valid_grid_after_steps"] = True
        checks["simulation_completed"] = True

    except Exception as error:
        error_message = str(error)

    passed_checks = sum(checks.values())
    total_checks = len(checks)

    return {
        "seed": seed,
        "mitigation_action": action,
        **checks,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "validation_status": (
            "PASS" if passed_checks == total_checks else "FAIL"
        ),
        "error_message": error_message
    }


def main():
    results = []

    total_tests = len(RANDOM_SEEDS) * len(MITIGATION_ACTIONS)
    completed = 0

    print("Starting Urban Simulation Model Validation...")

    for seed in RANDOM_SEEDS:
        for action in MITIGATION_ACTIONS:

            result = validate_simulation(seed, action)
            results.append(result)

            completed += 1

            print(
                f"Test {completed}/{total_tests}: "
                f"Seed={seed}, Action={action}, "
                f"Status={result['validation_status']}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        PROJECT_ROOT / "results" / "csv" /
        "model_validation_results.csv",
        index=False
    )

    summary = results_df.groupby(
        "validation_status"
    ).size().reset_index(name="number_of_tests")

    summary.to_csv(
        PROJECT_ROOT / "results" / "csv" /
        "model_validation_summary.csv",
        index=False
    )

    total_passed = (
        results_df["validation_status"] == "PASS"
    ).sum()

    total_failed = (
        results_df["validation_status"] == "FAIL"
    ).sum()

    print("\nMODEL VALIDATION SUMMARY")
    print(f"Total tests: {total_tests}")
    print(f"Passed: {total_passed}")
    print(f"Failed: {total_failed}")

    if total_failed:
        print("\nFailed test details:")
        print(
            results_df.loc[
                results_df["validation_status"] == "FAIL",
                ["seed", "mitigation_action", "error_message"]
            ].to_string(index=False)
        )

    print("\nValidation completed.")


if __name__ == "__main__":
    main()

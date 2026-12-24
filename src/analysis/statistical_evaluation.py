
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

from urban_simulation import UrbanCarbonSimulator

# Experiment configuration
NUMBER_OF_SEEDS = 30
SIMULATION_STEPS = 100
BOOTSTRAP_SAMPLES = 5000


def choose_heuristic_action(concentration):
    """Choose mitigation based on average grid concentration."""

    average = float(np.mean(concentration))

    if average > 15:
        return 3
    elif average > 10:
        return 2
    elif average > 5:
        return 1
    return 0


def run_experiment(seed, strategy):
    """
    Run one simulation with a fixed seed.

    Baseline uses no mitigation.
    Heuristic selects mitigation based on concentration.
    """

    simulator = UrbanCarbonSimulator(seed=seed)
    simulator.reset()

    concentration_history = []

    for _ in range(SIMULATION_STEPS):

        if strategy == "baseline":
            action = 0
        elif strategy == "heuristic":
            action = choose_heuristic_action(
                simulator.concentration
            )
        else:
            raise ValueError("Strategy must be baseline or heuristic")

        simulator.step(action)

        concentration_history.append(
            float(np.mean(simulator.concentration))
        )

    return {
        "average_concentration": float(
            np.mean(concentration_history)
        ),
        "peak_concentration": float(
            np.max(concentration_history)
        ),
        "final_concentration": float(
            concentration_history[-1]
        )
    }


def bootstrap_confidence_interval(values, samples=BOOTSTRAP_SAMPLES):
    """
    Estimate a 95% confidence interval for the mean
    using bootstrap resampling.
    """

    values = np.asarray(values, dtype=float)

    rng = np.random.default_rng(42)

    bootstrap_means = []

    for _ in range(samples):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )
        bootstrap_means.append(np.mean(sample))

    lower = np.percentile(bootstrap_means, 2.5)
    upper = np.percentile(bootstrap_means, 97.5)

    return float(lower), float(upper)


def run_paired_experiments():
    """
    Compare baseline and heuristic using the same
    random seed for each pair of experiments.
    """

    records = []

    print("Starting paired statistical evaluation...")

    for seed in range(1, NUMBER_OF_SEEDS + 1):

        baseline = run_experiment(seed, "baseline")
        heuristic = run_experiment(seed, "heuristic")

        reduction = (
            baseline["average_concentration"]
            - heuristic["average_concentration"]
        )

        if baseline["average_concentration"] != 0:
            reduction_percentage = (
                reduction / baseline["average_concentration"]
            ) * 100
        else:
            reduction_percentage = np.nan

        records.append({
            "seed": seed,

            "baseline_average":
                baseline["average_concentration"],

            "heuristic_average":
                heuristic["average_concentration"],

            "baseline_peak":
                baseline["peak_concentration"],

            "heuristic_peak":
                heuristic["peak_concentration"],

            "baseline_final":
                baseline["final_concentration"],

            "heuristic_final":
                heuristic["final_concentration"],

            "concentration_reduction":
                reduction,

            "reduction_percentage":
                reduction_percentage
        })

        print(
            f"Completed paired experiment "
            f"{seed}/{NUMBER_OF_SEEDS}"
        )

    return pd.DataFrame(records)


def create_statistical_summary(results):

    metrics = {
        "Baseline average concentration":
            results["baseline_average"],

        "Heuristic average concentration":
            results["heuristic_average"],

        "Baseline peak concentration":
            results["baseline_peak"],

        "Heuristic peak concentration":
            results["heuristic_peak"],

        "Baseline final concentration":
            results["baseline_final"],

        "Heuristic final concentration":
            results["heuristic_final"],

        "Paired average concentration reduction":
            results["concentration_reduction"],

        "Paired reduction percentage":
            results["reduction_percentage"]
    }

    summary_records = []

    for metric_name, values in metrics.items():

        values = values.dropna().to_numpy(dtype=float)

        mean_value = float(np.mean(values))
        std_value = float(np.std(values, ddof=1))

        ci_lower, ci_upper = bootstrap_confidence_interval(values)

        summary_records.append({
            "metric": metric_name,
            "mean": mean_value,
            "standard_deviation": std_value,
            "confidence_interval_lower": ci_lower,
            "confidence_interval_upper": ci_upper
        })

    return pd.DataFrame(summary_records)


def plot_strategy_comparison(results):

    labels = ["Baseline", "Heuristic"]

    means = [
        results["baseline_average"].mean(),
        results["heuristic_average"].mean()
    ]

    standard_deviations = [
        results["baseline_average"].std(),
        results["heuristic_average"].std()
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        means,
        yerr=standard_deviations,
        capsize=6
    )

    plt.ylabel("Average Carbon Concentration")
    plt.title("Baseline vs Heuristic: Repeated Experiment Results")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "statistical_strategy_comparison.png",
        dpi=300
    )

    plt.close()


def plot_reduction_distribution(results):

    values = results["reduction_percentage"].dropna()

    plt.figure(figsize=(8, 5))

    plt.hist(values, bins=10, edgecolor="black")

    plt.axvline(
        values.mean(),
        linestyle="--",
        label=f"Mean reduction: {values.mean():.2f}%"
    )

    plt.xlabel("Average Concentration Reduction (%)")
    plt.ylabel("Number of Experiments")
    plt.title("Distribution of Mitigation Improvement")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "statistical_reduction_distribution.png",
        dpi=300
    )

    plt.close()


def main():

    results = run_paired_experiments()

    summary = create_statistical_summary(results)

    results.to_csv(
        "statistical_evaluation_results.csv",
        index=False
    )

    summary.to_csv(
        "statistical_evaluation_summary.csv",
        index=False
    )

    plot_strategy_comparison(results)
    plot_reduction_distribution(results)

    print("\nSTATISTICAL EVALUATION SUMMARY")
    print(summary.to_string(index=False))

    print("\nInterpretation:")

    mean_reduction = results["reduction_percentage"].mean()

    print(
        f"Mean concentration reduction: "
        f"{mean_reduction:.2f}%"
    )

    positive_runs = (
        results["concentration_reduction"] > 0
    ).sum()

    print(
        f"Heuristic improved over baseline in "
        f"{positive_runs}/{NUMBER_OF_SEEDS} paired runs."
    )

    print("\nGenerated files:")
    print("- statistical_evaluation_results.csv")
    print("- statistical_evaluation_summary.csv")
    print("- statistical_strategy_comparison.png")
    print("- statistical_reduction_distribution.png")


if __name__ == "__main__":
    main()
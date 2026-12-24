
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from urban_simulation import UrbanCarbonSimulator


# Experiment settings
SEEDS = range(1, 31)
MITIGATION_ACTIONS = [0, 1, 2, 3]
STEPS_PER_RUN = 100


def run_experiment(seed, action):
    """
    Run the urban carbon simulation using one fixed
    mitigation action and one random seed.
    """

    simulator = UrbanCarbonSimulator(seed=seed)
    simulator.reset()

    concentration_history = []

    for step in range(STEPS_PER_RUN):
        simulator.step(action)

        # Record the average grid concentration after each step
        average_concentration = np.mean(simulator.concentration)
        concentration_history.append(average_concentration)

    return {
        "seed": seed,
        "mitigation_action": action,
        "mitigation_level": simulator.mitigation_levels[action],
        "average_concentration": np.mean(concentration_history),
        "peak_average_concentration": np.max(concentration_history),
        "final_concentration": concentration_history[-1]
    }


def run_all_experiments():
    results = []

    total_runs = len(SEEDS) * len(MITIGATION_ACTIONS)
    completed = 0

    print("Starting mitigation sensitivity analysis...")

    for action in MITIGATION_ACTIONS:
        for seed in SEEDS:
            result = run_experiment(seed, action)
            results.append(result)

            completed += 1
            print(f"Completed {completed}/{total_runs} runs")

    return pd.DataFrame(results)


def calculate_summary(results):
    """
    Calculate mean and standard deviation for each
    mitigation action across all simulation seeds.
    """

    summary = results.groupby(
        ["mitigation_action", "mitigation_level"]
    ).agg(
        mean_average_concentration=("average_concentration", "mean"),
        std_average_concentration=("average_concentration", "std"),
        mean_peak_concentration=("peak_average_concentration", "mean"),
        mean_final_concentration=("final_concentration", "mean")
    ).reset_index()

    return summary


def calculate_reduction(summary):
    """
    Calculate percentage reduction relative to
    the no-mitigation baseline.
    """

    baseline = summary.loc[
        summary["mitigation_action"] == 0,
        "mean_average_concentration"
    ].iloc[0]

    summary["reduction_percentage"] = (
        (baseline - summary["mean_average_concentration"])
        / baseline
    ) * 100

    return summary


def plot_mitigation_results(summary):
    plt.figure(figsize=(9, 5))

    plt.errorbar(
        summary["mitigation_level"] * 100,
        summary["mean_average_concentration"],
        yerr=summary["std_average_concentration"],
        marker="o",
        capsize=5
    )

    plt.xlabel("Mitigation Level (%)")
    plt.ylabel("Mean Average Carbon Concentration")
    plt.title("Effect of Mitigation Levels on Carbon Concentration")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mitigation_sensitivity.png", dpi=300)
    plt.close()


def plot_reduction_results(summary):
    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["mitigation_level"] * 100,
        summary["reduction_percentage"],
        width=8
    )

    plt.xlabel("Mitigation Level (%)")
    plt.ylabel("Concentration Reduction (%)")
    plt.title("Carbon Concentration Reduction by Mitigation Level")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("mitigation_reduction.png", dpi=300)
    plt.close()


def main():
    results = run_all_experiments()

    summary = calculate_summary(results)
    summary = calculate_reduction(summary)

    results.to_csv(
        "mitigation_detailed_results.csv",
        index=False
    )

    summary.to_csv(
        "mitigation_summary.csv",
        index=False
    )

    plot_mitigation_results(summary)
    plot_reduction_results(summary)

    print("\nMITIGATION SENSITIVITY RESULTS")
    print(summary.to_string(index=False))

    best_result = summary.loc[
        summary["mean_average_concentration"].idxmin()
    ]

    print("\nBest-performing mitigation level:")
    print(f"Mitigation: {best_result['mitigation_level'] * 100:.0f}%")
    print(
        "Mean concentration: "
        f"{best_result['mean_average_concentration']:.3f}"
    )
    print(
        "Reduction from baseline: "
        f"{best_result['reduction_percentage']:.2f}%"
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()

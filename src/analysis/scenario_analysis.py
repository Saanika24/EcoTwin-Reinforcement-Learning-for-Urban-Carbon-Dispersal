
"""
EcoTwin: Reinforcement Learning for Urban Carbon Dispersal
Module: Multi-Scenario Analysis and Robustness Testing

Developer contribution:
1. Multi-scenario urban simulation
2. Traffic and industrial emission variation
3. Wind condition analysis
4. Baseline and intervention comparison
5. Carbon reduction evaluation
6. Scenario-wise visualization and reporting

Note:
This implementation uses synthetic data and a heuristic
intervention policy for demonstration purposes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from urban_simulation import UrbanCarbonSimulator


# ---------------------------------------------------------
# 1. DEFINE URBAN ENVIRONMENTAL SCENARIOS
# ---------------------------------------------------------

SCENARIOS = {
    "Normal Conditions": {
        "traffic_factor": 1.0,
        "industry_factor": 1.0,
        "wind_speed": 0.5,
        "wind_direction": "east"
    },

    "Heavy Traffic": {
        "traffic_factor": 1.8,
        "industry_factor": 1.0,
        "wind_speed": 0.5,
        "wind_direction": "east"
    },

    "High Industrial Emissions": {
        "traffic_factor": 1.0,
        "industry_factor": 1.8,
        "wind_speed": 0.5,
        "wind_direction": "west"
    },

    "Low Wind Conditions": {
        "traffic_factor": 1.0,
        "industry_factor": 1.0,
        "wind_speed": 0.2,
        "wind_direction": "north"
    },

    "High Wind Conditions": {
        "traffic_factor": 1.0,
        "industry_factor": 1.0,
        "wind_speed": 1.0,
        "wind_direction": "south"
    }
}


# ---------------------------------------------------------
# 2. CONFIGURE URBAN ENVIRONMENT
# ---------------------------------------------------------

def configure_environment(simulator, scenario):
    """
    Configure traffic, industrial emissions and wind
    conditions according to the selected scenario.
    """

    simulator.reset()

    simulator.traffic *= scenario["traffic_factor"]

    simulator.industrial *= scenario["industry_factor"]

    simulator.wind_speed = scenario["wind_speed"]

    simulator.wind_direction = scenario["wind_direction"]

    return simulator


# ---------------------------------------------------------
# 3. DEFINE SIMULATION POLICIES
# ---------------------------------------------------------

def baseline_policy(state):
    """
    Baseline strategy:
    No carbon mitigation is applied.
    """

    return 0


def intervention_policy(state):
    """
    Demonstration intervention strategy.

    Higher simulated carbon concentration results
    in a higher mitigation action.

    This is a heuristic policy, not a trained RL agent.
    """

    average_co2 = state[0]

    if average_co2 > 15:
        return 3

    elif average_co2 > 10:
        return 2

    elif average_co2 > 5:
        return 1

    return 0


# ---------------------------------------------------------
# 4. RUN INDIVIDUAL SCENARIO SIMULATION
# ---------------------------------------------------------

def simulate_scenario(
    scenario_name,
    scenario,
    policy,
    seed=42
):
    """
    Run a 100-step urban simulation under
    a particular environmental scenario.
    """

    simulator = UrbanCarbonSimulator(
        grid_size=10,
        seed=seed
    )

    configure_environment(
        simulator,
        scenario
    )

    results = []

    for step in range(100):

        state = simulator.get_state()

        action = policy(state)

        _, info = simulator.step(action)

        results.append({
            "scenario": scenario_name,
            "time_step": step + 1,
            "average_co2": info["average_co2"],
            "maximum_co2": info["maximum_co2"],
            "mitigation": info["mitigation"],
            "action": action
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------
# 5. CALCULATE PERFORMANCE METRICS
# ---------------------------------------------------------

def calculate_scenario_metrics(
    scenario_name,
    baseline_results,
    intervention_results
):
    """
    Calculate average concentration, peak concentration
    and percentage reduction for each scenario.
    """

    baseline_average = baseline_results[
        "average_co2"
    ].mean()

    intervention_average = intervention_results[
        "average_co2"
    ].mean()

    baseline_peak = baseline_results[
        "maximum_co2"
    ].max()

    intervention_peak = intervention_results[
        "maximum_co2"
    ].max()

    if baseline_average > 0:

        reduction = (
            (baseline_average - intervention_average)
            / baseline_average
        ) * 100

    else:
        reduction = 0.0

    metrics = {
        "Scenario": scenario_name,
        "Baseline Average CO2": baseline_average,
        "Intervention Average CO2": intervention_average,
        "Baseline Peak CO2": baseline_peak,
        "Intervention Peak CO2": intervention_peak,
        "Reduction Percentage": reduction
    }

    return metrics


# ---------------------------------------------------------
# 6. RUN MULTIPLE URBAN SCENARIOS
# ---------------------------------------------------------

def run_all_scenarios():
    """
    Evaluate baseline and intervention strategies
    under all five environmental scenarios.
    """

    all_metrics = []

    all_results = []

    print("\nStarting EcoTwin Multi-Scenario Analysis")

    print("=" * 60)

    for scenario_name, scenario in SCENARIOS.items():

        print(f"\nEvaluating Scenario: {scenario_name}")

        # Run baseline simulation
        baseline_results = simulate_scenario(
            scenario_name,
            scenario,
            baseline_policy,
            seed=42
        )

        # Run intervention simulation
        intervention_results = simulate_scenario(
            scenario_name,
            scenario,
            intervention_policy,
            seed=42
        )

        # Add strategy labels
        baseline_results["strategy"] = "Baseline"

        intervention_results["strategy"] = "Intervention"

        # Calculate performance metrics
        metrics = calculate_scenario_metrics(
            scenario_name,
            baseline_results,
            intervention_results
        )

        all_metrics.append(metrics)

        # Store detailed simulation results
        all_results.extend([
            baseline_results,
            intervention_results
        ])

        print(
            "Average concentration reduction: "
            f"{metrics['Reduction Percentage']:.2f}%"
        )

    metrics_df = pd.DataFrame(all_metrics)

    detailed_df = pd.concat(
        all_results,
        ignore_index=True
    )

    return metrics_df, detailed_df


# ---------------------------------------------------------
# 7. VISUALIZE CARBON REDUCTION ACROSS SCENARIOS
# ---------------------------------------------------------

def plot_scenario_comparison(metrics_df):
    """
    Compare average simulated carbon concentration
    reduction under different urban conditions.
    """

    plt.figure(figsize=(12, 6))

    plt.bar(
        metrics_df["Scenario"],
        metrics_df["Reduction Percentage"]
    )

    plt.title(
        "EcoTwin: Carbon Reduction Across Urban Scenarios"
    )

    plt.xlabel("Urban Environmental Scenario")

    plt.ylabel("Average Concentration Reduction (%)")

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.axhline(
        y=0,
        linewidth=0.8
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "scenario_comparison.png",
        dpi=300
    )

    plt.show()


# ---------------------------------------------------------
# 8. VISUALIZE CONCENTRATION TRENDS
# ---------------------------------------------------------

def plot_concentration_trends(detailed_df):
    """
    Compare baseline and intervention concentration
    trends across all environmental scenarios.
    """

    scenarios = detailed_df[
        "scenario"
    ].unique()

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 12)
    )

    axes = axes.flatten()

    for index, scenario in enumerate(scenarios):

        scenario_data = detailed_df[
            detailed_df["scenario"] == scenario
        ]

        for strategy, group in scenario_data.groupby(
            "strategy"
        ):

            axes[index].plot(
                group["time_step"],
                group["average_co2"],
                label=strategy,
                linewidth=2
            )

        axes[index].set_title(scenario)

        axes[index].set_xlabel("Time Step")

        axes[index].set_ylabel(
            "Average Simulated CO2"
        )

        axes[index].legend()

        axes[index].grid(
            alpha=0.3
        )

    # Hide the unused sixth subplot
    for index in range(
        len(scenarios),
        len(axes)
    ):

        axes[index].set_visible(False)

    plt.suptitle(
        "Carbon Concentration Trends Across Urban Scenarios",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        "scenario_concentration_trends.png",
        dpi=300
    )

    plt.show()


# ---------------------------------------------------------
# 9. IDENTIFY BEST AND WORST PERFORMING SCENARIOS
# ---------------------------------------------------------

def analyze_scenario_performance(metrics_df):
    """
    Identify scenarios with the highest and lowest
    average concentration reduction.
    """

    best_scenario = metrics_df.loc[
        metrics_df["Reduction Percentage"].idxmax()
    ]

    worst_scenario = metrics_df.loc[
        metrics_df["Reduction Percentage"].idxmin()
    ]

    print("\n========== SCENARIO PERFORMANCE ANALYSIS ==========")

    print(
        "\nBest performing scenario:",
        best_scenario["Scenario"]
    )

    print(
        "Reduction:",
        round(
            best_scenario["Reduction Percentage"],
            2
        ),
        "%"
    )

    print(
        "\nLowest performing scenario:",
        worst_scenario["Scenario"]
    )

    print(
        "Reduction:",
        round(
            worst_scenario["Reduction Percentage"],
            2
        ),
        "%"
    )


# ---------------------------------------------------------
# 10. MAIN EXECUTION
# ---------------------------------------------------------

def main():

    print("\n========================================")

    print("ECOTWIN - URBAN SCENARIO ANALYSIS")

    print("========================================")

    # Execute all environmental scenarios
    metrics_df, detailed_df = run_all_scenarios()

    # Export evaluation results
    metrics_df.to_csv(
        "scenario_evaluation_results.csv",
        index=False
    )

    # Export detailed simulation data
    detailed_df.to_csv(
        "scenario_detailed_results.csv",
        index=False
    )

    print("\n========== EVALUATION RESULTS ==========")

    print(
        metrics_df.to_string(index=False)
    )

    # Analyze scenario performance
    analyze_scenario_performance(
        metrics_df
    )

    # Generate scenario comparison graph
    plot_scenario_comparison(
        metrics_df
    )

    # Generate concentration trend graphs
    plot_concentration_trends(
        detailed_df
    )

    print("\n========== GENERATED FILES ==========")

    print("1. scenario_evaluation_results.csv")

    print("2. scenario_detailed_results.csv")

    print("3. scenario_comparison.png")

    print("4. scenario_concentration_trends.png")

    print("\nScenario analysis completed successfully!")


if __name__ == "__main__":

    main()

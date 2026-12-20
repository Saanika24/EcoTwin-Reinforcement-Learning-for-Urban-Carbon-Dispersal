
"""
Project: EcoTwin - Reinforcement Learning for Urban Carbon Dispersal
Module: Urban Simulation, Prediction and Model Evaluation

Developer contribution:
1. Urban carbon concentration simulation
2. Wind-based carbon transport
3. Carbon diffusion modelling
4. Baseline and intervention comparison
5. Urban carbon hotspot detection
6. Model performance evaluation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class UrbanCarbonSimulator:
    """Simulates carbon concentration across urban grid zones."""

    def __init__(self, grid_size=10, seed=42):
        self.grid_size = grid_size
        self.rng = np.random.default_rng(seed)

        # Generate synthetic urban environmental conditions
        self.traffic = self.rng.uniform(
            0.2, 1.0, (grid_size, grid_size)
        )

        self.industrial = self.rng.uniform(
            0.0, 0.5, (grid_size, grid_size)
        )

        self.concentration = np.zeros(
            (grid_size, grid_size)
        )

        self.wind_speed = 0.5
        self.wind_direction = "east"
        self.time_step = 0

        # Available mitigation levels
        self.mitigation_levels = [0.0, 0.15, 0.30, 0.45]

    def reset(self):
        """Reset the urban environment."""

        self.concentration = np.zeros(
            (self.grid_size, self.grid_size)
        )

        self.time_step = 0

        self.wind_speed = self.rng.uniform(0.2, 1.0)

        self.wind_direction = self.rng.choice(
            ["east", "west", "north", "south"]
        )

        return self.get_state()

    def get_state(self):
        """Return the current environmental state."""

        return np.array([
            np.mean(self.concentration),
            np.max(self.concentration),
            np.std(self.concentration),
            np.mean(self.traffic),
            self.wind_speed
        ], dtype=np.float32)

    def calculate_emissions(self, mitigation):
        """Calculate emissions after mitigation."""

        base_emissions = (
            self.traffic * 0.8
            + self.industrial * 0.6
        )

        return base_emissions * (1 - mitigation)

    def apply_wind(self, concentration):
        """Simulate directional wind-based carbon transport."""

        shifted = concentration.copy()

        if self.wind_direction == "east":
            shifted = np.roll(
                concentration, 1, axis=1
            )

        elif self.wind_direction == "west":
            shifted = np.roll(
                concentration, -1, axis=1
            )

        elif self.wind_direction == "north":
            shifted = np.roll(
                concentration, -1, axis=0
            )

        elif self.wind_direction == "south":
            shifted = np.roll(
                concentration, 1, axis=0
            )

        transport = min(
            self.wind_speed * 0.15, 0.15
        )

        return (
            concentration * (1 - transport)
            + shifted * transport
        )

    def apply_diffusion(self, concentration):
        """Spread concentration across neighboring urban zones."""

        neighbors = (
            np.roll(concentration, 1, axis=0)
            + np.roll(concentration, -1, axis=0)
            + np.roll(concentration, 1, axis=1)
            + np.roll(concentration, -1, axis=1)
        ) / 4.0

        diffusion_rate = 0.12

        updated = (
            concentration * (1 - diffusion_rate)
            + neighbors * diffusion_rate
        )

        return updated

    def step(self, action=0):
        """Perform one urban simulation step."""

        if action not in range(
            len(self.mitigation_levels)
        ):
            raise ValueError(
                "Action must be between 0 and 3."
            )

        mitigation = self.mitigation_levels[action]

        # Calculate carbon emissions
        emissions = self.calculate_emissions(
            mitigation
        )

        # Add emissions to the urban environment
        updated = self.concentration + emissions

        # Apply wind transport
        updated = self.apply_wind(updated)

        # Apply carbon diffusion
        updated = self.apply_diffusion(updated)

        # Simplified natural atmospheric removal
        updated *= 0.97

        self.concentration = np.maximum(
            updated, 0
        )

        self.time_step += 1

        observation = self.get_state()

        info = {
            "time_step": self.time_step,
            "action": action,
            "mitigation": mitigation,
            "average_co2": observation[0],
            "maximum_co2": observation[1]
        }

        return observation, info


def run_episode(simulator, policy, steps=100):
    """Run an urban simulation using a selected policy."""

    simulator.reset()

    results = []

    for _ in range(steps):

        state = simulator.get_state()

        action = policy(state)

        _, info = simulator.step(action)

        results.append(info)

    return pd.DataFrame(results)


def baseline_policy(state):
    """Baseline strategy without mitigation."""

    return 0


def heuristic_policy(state):
    """Demonstration intervention strategy."""

    average_co2 = state[0]

    if average_co2 > 15:
        return 3

    elif average_co2 > 10:
        return 2

    elif average_co2 > 5:
        return 1

    return 0


def evaluate_results(baseline, intervention):
    """Evaluate and compare simulation performance."""

    baseline_average = baseline[
        "average_co2"
    ].mean()

    intervention_average = intervention[
        "average_co2"
    ].mean()

    baseline_peak = baseline[
        "maximum_co2"
    ].max()

    intervention_peak = intervention[
        "maximum_co2"
    ].max()

    if baseline_average > 0:
        reduction = (
            (baseline_average - intervention_average)
            / baseline_average
        ) * 100
    else:
        reduction = 0

    metrics = {
        "Baseline Average CO2": baseline_average,
        "Intervention Average CO2": intervention_average,
        "Baseline Peak CO2": baseline_peak,
        "Intervention Peak CO2": intervention_peak,
        "Average Concentration Reduction (%)": reduction
    }

    return metrics


def identify_carbon_hotspots(
    simulator, strategy_name
):
    """Identify the top 10 carbon concentration hotspots."""

    concentration_grid = simulator.concentration

    hotspot_records = []

    for row in range(simulator.grid_size):

        for col in range(simulator.grid_size):

            concentration = concentration_grid[
                row, col
            ]

            hotspot_records.append({
                "Strategy": strategy_name,
                "Zone": f"Zone_{row}_{col}",
                "Row": row,
                "Column": col,
                "CO2_Concentration": concentration
            })

    hotspot_df = pd.DataFrame(
        hotspot_records
    )

    hotspot_df = hotspot_df.sort_values(
        by="CO2_Concentration",
        ascending=False
    )

    return hotspot_df.head(10)


def compare_carbon_hotspots(
    baseline_simulator,
    intervention_simulator
):
    """Compare carbon hotspots under both strategies."""

    baseline_hotspots = identify_carbon_hotspots(
        baseline_simulator,
        "Baseline"
    )

    intervention_hotspots = identify_carbon_hotspots(
        intervention_simulator,
        "Intervention"
    )

    comparison = pd.concat(
        [
            baseline_hotspots,
            intervention_hotspots
        ],
        ignore_index=True
    )

    comparison.to_csv(
        "urban_carbon_hotspots.csv",
        index=False
    )

    print("\n========== TOP CARBON HOTSPOTS ==========")

    print(
        comparison.to_string(index=False)
    )

    return comparison


def plot_comparison(baseline, intervention):
    """Plot average carbon concentration over time."""

    plt.figure(figsize=(11, 5))

    plt.plot(
        baseline["time_step"],
        baseline["average_co2"],
        label="Baseline Strategy",
        linewidth=2
    )

    plt.plot(
        intervention["time_step"],
        intervention["average_co2"],
        label="Intervention Strategy",
        linewidth=2
    )

    plt.title(
        "Urban Carbon Concentration Comparison"
    )

    plt.xlabel("Simulation Time Step")

    plt.ylabel(
        "Average Simulated CO2 Concentration"
    )

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "carbon_comparison.png",
        dpi=300
    )

    plt.show()


def plot_hotspot_maps(
    baseline_simulator,
    intervention_simulator
):
    """Visualize the urban concentration distribution."""

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    baseline_image = axes[0].imshow(
        baseline_simulator.concentration,
        cmap="Reds",
        origin="lower"
    )

    axes[0].set_title(
        "Baseline Carbon Distribution"
    )

    axes[0].set_xlabel("Urban Grid Column")
    axes[0].set_ylabel("Urban Grid Row")

    intervention_image = axes[1].imshow(
        intervention_simulator.concentration,
        cmap="Reds",
        origin="lower"
    )

    axes[1].set_title(
        "Intervention Carbon Distribution"
    )

    axes[1].set_xlabel("Urban Grid Column")
    axes[1].set_ylabel("Urban Grid Row")

    fig.colorbar(
        intervention_image,
        ax=axes,
        label="Simulated CO2 Concentration"
    )

    plt.tight_layout()

    plt.savefig(
        "urban_hotspot_maps.png",
        dpi=300
    )

    plt.show()


def main():
    """Execute the complete EcoTwin simulation."""

    print("Starting EcoTwin Urban Carbon Simulation...")

    # Initialize baseline simulator
    baseline_simulator = UrbanCarbonSimulator(
        grid_size=10,
        seed=42
    )

    # Initialize intervention simulator
    intervention_simulator = UrbanCarbonSimulator(
        grid_size=10,
        seed=42
    )

    # Run baseline strategy
    baseline_results = run_episode(
        baseline_simulator,
        baseline_policy,
        steps=100
    )

    # Run intervention strategy
    intervention_results = run_episode(
        intervention_simulator,
        heuristic_policy,
        steps=100
    )

    # Evaluate model performance
    metrics = evaluate_results(
        baseline_results,
        intervention_results
    )

    print("\n========== MODEL EVALUATION ==========")

    for metric, value in metrics.items():

        print(
            f"{metric}: {value:.2f}"
        )

    # Save simulation results
    baseline_results.to_csv(
        "baseline_results.csv",
        index=False
    )

    intervention_results.to_csv(
        "intervention_results.csv",
        index=False
    )

    # Save evaluation metrics
    pd.DataFrame(
        [metrics]
    ).to_csv(
        "evaluation_metrics.csv",
        index=False
    )

    # Identify urban carbon hotspots
    hotspot_results = compare_carbon_hotspots(
        baseline_simulator,
        intervention_simulator
    )

    # Generate comparison graph
    plot_comparison(
        baseline_results,
        intervention_results
    )

    # Generate spatial hotspot maps
    plot_hotspot_maps(
        baseline_simulator,
        intervention_simulator
    )

    print("\n========== GENERATED FILES ==========")

    print("1. baseline_results.csv")
    print("2. intervention_results.csv")
    print("3. evaluation_metrics.csv")
    print("4. urban_carbon_hotspots.csv")
    print("5. carbon_comparison.png")
    print("6. urban_hotspot_maps.png")

    print("\nEcoTwin simulation completed successfully!")


if __name__ == "__main__":
    main()

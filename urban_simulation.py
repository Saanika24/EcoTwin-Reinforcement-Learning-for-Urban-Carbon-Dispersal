
"""
EcoTwin: Reinforcement Learning for Urban Carbon Dispersal
Module: Urban Simulation, Prediction and Model Evaluation

This module provides a simplified synthetic urban carbon
dispersion environment and compares different strategies.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class UrbanCarbonSimulator:
    """Simulates carbon concentration across urban grid zones."""

    def __init__(self, grid_size=10, seed=42):
        self.grid_size = grid_size
        self.rng = np.random.default_rng(seed)

        # Synthetic urban traffic and industrial emission sources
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

        # Available mitigation levels for the simulation
        self.mitigation_levels = [0.0, 0.15, 0.30, 0.45]

    def reset(self):
        """Reset the simulation to its initial conditions."""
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
        """Return environmental observations for the agent."""
        return np.array([
            np.mean(self.concentration),
            np.max(self.concentration),
            np.std(self.concentration),
            np.mean(self.traffic),
            self.wind_speed
        ], dtype=np.float32)

    def calculate_emissions(self, mitigation):
        """Calculate emissions after applying mitigation."""
        base_emissions = (
            self.traffic * 0.8 +
            self.industrial * 0.6
        )

        return base_emissions * (1 - mitigation)

    def apply_wind(self, concentration):
        """Simulate simplified directional wind transport."""
        shifted = concentration.copy()

        if self.wind_direction == "east":
            shifted = np.roll(concentration, 1, axis=1)
        elif self.wind_direction == "west":
            shifted = np.roll(concentration, -1, axis=1)
        elif self.wind_direction == "north":
            shifted = np.roll(concentration, -1, axis=0)
        else:
            shifted = np.roll(concentration, 1, axis=0)

        transport = min(self.wind_speed * 0.15, 0.15)

        return (
            concentration * (1 - transport)
            + shifted * transport
        )

    def apply_diffusion(self, concentration):
        """Spread carbon concentration across neighboring zones."""
        neighbors = (
            np.roll(concentration, 1, axis=0)
            + np.roll(concentration, -1, axis=0)
            + np.roll(concentration, 1, axis=1)
            + np.roll(concentration, -1, axis=1)
        ) / 4.0

        diffusion_rate = 0.12

        return (
            concentration * (1 - diffusion_rate)
            + neighbors * diffusion_rate
        )

    def step(self, action=0):
        """
        Perform one simulation step.

        Actions:
        0 = No mitigation
        1 = Low mitigation
        2 = Medium mitigation
        3 = High mitigation
        """
        if action not in range(len(self.mitigation_levels)):
            raise ValueError("Action must be between 0 and 3.")

        mitigation = self.mitigation_levels[action]

        # Calculate new emissions
        emissions = self.calculate_emissions(mitigation)

        # Add emissions to the urban environment
        updated = self.concentration + emissions

        # Simulate wind transport and diffusion
        updated = self.apply_wind(updated)
        updated = self.apply_diffusion(updated)

        # Simplified natural atmospheric removal
        updated *= 0.97

        self.concentration = np.maximum(updated, 0)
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
    """Run one simulation using a specified action policy."""
    simulator.reset()
    results = []

    for _ in range(steps):
        state = simulator.get_state()
        action = policy(state)

        _, info = simulator.step(action)
        results.append(info)

    return pd.DataFrame(results)


def baseline_policy(state):
    """Baseline strategy: operate without mitigation."""
    return 0


def heuristic_policy(state):
    """
    Demonstration strategy based on average concentration.
    This is not an RL agent; it can be replaced by Member 2's model.
    """
    average_co2 = state[0]

    if average_co2 > 15:
        return 3
    elif average_co2 > 10:
        return 2
    elif average_co2 > 5:
        return 1

    return 0


def evaluate_results(baseline, intervention):
    """Calculate performance metrics for both strategies."""
    baseline_average = baseline["average_co2"].mean()
    intervention_average = intervention["average_co2"].mean()

    baseline_peak = baseline["maximum_co2"].max()
    intervention_peak = intervention["maximum_co2"].max()

    reduction = (
        (baseline_average - intervention_average)
        / baseline_average * 100
        if baseline_average > 0 else 0
    )

    metrics = {
        "Baseline Average CO2": baseline_average,
        "Intervention Average CO2": intervention_average,
        "Baseline Peak CO2": baseline_peak,
        "Intervention Peak CO2": intervention_peak,
        "Average Concentration Reduction (%)": reduction
    }

    return metrics


def plot_comparison(baseline, intervention):
    """Visualize the simulation and comparison results."""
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

    plt.title("Urban Carbon Concentration Comparison")
    plt.xlabel("Simulation Time Step")
    plt.ylabel("Average Simulated CO2 Concentration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("carbon_comparison.png", dpi=300)
    plt.show()


def main():
    """Execute simulation, evaluation and visualization."""

    simulator = UrbanCarbonSimulator(
        grid_size=10,
        seed=42
    )

    print("Starting EcoTwin Urban Simulation...")

    # Run baseline simulation
    baseline_results = run_episode(
        simulator,
        baseline_policy,
        steps=100
    )

    # Run intervention simulation with the same initial seed
    intervention_simulator = UrbanCarbonSimulator(
        grid_size=10,
        seed=42
    )

    intervention_results = run_episode(
        intervention_simulator,
        heuristic_policy,
        steps=100
    )

    # Evaluate both strategies
    metrics = evaluate_results(
        baseline_results,
        intervention_results
    )

    print("\n========== MODEL EVALUATION ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")

    # Save simulation data
    baseline_results.to_csv(
        "baseline_results.csv",
        index=False
    )

    intervention_results.to_csv(
        "intervention_results.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        "evaluation_metrics.csv",
        index=False
    )

    # Generate comparison graph
    plot_comparison(
        baseline_results,
        intervention_results
    )

    print("\nSimulation completed successfully!")
    print("Results and graphs have been saved.")


if __name__ == "__main__":
    main()

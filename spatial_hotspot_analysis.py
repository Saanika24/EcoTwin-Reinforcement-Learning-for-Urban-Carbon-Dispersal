
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from urban_simulation import UrbanCarbonSimulator


# Experiment configuration
RANDOM_SEEDS = range(1, 21)
SIMULATION_STEPS = 100
HOTSPOT_PERCENTILE = 90


def select_heuristic_action(concentration):
    """
    Select a mitigation action based on average
    simulated carbon concentration.
    """

    average = np.mean(concentration)

    if average > 15:
        return 3
    elif average > 10:
        return 2
    elif average > 5:
        return 1
    else:
        return 0


def calculate_gini(grid):
    """
    Calculate spatial inequality in carbon concentration.
    A higher value indicates a more uneven distribution.
    """

    values = np.asarray(grid, dtype=float).flatten()
    values = np.maximum(values, 0)

    if np.sum(values) == 0:
        return 0.0

    values = np.sort(values)
    count = len(values)

    indices = np.arange(1, count + 1)

    return (
        2 * np.sum(indices * values)
        / (count * np.sum(values))
        - (count + 1) / count
    )


def find_hotspots(grid, threshold):
    """
    Identify grid cells with concentration greater
    than or equal to the supplied threshold.
    """

    return np.argwhere(grid >= threshold)


def analyze_spatial_distribution(grid):
    """
    Divide the urban grid into four regions and
    calculate the average concentration in each.
    """

    rows, columns = grid.shape

    row_mid = rows // 2
    col_mid = columns // 2

    regions = {
        "North_West": grid[:row_mid, :col_mid],
        "North_East": grid[:row_mid, col_mid:],
        "South_West": grid[row_mid:, :col_mid],
        "South_East": grid[row_mid:, col_mid:]
    }

    return {
        region: float(np.mean(values))
        for region, values in regions.items()
    }


def run_simulation(seed, strategy):
    """
    Run one simulation using either the baseline
    or heuristic mitigation strategy.
    """

    simulator = UrbanCarbonSimulator(seed=seed)
    simulator.reset()

    for _ in range(SIMULATION_STEPS):

        if strategy == "Baseline":
            action = 0

        elif strategy == "Heuristic":
            action = select_heuristic_action(
                simulator.concentration
            )

        else:
            raise ValueError("Unknown strategy")

        simulator.step(action)

    return np.array(simulator.concentration, dtype=float)


def main():

    records = []
    grids = {}

    print("Starting spatial hotspot analysis...")

    for seed in RANDOM_SEEDS:

        baseline_grid = run_simulation(seed, "Baseline")
        heuristic_grid = run_simulation(seed, "Heuristic")

        # Use the baseline grid's 90th percentile as a
        # common threshold for comparing both strategies.
        hotspot_threshold = np.percentile(
            baseline_grid,
            HOTSPOT_PERCENTILE
        )

        for strategy, grid in [
            ("Baseline", baseline_grid),
            ("Heuristic", heuristic_grid)
        ]:

            hotspots = find_hotspots(
                grid,
                hotspot_threshold
            )

            regional_values = analyze_spatial_distribution(grid)

            records.append({
                "seed": seed,
                "strategy": strategy,
                "average_concentration": np.mean(grid),
                "maximum_concentration": np.max(grid),
                "hotspot_cell_count": len(hotspots),
                "spatial_gini": calculate_gini(grid),
                "hotspot_threshold": hotspot_threshold,
                **regional_values
            })

            grids[(seed, strategy)] = grid

        print(f"Completed seed {seed}")

    results = pd.DataFrame(records)

    # Save detailed results
    results.to_csv(
        "spatial_hotspot_detailed_results.csv",
        index=False
    )

    # Calculate strategy-wise averages
    summary = results.groupby("strategy").agg(
        average_concentration=("average_concentration", "mean"),
        maximum_concentration=("maximum_concentration", "mean"),
        average_hotspot_cells=("hotspot_cell_count", "mean"),
        average_spatial_gini=("spatial_gini", "mean"),
        North_West=("North_West", "mean"),
        North_East=("North_East", "mean"),
        South_West=("South_West", "mean"),
        South_East=("South_East", "mean")
    ).reset_index()

    summary.to_csv(
        "spatial_hotspot_summary.csv",
        index=False
    )

    # Calculate reduction relative to baseline
    baseline = summary[
        summary["strategy"] == "Baseline"
    ].iloc[0]

    summary["concentration_reduction_percent"] = (
        (baseline["average_concentration"]
         - summary["average_concentration"])
        / baseline["average_concentration"]
    ) * 100

    summary["hotspot_reduction_percent"] = (
        (baseline["average_hotspot_cells"]
         - summary["average_hotspot_cells"])
        / baseline["average_hotspot_cells"]
    ) * 100 if baseline["average_hotspot_cells"] > 0 else 0

    summary.to_csv(
        "spatial_hotspot_summary.csv",
        index=False
    )

    # Visualize average concentration by strategy
    plt.figure(figsize=(8, 5))

    plt.bar(
        summary["strategy"],
        summary["average_concentration"]
    )

    plt.ylabel("Average Carbon Concentration")
    plt.title("Spatial Carbon Concentration Comparison")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("spatial_concentration_comparison.png", dpi=300)
    plt.close()

    # Visualize hotspot counts
    plt.figure(figsize=(8, 5))

    plt.bar(
        summary["strategy"],
        summary["average_hotspot_cells"]
    )

    plt.ylabel("Average Number of Hotspot Cells")
    plt.title("Urban Carbon Hotspot Comparison")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("spatial_hotspot_comparison.png", dpi=300)
    plt.close()

    # Plot example spatial maps using the first seed
    example_seed = next(iter(RANDOM_SEEDS))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for axis, strategy in zip(
        axes,
        ["Baseline", "Heuristic"]
    ):

        grid = grids[(example_seed, strategy)]

        image = axis.imshow(grid, cmap="YlOrRd")

        axis.set_title(f"{strategy} Carbon Distribution")
        axis.set_xlabel("Grid Column")
        axis.set_ylabel("Grid Row")

        fig.colorbar(image, ax=axis, label="Concentration")

    plt.tight_layout()
    plt.savefig("spatial_carbon_maps.png", dpi=300)
    plt.close()

    print("\nSPATIAL HOTSPOT ANALYSIS SUMMARY")
    print(summary.to_string(index=False))

    print("\nGenerated files:")
    print("- spatial_hotspot_detailed_results.csv")
    print("- spatial_hotspot_summary.csv")
    print("- spatial_concentration_comparison.png")
    print("- spatial_hotspot_comparison.png")
    print("- spatial_carbon_maps.png")


if __name__ == "__main__":
    main()

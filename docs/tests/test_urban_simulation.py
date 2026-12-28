
import sys
import unittest
from pathlib import Path

import numpy as np

# Add the simulation folder to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SIMULATION_PATH = PROJECT_ROOT / "src" / "simulation"
sys.path.insert(0, str(SIMULATION_PATH))

from urban_simulation import UrbanCarbonSimulator


class TestUrbanCarbonSimulator(unittest.TestCase):

    def setUp(self):
        """Create a fresh simulator before each test."""
        self.simulator = UrbanCarbonSimulator(seed=42)
        self.simulator.reset()

    def test_simulator_initialization(self):
        """Check that the simulator initializes correctly."""
        self.assertIsNotNone(self.simulator.concentration)
        self.assertEqual(
            np.asarray(self.simulator.concentration).ndim, 2
        )

    def test_initial_grid_contains_finite_values(self):
        """Check that the initial grid has valid numerical values."""
        grid = np.asarray(self.simulator.concentration)

        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid >= 0).all())

    def test_grid_dimensions_remain_unchanged(self):
        """Check that the grid dimensions remain stable."""
        initial_shape = np.asarray(
            self.simulator.concentration
        ).shape

        self.simulator.step(0)

        updated_shape = np.asarray(
            self.simulator.concentration
        ).shape

        self.assertEqual(initial_shape, updated_shape)

    def test_all_mitigation_actions_execute(self):
        """Check that all supported mitigation actions execute."""
        for action in range(len(self.simulator.mitigation_levels)):
            with self.subTest(action=action):
                simulator = UrbanCarbonSimulator(seed=42)
                simulator.reset()

                simulator.step(action)

                grid = np.asarray(simulator.concentration)

                self.assertTrue(np.isfinite(grid).all())
                self.assertEqual(grid.ndim, 2)

    def test_simulation_runs_for_multiple_steps(self):
        """Check that the simulator completes repeated steps."""
        for _ in range(20):
            self.simulator.step(1)

        grid = np.asarray(self.simulator.concentration)

        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid >= 0).all())

    def test_simulation_output_is_not_empty(self):
        """Check that simulation produces a non-empty grid."""
        self.simulator.step(2)

        grid = np.asarray(self.simulator.concentration)

        self.assertGreater(grid.size, 0)

    def test_reset_restores_valid_grid(self):
        """Check that reset restores a valid simulation state."""
        for _ in range(10):
            self.simulator.step(3)

        self.simulator.reset()

        grid = np.asarray(self.simulator.concentration)

        self.assertEqual(grid.ndim, 2)
        self.assertTrue(np.isfinite(grid).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

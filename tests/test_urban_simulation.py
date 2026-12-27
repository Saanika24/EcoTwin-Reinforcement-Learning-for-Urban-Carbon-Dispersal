
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIMULATION_PATH = PROJECT_ROOT / "src" / "simulation"

sys.path.insert(0, str(SIMULATION_PATH))

from urban_simulation import UrbanCarbonSimulator


class TestUrbanCarbonSimulator(unittest.TestCase):

    def setUp(self):
        self.simulator = UrbanCarbonSimulator(seed=42)
        self.simulator.reset()

    def test_initialization(self):
        self.assertIsNotNone(self.simulator.concentration)

    def test_grid_is_two_dimensional(self):
        grid = np.asarray(self.simulator.concentration)
        self.assertEqual(grid.ndim, 2)

    def test_grid_has_finite_values(self):
        grid = np.asarray(self.simulator.concentration)
        self.assertTrue(np.isfinite(grid).all())

    def test_grid_has_nonnegative_values(self):
        grid = np.asarray(self.simulator.concentration)
        self.assertTrue((grid >= 0).all())

    def test_all_mitigation_actions(self):
        for action in range(len(self.simulator.mitigation_levels)):
            with self.subTest(action=action):
                simulator = UrbanCarbonSimulator(seed=42)
                simulator.reset()
                simulator.step(action)

                grid = np.asarray(simulator.concentration)
                self.assertTrue(np.isfinite(grid).all())

    def test_multiple_simulation_steps(self):
        for _ in range(20):
            self.simulator.step(1)

        grid = np.asarray(self.simulator.concentration)
        self.assertTrue(np.isfinite(grid).all())

    def test_reset(self):
        self.simulator.step(3)
        self.simulator.reset()

        grid = np.asarray(self.simulator.concentration)
        self.assertTrue(np.isfinite(grid).all())
        self.assertEqual(grid.ndim, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

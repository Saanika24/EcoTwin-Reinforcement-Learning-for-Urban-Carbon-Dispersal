from pathlib import Path
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT_DIR / "src" / "simulation"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from urban_simulation import UrbanCarbonSimulator


class UrbanCarbonSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.sim = UrbanCarbonSimulator(seed=42)
        self.sim.reset()

    def _grid(self, sim=None):
        target = self.sim if sim is None else sim
        self.assertIsNotNone(target.concentration)
        return np.asarray(target.concentration)

    def test_initializes_as_2d_grid(self):
        grid = self._grid()
        self.assertEqual(grid.ndim, 2)
        self.assertGreater(grid.size, 0)

    def test_initial_grid_is_finite_and_non_negative(self):
        grid = self._grid()
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid >= 0).all())

    def test_step_preserves_shape(self):
        before = self._grid().shape
        self.sim.step(0)
        self.assertEqual(self._grid().shape, before)

    def test_all_mitigation_actions_run(self):
        for action in range(len(self.sim.mitigation_levels)):
            with self.subTest(action=action):
                run = UrbanCarbonSimulator(seed=42)
                run.reset()
                run.step(action)
                grid = self._grid(run)
                self.assertEqual(grid.ndim, 2)
                self.assertTrue(np.isfinite(grid).all())

    def test_multi_step_rollout_stays_valid(self):
        for _ in range(20):
            self.sim.step(1)
        grid = self._grid()
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid >= 0).all())

    def test_step_produces_non_empty_grid(self):
        self.sim.step(2)
        self.assertGreater(self._grid().size, 0)

    def test_reset_restores_valid_grid(self):
        for _ in range(10):
            self.sim.step(3)
        self.sim.reset()
        grid = self._grid()
        self.assertEqual(grid.ndim, 2)
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((grid >= 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
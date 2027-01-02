import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis.simulation_stability import (
    analyze_series,
    compare_strategies,
    write_report,
    _check_series,
)


class TestSimulationStability(unittest.TestCase):

    def test_valid_measurements(self):
        values = [10, 20, 30]
        self.assertEqual(_check_series(values), [10.0, 20.0, 30.0])

    def test_empty_measurements(self):
        with self.assertRaises(ValueError):
            _check_series([])

    def test_only_one_measurement(self):
        with self.assertRaises(ValueError):
            analyze_series([10])

    def test_non_numeric_measurements(self):
        with self.assertRaises(TypeError):
            analyze_series([10, "invalid", 20])

    def test_infinite_measurements(self):
        with self.assertRaises(ValueError):
            analyze_series([10, float("inf")])

    def test_boolean_measurements(self):
        with self.assertRaises(TypeError):
            analyze_series([10, True, 20])

    def test_stability_calculation(self):
        result = analyze_series([10, 10, 10, 10])

        self.assertEqual(result["mean"], 10)
        self.assertEqual(result["median"], 10)
        self.assertEqual(result["std_dev"], 0)
        self.assertEqual(result["stability"], "High")

    def test_zero_mean(self):
        result = analyze_series([-5, 5])

        self.assertIsNone(result["cv_percent"])
        self.assertEqual(result["stability"], "Undefined")

    def test_strategy_comparison(self):
        results = {
            "Baseline": [10, 12, 11, 13],
            "Heuristic": [5, 5, 5, 5],
        }

        comparison = compare_strategies(results)

        self.assertIn("Baseline", comparison)
        self.assertIn("Heuristic", comparison)
        self.assertEqual(
            comparison["Heuristic"]["std_dev"], 0
        )

    def test_empty_strategy_comparison(self):
        with self.assertRaises(ValueError):
            compare_strategies({})

    def test_csv_report_generation(self):
        results = {
            "Baseline": [10, 11, 12],
            "Heuristic": [5, 6, 5],
        }

        comparison = compare_strategies(results)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = write_report(
                comparison,
                out_dir=Path(temp_dir)
            )

            self.assertTrue(output_file.exists())

            with output_file.open(
                "r", newline="", encoding="utf-8"
            ) as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["strategy"], "Baseline")
            self.assertEqual(rows[1]["strategy"], "Heuristic")


if __name__ == "__main__":
    unittest.main()

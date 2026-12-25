"""Unit tests for interactive_bo.sim_study."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("the simulation analysis needs NumPy") from error

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from interactive_bo import Objective, Parameter  # noqa: E402
from interactive_bo.sim_study import (  # noqa: E402
    SimToRealCalibrator,
    StudyResult,
    select_diverse_pareto_designs,
    summarize_parameter_tradeoffs,
)


class SimStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = [
            Parameter("size", 0.05, 0.25),
            Parameter("distance", 0.30, 0.80),
        ]
        self.objectives = [
            Objective("time", 0.2, 5.0, minimize=True),
            Objective("comfort", 0.0, 100.0, minimize=False),
        ]

    def test_diverse_pareto_and_tradeoff_summary(self) -> None:
        res = StudyResult.from_history([
            {
                "iteration": i,
                "parameters": {"size": 0.05 + 0.02 * i, "distance": 0.35 + 0.04 * i},
                "objectives": {"time": 0.5 + 0.3 * i, "comfort": 30.0 + 7.0 * i},
            }
            for i in range(8)
        ])
        diverse = select_diverse_pareto_designs(res, self.objectives, k=3)
        self.assertEqual(len(diverse), 3)
        iters = {t.iteration for t in diverse}
        self.assertIn(0, iters)
        self.assertIn(7, iters)

        summary = summarize_parameter_tradeoffs(res, self.params, self.objectives)
        self.assertAlmostEqual(summary["size"]["comfort"]["spearman_r"], 1.0)
        self.assertGreater(summary["size"]["time"]["normalized_slope"], 0.0)

    def test_sim_to_real_calibrator_reduces_discrepancy(self) -> None:
        paired = []
        for i in range(6):
            p = {"size": 0.06 + 0.03 * i, "distance": 0.35 + 0.06 * i}
            sim = {"time": 0.8 + 1.5 * p["distance"], "comfort": 80.0 - 60.0 * p["size"]}
            real = {
                "time": 1.15 * sim["time"] + 0.35 + 0.4 * p["distance"],
                "comfort": 0.90 * sim["comfort"] - 8.0,
            }
            paired.append((p, sim, real))

        cal = SimToRealCalibrator(self.params, self.objectives, ridge_lambda=0.05)
        before = cal.evaluate_gap(paired, max_normalized_mae=0.05)
        self.assertTrue(before.needs_recalibration)

        cal.fit(paired)
        recalibrated_pairs = [(p, cal.predict(p, s), r) for p, s, r in paired]
        after = cal.evaluate_gap(recalibrated_pairs, max_normalized_mae=0.05)
        self.assertLess(after.per_objective["time"].mae, 0.25 * before.per_objective["time"].mae)
        self.assertLess(after.per_objective["comfort"].mae, 0.25 * before.per_objective["comfort"].mae)

    def test_a_simulation_that_shows_no_differences_needs_recalibration(self):
        pairs = [
            ({"size": 0.1, "distance": 0.4}, {"time": 2.0, "comfort": 50.0}, {"time": 2.0 + d, "comfort": 50.0 + d})
            for d in (-0.2, 0.0, 0.2)
        ]
        report = SimToRealCalibrator(self.params, self.objectives).evaluate_gap(pairs)
        self.assertLess(report.per_objective["time"].normalized_mae, 0.15)
        self.assertEqual(report.per_objective["time"].kendall_tau, 0.0)
        self.assertTrue(report.needs_recalibration)

    def test_invalid_parameters_are_refused(self):
        for parameters in ([], [Parameter("a", 1, 1)], [Parameter("a", 0, float("inf"))],
                           [Parameter("a", 0, 1), Parameter("a", 0, 1)]):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                SimToRealCalibrator(parameters, self.objectives)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Backend/sim_study.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1] / "Backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sim_study import (  # noqa: E402
    EvaluationCondition,
    MultiConditionEvaluator,
    ObjectiveSpec,
    ParameterSpec,
    SimToRealCalibrator,
    StudyResult,
    TrialRecord,
    aggregate_condition_values,
    select_diverse_pareto_designs,
    summarize_parameter_tradeoffs,
)


class SimStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = [
            ParameterSpec("size", 0.05, 0.25),
            ParameterSpec("distance", 0.30, 0.80),
        ]
        self.objectives = [
            ObjectiveSpec("time", 0.2, 5.0, minimize=True),
            ObjectiveSpec("comfort", 0.0, 100.0, minimize=False),
        ]

    def test_multi_condition_aggregation_modes(self) -> None:
        vals = [1.0, 2.0, 4.0]
        wts = [1.0, 1.0, 1.0]
        self.assertAlmostEqual(aggregate_condition_values(vals, wts, minimize=True, mode="mean"), 7.0 / 3.0)
        self.assertAlmostEqual(aggregate_condition_values(vals, wts, minimize=True, mode="worst_case"), 4.0)
        self.assertAlmostEqual(aggregate_condition_values(vals, wts, minimize=False, mode="worst_case"), 1.0)
        self.assertGreater(
            aggregate_condition_values(vals, wts, minimize=True, mode="cvar", cvar_alpha=0.5),
            aggregate_condition_values(vals, wts, minimize=True, mode="mean"),
        )

        conds = [
            EvaluationCondition("calm", weight=2.0),
            EvaluationCondition("perturbed", weight=1.0),
        ]
        evaluator = MultiConditionEvaluator(
            lambda p, c: {
                "time": p["distance"] * (1.0 if c.condition_id == "calm" else 2.5),
                "comfort": 90.0 - 100.0 * p["size"] - (0.0 if c.condition_id == "calm" else 15.0),
            },
            conds,
            self.objectives,
            aggregation="mean",
        )
        out = evaluator({"size": 0.10, "distance": 0.50})
        self.assertAlmostEqual(out["time"], (2.0 * 0.50 + 1.0 * 1.25) / 3.0)
        self.assertEqual(len(evaluator.history), 1)

    def test_diverse_pareto_and_tradeoff_summary(self) -> None:
        trials = tuple(
            TrialRecord(
                i,
                {"size": 0.05 + 0.02 * i, "distance": 0.35 + 0.04 * i},
                {"time": 0.5 + 0.3 * i, "comfort": 30.0 + 7.0 * i},
            )
            for i in range(8)
        )
        res = StudyResult(trials)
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


if __name__ == "__main__":
    unittest.main()

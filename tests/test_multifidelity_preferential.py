"""Unit tests for Backend/multifidelity_preferential.py."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_DIR.parent / "Backend"
for _dir in (BACKEND_DIR, TESTS_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from multifidelity_preferential import (  # noqa: E402
    MultiFidelitySurrogateOptimizer,
    PreferentialPairwiseOptimizer,
    _botorch_multifidelity_available,
    _botorch_pairwise_available,
)
from sim_study import ObjectiveSpec, ParameterSpec  # noqa: E402
from test_contextual_integration import restore_real_modules  # noqa: E402


class MultiFidelityAndPreferentialTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = [
            ParameterSpec("gain", 0.0, 1.0),
            ParameterSpec("elevation", -0.5, 0.5),
        ]
        self.objectives = [
            ObjectiveSpec("throughput", 0.0, 10.0, minimize=False),
            ObjectiveSpec("effort", 0.0, 1.0, minimize=True),
        ]

    def test_multifidelity_surrogate_transfers_sim_prior_and_weighs_cost(self) -> None:
        opt = MultiFidelitySurrogateOptimizer(
            self.params,
            self.objectives,
            sim_cost=1.0,
            human_cost=12.0,
            seed=7,
            backend="numpy",
        )
        first = opt.suggest_next(candidate_fidelities=(0.0, 1.0))
        self.assertEqual(first.fidelity, 0.0)
        self.assertAlmostEqual(first.expected_cost, 1.0)

        # Feed 14 low-fidelity simulation points peaking near (gain=0.75, elevation=0.10)
        rng = np.random.default_rng(42)
        for _ in range(14):
            g = float(rng.uniform(0.0, 1.0))
            e = float(rng.uniform(-0.5, 0.5))
            tp = 9.0 - 12.0 * ((g - 0.75) ** 2 + (e - 0.10) ** 2)
            ef = 0.15 + 0.8 * ((g - 0.75) ** 2 + (e - 0.10) ** 2)
            opt.observe({"gain": g, "elevation": e}, {"throughput": max(0.0, tp), "effort": min(1.0, ef)}, fidelity=0.0)

        # Add 2 high-fidelity human trials with a positive offset
        for g, e in ((0.75, 0.10), (0.20, -0.30)):
            tp = 9.4 - 12.0 * ((g - 0.75) ** 2 + (e - 0.10) ** 2)
            ef = 0.12 + 0.8 * ((g - 0.75) ** 2 + (e - 0.10) ** 2)
            opt.observe({"gain": g, "elevation": e}, {"throughput": tp, "effort": ef}, fidelity=1.0)

        means, stds = opt.predict(
            [{"gain": 0.75, "elevation": 0.10}, {"gain": 0.10, "elevation": -0.40}],
            fidelity=1.0,
        )
        self.assertGreater(float(means["throughput"][0]), float(means["throughput"][1]))
        self.assertLess(float(means["effort"][0]), float(means["effort"][1]))
        self.assertTrue(np.all(stds["throughput"] > 0.0))

        nxt = opt.suggest_next(candidate_fidelities=(0.0, 1.0), n_candidates=128)
        self.assertIn(nxt.fidelity, (0.0, 1.0))
        self.assertTrue(0.0 <= nxt.parameters["gain"] <= 1.0)
        self.assertTrue(-0.5 <= nxt.parameters["elevation"] <= 0.5)

    def test_preferential_pairwise_optimizer_recovers_preferred_region(self) -> None:
        pref = PreferentialPairwiseOptimizer(self.params, seed=11, backend="numpy")

        def true_utility(d: dict[str, float]) -> float:
            return -((d["gain"] - 0.80) ** 2 + (d["elevation"] - 0.15) ** 2)

        for _ in range(12):
            a, b = pref.suggest_pair(n_candidates=64)
            if true_utility(a) >= true_utility(b):
                pref.observe_preference(a, b)
            else:
                pref.observe_preference(b, a)

        best = pref.best_design()
        self.assertGreater(true_utility(best), -0.15)

        means, stds = pref.predict_utility(
            [{"gain": 0.80, "elevation": 0.15}, {"gain": 0.05, "elevation": -0.45}]
        )
        self.assertGreater(float(means[0]), float(means[1]))
        self.assertTrue(np.all(stds > 0.0))

    @unittest.skipUnless(_botorch_multifidelity_available(), "requires real BoTorch multifidelity")
    def test_botorch_multifidelity_gp_backend(self) -> None:
        restore_real_modules()
        opt = MultiFidelitySurrogateOptimizer(
            self.params,
            [ObjectiveSpec("throughput", 0.0, 10.0, minimize=False)],
            sim_cost=1.0,
            human_cost=8.0,
            seed=3,
            backend="botorch",
        )
        for g in (0.1, 0.4, 0.7, 0.9):
            opt.observe({"gain": g, "elevation": 0.0}, {"throughput": 8.0 - 10.0 * (g - 0.7) ** 2}, fidelity=0.0)
        for g in (0.2, 0.7):
            opt.observe({"gain": g, "elevation": 0.0}, {"throughput": 8.5 - 10.0 * (g - 0.7) ** 2}, fidelity=1.0)
        means, stds = opt.predict([{"gain": 0.7, "elevation": 0.0}, {"gain": 0.1, "elevation": 0.0}], fidelity=1.0)
        self.assertGreater(float(means["throughput"][0]), float(means["throughput"][1]))
        self.assertTrue(np.all(stds["throughput"] > 0.0))

    @unittest.skipUnless(_botorch_pairwise_available(), "requires real BoTorch pairwise_gp")
    def test_botorch_pairwise_gp_backend(self) -> None:
        restore_real_modules()
        pref = PreferentialPairwiseOptimizer(self.params, seed=5, backend="botorch")
        p_good = {"gain": 0.75, "elevation": 0.10}
        p_mid = {"gain": 0.45, "elevation": -0.10}
        p_bad = {"gain": 0.10, "elevation": -0.40}
        pref.observe_preference(p_good, p_mid)
        pref.observe_preference(p_mid, p_bad)
        pref.observe_preference(p_good, p_bad)
        a, b = pref.suggest_pair(n_candidates=32)
        self.assertNotEqual(a, b)
        best = pref.best_design()
        self.assertAlmostEqual(best["gain"], p_good["gain"], places=9)
        self.assertAlmostEqual(best["elevation"], p_good["elevation"], places=9)

        with mock.patch("botorch.fit.fit_gpytorch_mll", side_effect=RuntimeError("no fit")):
            with self.assertWarnsRegex(RuntimeWarning, "no fit.*NumPy"):
                pref.best_design()

    @unittest.skipUnless(_botorch_pairwise_available(), "requires real BoTorch pairwise_gp")
    def test_seed_decides_the_order_of_the_botorch_pair(self) -> None:
        restore_real_modules()
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        pairs = []
        for global_seed in range(8):
            pref = PreferentialPairwiseOptimizer(self.params[:1], seed=1, backend="botorch")
            for better, worse in ((0.75, 0.45), (0.45, 0.10), (0.75, 0.10)):
                pref.observe_preference({"gain": better}, {"gain": worse})
            np.random.seed(global_seed)
            pairs.append([design["gain"] for design in pref.suggest_pair()])
        np.testing.assert_allclose(pairs, [pairs[0]] * len(pairs), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

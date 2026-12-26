"""Unit tests for interactive_bo.multifidelity_preferential."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("the simulation analysis needs NumPy") from error

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from interactive_bo import Objective, Parameter  # noqa: E402
from interactive_bo.multifidelity_preferential import (  # noqa: E402
    MultiFidelitySurrogateOptimizer,
    PreferentialPairwiseOptimizer,
    _botorch_multifidelity_available,
    _botorch_pairwise_available,
)


class MultiFidelityAndPreferentialTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = [
            Parameter("gain", 0.0, 1.0),
            Parameter("elevation", -0.5, 0.5),
        ]
        self.objectives = [
            Objective("throughput", 0.0, 10.0, minimize=False),
            Objective("effort", 0.0, 1.0, minimize=True),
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
        opt = MultiFidelitySurrogateOptimizer(
            self.params,
            [Objective("throughput", 0.0, 10.0, minimize=False)],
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

        pref.observe_preference(p_good, {"gain": 0.2, "elevation": 0.3})  # new data: the model is fitted again
        with mock.patch("botorch.fit.fit_gpytorch_mll", side_effect=RuntimeError("no fit")):
            with self.assertWarnsRegex(RuntimeWarning, "no fit.*NumPy"):
                pref.best_design()

    @unittest.skipUnless(_botorch_pairwise_available(), "requires real BoTorch pairwise_gp")
    def test_seed_decides_the_order_of_the_botorch_pair(self) -> None:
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

    def test_equal_designs_get_a_similar_utility(self) -> None:
        for backend in ("numpy", "botorch") if _botorch_pairwise_available() else ("numpy",):
            with self.subTest(backend):
                pref = PreferentialPairwiseOptimizer(self.params[:1], seed=1, backend=backend)
                for good in (0.6, 0.8, 0.9):
                    pref.observe_preference({"gain": good}, {"gain": 0.1})
                pref.observe_preference({"gain": 0.6}, {"gain": 0.9})
                designs = [{"gain": 0.1}, {"gain": 0.6}, {"gain": 0.9}]
                bad, first, second = pref.predict_utility(designs)[0]
                before = min(first, second) - bad
                for _ in range(6):
                    pref.observe_tie({"gain": 0.6}, {"gain": 0.9})
                bad, first, second = pref.predict_utility(designs)[0]
                self.assertLess(abs(first - second), 0.2 * (min(first, second) - bad))
                self.assertGreater(min(first, second) - bad, before)  # the rejected design does not look better

    def test_a_skipped_pair_teaches_nothing_and_does_not_come_back(self) -> None:
        for backend in ("numpy", "botorch") if _botorch_pairwise_available() else ("numpy",):
            with self.subTest(backend):
                pref = PreferentialPairwiseOptimizer(self.params, seed=2, backend=backend)
                pref.skip_pair(*pref.suggest_pair())  # possible before the first choice
                pref.observe_preference({"gain": 0.8, "elevation": 0.1}, {"gain": 0.2, "elevation": -0.3})
                before = pref.predict_utility([{"gain": 0.6, "elevation": 0.0}])
                skipped = []
                for _ in range(3):
                    pair = pref.suggest_pair()
                    for other in skipped:  # compared in both orders, as shares of the ranges
                        for a in (pair, pair[::-1]):
                            self.assertGreater(max(abs(x[k] - y[k]) for x, y in zip(a, other) for k in x), 0.099)
                    pref.skip_pair(*pair)
                    skipped.append(pair)
                np.testing.assert_allclose(pref.predict_utility([{"gain": 0.6, "elevation": 0.0}]), before)

    def test_a_refused_comparison_leaves_no_trace(self) -> None:
        pref = PreferentialPairwiseOptimizer(self.params, backend="numpy")
        design = {"gain": 0.5, "elevation": 0.0}
        with self.assertRaisesRegex(ValueError, "distinct"):
            pref.observe_preference(design, dict(design))
        with self.assertRaisesRegex(RuntimeError, "No preference"):
            pref.best_design()

    @unittest.skipUnless(_botorch_pairwise_available(), "requires real BoTorch pairwise_gp")
    def test_predictions_are_repeatable_and_leave_the_global_random_state_alone(self) -> None:
        import torch

        results = []
        for global_seed in range(3):
            pref = PreferentialPairwiseOptimizer(self.params[:1], seed=1, backend="botorch")
            for better, worse in ((0.75, 0.45), (0.45, 0.10), (0.75, 0.10)):
                pref.observe_preference({"gain": better}, {"gain": worse})
            np.random.seed(global_seed)
            torch.manual_seed(global_seed)
            before = np.random.get_state()[1].copy(), torch.get_rng_state()
            results.append(np.concatenate(pref.predict_utility([{"gain": 0.2}, {"gain": 0.7}])))
            pref.best_design()
            np.testing.assert_array_equal(np.random.get_state()[1], before[0])
            self.assertTrue(torch.equal(torch.get_rng_state(), before[1]))
        np.testing.assert_array_equal(results[1:], [results[0]] * 2)

    @unittest.skipUnless(_botorch_multifidelity_available(), "requires real BoTorch multifidelity")
    def test_the_model_is_fitted_once_per_set_of_observations(self) -> None:
        from botorch.fit import fit_gpytorch_mll

        opt = MultiFidelitySurrogateOptimizer(self.params, self.objectives[:1], backend="botorch")
        for gain in (0.1, 0.5, 0.9):
            opt.observe({"gain": gain, "elevation": 0.0}, {"throughput": 9 * gain}, fidelity=0.0)
        with mock.patch("botorch.fit.fit_gpytorch_mll", side_effect=fit_gpytorch_mll) as fit:
            opt.suggest_next()
            opt.predict([{"gain": 0.3, "elevation": 0.0}])
            self.assertEqual(fit.call_count, 1)
            opt.observe({"gain": 0.3, "elevation": 0.1}, {"throughput": 3.0})
            opt.suggest_next()
            self.assertEqual(fit.call_count, 2)


if __name__ == "__main__":
    unittest.main()

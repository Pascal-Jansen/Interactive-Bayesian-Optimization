"""Next trials from simulated and human data together, and from pairwise preferences.

A script calls these optimizers directly; they are not optimizers of the iBO server. They need NumPy
(``pip install "./Python[simulation]"``). Where torch and BoTorch are installed, they use its models
(``SingleTaskMultiFidelityGP``, ``PairwiseGP`` with ``AnalyticExpectedUtilityOfBestOption``), otherwise a NumPy
surrogate.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import warnings
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .client import Objective, Parameter
from .sim_runner import finite_number
from .sim_study import check_space


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * (1.0 + erf_vec(z / math.sqrt(2.0)))


def _warn_numpy_fallback(error: Exception) -> None:
    warnings.warn(
        f"BoTorch failed ({type(error).__name__}: {error}); this call uses the NumPy surrogate.",
        RuntimeWarning,
        stacklevel=3,
    )


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed torch and NumPy's global generator (PairwiseGP draws from both) and restore their states afterwards."""
    from botorch.utils.sampling import manual_seed

    state = np.random.get_state()
    np.random.seed(seed % 2**32)
    try:
        with manual_seed(seed):
            yield
    finally:
        np.random.set_state(state)


def _botorch_multifidelity_available() -> bool:
    try:
        import torch  # noqa: F401
        from botorch.fit import fit_gpytorch_mll  # noqa: F401
        from botorch.models import SingleTaskMultiFidelityGP  # noqa: F401

        return True
    except Exception:
        return False


def _botorch_pairwise_available() -> bool:
    try:
        import torch  # noqa: F401
        from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption  # noqa: F401
        from botorch.fit import fit_gpytorch_mll  # noqa: F401
        from botorch.models.pairwise_gp import (  # noqa: F401
            PairwiseGP,
            PairwiseLaplaceMarginalLogLikelihood,
        )

        return True
    except Exception:
        return False


@dataclass(frozen=True)
class MultiFidelityObservation:
    """One evaluated design at fidelity ``s`` in ``[0, 1]`` (``0`` = simulation, ``1`` = human)."""

    parameters: Dict[str, float]
    objectives: Dict[str, float]
    fidelity: float


@dataclass(frozen=True)
class MultiFidelitySuggestion:
    """Cost-aware next design and target fidelity proposed by ``MultiFidelitySurrogateOptimizer``."""

    parameters: Dict[str, float]
    fidelity: float
    acquisition_value: float
    expected_cost: float


class MultiFidelitySurrogateOptimizer:
    """Joint multi-fidelity surrogate bridging low-cost simulation and high-cost human trials.

    Uses BoTorch ``SingleTaskMultiFidelityGP`` when available and otherwise a NumPy GP with a
    fixed product kernel over design and fidelity. Designs are ranked by expected improvement
    at full fidelity, multiplied by a fidelity factor and divided by cost.
    """

    def __init__(
        self,
        parameters: Sequence[Parameter],
        objectives: Sequence[Objective],
        *,
        sim_cost: float = 1.0,
        human_cost: float = 10.0,
        seed: int = 0,
        backend: str = "auto",
    ) -> None:
        check_space(parameters, "parameters")
        check_space(objectives, "objectives")
        c_sim = finite_number(sim_cost, "sim_cost")
        c_hum = finite_number(human_cost, "human_cost")
        if c_sim <= 0.0 or c_hum < c_sim:
            raise ValueError("Require 0 < sim_cost <= human_cost")
        if backend not in ("auto", "botorch", "numpy"):
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'botorch', or 'numpy'")
        if backend == "botorch" and not _botorch_multifidelity_available():
            raise RuntimeError("BoTorch multi-fidelity modules are not installed in this environment")

        self.parameters = tuple(parameters)
        self.objectives = tuple(objectives)
        self.sim_cost = c_sim
        self.human_cost = c_hum
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.use_botorch = (
            _botorch_multifidelity_available() if backend == "auto" else (backend == "botorch")
        )
        self.observations: List[MultiFidelityObservation] = []
        self._fitted: Optional[Tuple[List[MultiFidelityObservation], Any]] = None  # the data and its BoTorch model

    def cost_of_fidelity(self, fidelity: float) -> float:
        s = finite_number(fidelity, "fidelity")
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"fidelity must lie in [0, 1], got {s}")
        return self.sim_cost + (self.human_cost - self.sim_cost) * s

    def _to_unit(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array(
            [
                np.clip((float(params[p.key]) - p.low) / max(p.high - p.low, 1e-12), 0.0, 1.0)
                for p in self.parameters
            ],
            dtype=np.float64,
        )

    def _from_unit(self, x_unit: np.ndarray) -> Dict[str, float]:
        return {
            p.key: float(p.low + np.clip(x_unit[i], 0.0, 1.0) * (p.high - p.low))
            for i, p in enumerate(self.parameters)
        }

    def _oriented_unit_y(self, obs: MultiFidelityObservation) -> np.ndarray:
        vals = np.empty(len(self.objectives), dtype=np.float64)
        for j, obj in enumerate(self.objectives):
            raw = (float(obs.objectives[obj.key]) - obj.low) / max(obj.high - obj.low, 1e-12)
            vals[j] = 1.0 - raw if obj.minimize else raw
        return vals

    def observe(
        self,
        parameters: Mapping[str, float],
        objectives: Mapping[str, float],
        *,
        fidelity: float = 1.0,
    ) -> None:
        """Record an observation at ``fidelity`` in ``[0, 1]``."""
        s = finite_number(fidelity, "fidelity")
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"fidelity must lie in [0, 1], got {s}")
        clean_p = {p.key: finite_number(parameters[p.key], p.key) for p in self.parameters}
        clean_o = {o.key: finite_number(objectives[o.key], o.key) for o in self.objectives}
        self.observations.append(MultiFidelityObservation(clean_p, clean_o, s))

    def _predict_oriented_numpy(
        self, x_query: np.ndarray, s_query: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_obs = len(self.observations)
        n_q = x_query.shape[0]
        m = len(self.objectives)
        if n_obs == 0:
            return np.full((n_q, m), 0.5, dtype=np.float64), np.ones((n_q, m), dtype=np.float64)

        x_train = np.vstack([self._to_unit(o.parameters) for o in self.observations])
        s_train = np.array([o.fidelity for o in self.observations], dtype=np.float64)
        y_train = np.vstack([self._oriented_unit_y(o) for o in self.observations])

        d = max(len(self.parameters), 1)
        ls_x = 0.35 * math.sqrt(float(d))
        ls_s = 0.65

        def _kernel(xa: np.ndarray, sa: np.ndarray, xb: np.ndarray, sb: np.ndarray) -> np.ndarray:
            dx2 = np.sum(((xa[:, None, :] - xb[None, :, :]) / ls_x) ** 2, axis=-1)
            ds2 = ((sa[:, None] - sb[None, :]) / ls_s) ** 2
            return np.exp(-0.5 * dx2) * np.exp(-0.5 * ds2)

        k_tt = _kernel(x_train, s_train, x_train, s_train)
        noise = np.where(s_train >= 0.99, 1e-3, 4e-3)
        k_tt = k_tt + np.diag(noise)
        chol = np.linalg.cholesky(k_tt)
        k_tq = _kernel(x_train, s_train, x_query, s_query)
        v = np.linalg.solve(chol, k_tq)
        var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-9)
        std = np.sqrt(var)

        means = np.empty((n_q, m), dtype=np.float64)
        stds = np.empty((n_q, m), dtype=np.float64)
        for j in range(m):
            y_mean = float(np.mean(y_train[:, j]))
            y_std = max(float(np.std(y_train[:, j])), 0.1)
            y_cent = (y_train[:, j] - y_mean) / y_std
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_cent))
            means[:, j] = y_mean + y_std * (k_tq.T @ alpha)
            stds[:, j] = y_std * std
        return means, stds

    def _botorch_model(self) -> Any:
        """The BoTorch model of the current observations, fitted once per set of observations."""
        if self._fitted is not None and self._fitted[0] == self.observations:
            return self._fitted[1]
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskMultiFidelityGP
        from botorch.models.model_list_gp_regression import ModelListGP
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

        x_train = torch.tensor(
            np.vstack([np.append(self._to_unit(o.parameters), o.fidelity) for o in self.observations]),
            dtype=torch.double,
        )
        y_train = torch.tensor(np.vstack([self._oriented_unit_y(o) for o in self.observations]), dtype=torch.double)
        fidelity_column = [len(self.parameters)]
        with _seeded(self.seed):
            if len(self.objectives) == 1:
                model = SingleTaskMultiFidelityGP(x_train, y_train, data_fidelities=fidelity_column)
                mll = ExactMarginalLogLikelihood(model.likelihood, model)
            else:
                model = ModelListGP(*[
                    SingleTaskMultiFidelityGP(x_train, y_train[:, j : j + 1], data_fidelities=fidelity_column)
                    for j in range(len(self.objectives))
                ])
                mll = SumMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)
        self._fitted = (list(self.observations), model)
        return model

    def _predict_oriented_botorch(
        self, x_query: np.ndarray, s_query: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(self.observations) < 2:
            return self._predict_oriented_numpy(x_query, s_query)
        try:
            import torch

            model = self._botorch_model()
            with torch.no_grad():
                post = model.posterior(torch.tensor(np.column_stack([x_query, s_query]), dtype=torch.double))
                shape = (x_query.shape[0], len(self.objectives))
                mean = post.mean.cpu().numpy().reshape(shape)
                std = np.sqrt(np.maximum(post.variance.cpu().numpy().reshape(shape), 1e-9))
            return mean, std
        except Exception as error:
            _warn_numpy_fallback(error)
            return self._predict_oriented_numpy(x_query, s_query)

    def predict(
        self,
        candidates: Sequence[Mapping[str, float]],
        *,
        fidelity: float = 1.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Predict posterior ``(means, stds)`` in original objective units at ``fidelity``."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        s = finite_number(fidelity, "fidelity")
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"fidelity must lie in [0, 1], got {s}")

        x_q = np.vstack([self._to_unit(c) for c in candidates])
        s_q = np.full(len(candidates), s, dtype=np.float64)
        mean_u, std_u = (
            self._predict_oriented_botorch(x_q, s_q)
            if self.use_botorch
            else self._predict_oriented_numpy(x_q, s_q)
        )

        means_out: Dict[str, np.ndarray] = {}
        stds_out: Dict[str, np.ndarray] = {}
        for j, obj in enumerate(self.objectives):
            span = obj.high - obj.low
            unoriented = 1.0 - mean_u[:, j] if obj.minimize else mean_u[:, j]
            means_out[obj.key] = obj.low + span * unoriented
            stds_out[obj.key] = span * std_u[:, j]
        return means_out, stds_out

    def suggest_next(
        self,
        *,
        candidate_fidelities: Sequence[float] = (0.0, 1.0),
        n_candidates: int = 256,
    ) -> MultiFidelitySuggestion:
        """Propose the next ``(parameters, fidelity)`` maximizing high-fidelity gain per unit cost."""
        if not candidate_fidelities:
            raise ValueError("candidate_fidelities must be non-empty")
        fids = [float(finite_number(f, "fidelity")) for f in candidate_fidelities]
        if any(f < 0.0 or f > 1.0 for f in fids):
            raise ValueError("All candidate_fidelities must lie in [0, 1]")

        d = len(self.parameters)
        m = len(self.objectives)
        if len(self.observations) == 0:
            x0 = self.rng.uniform(0.0, 1.0, size=d)
            f0 = min(fids)
            return MultiFidelitySuggestion(
                parameters=self._from_unit(x0),
                fidelity=f0,
                acquisition_value=1.0 / self.cost_of_fidelity(f0),
                expected_cost=self.cost_of_fidelity(f0),
            )

        # A random weighted sum of the objectives per suggestion, so that repeated calls explore different trade-offs.
        raw_w = self.rng.exponential(scale=1.0, size=m)
        weights = raw_w / np.sum(raw_w)

        y_obs = np.vstack([self._oriented_unit_y(o) for o in self.observations])
        scalar_obs = y_obs @ weights
        best_so_far = float(np.max(scalar_obs))

        x_pool = self.rng.uniform(0.0, 1.0, size=(max(int(n_candidates), 16), d))
        s_hf = np.ones(len(x_pool), dtype=np.float64)
        mean_hf, std_hf = (
            self._predict_oriented_botorch(x_pool, s_hf)
            if self.use_botorch
            else self._predict_oriented_numpy(x_pool, s_hf)
        )
        mu_hf = mean_hf @ weights
        sigma_hf = np.maximum(np.sqrt((std_hf**2) @ (weights**2)), 1e-6)
        z = (mu_hf - best_so_far - 0.01) / sigma_hf
        ei_hf = sigma_hf * (z * _norm_cdf(z) + _norm_pdf(z))

        best_score = -1.0
        best_x = x_pool[0]
        best_fid = fids[0]
        for fid in fids:
            s_vec = np.full(len(x_pool), fid, dtype=np.float64)
            _, std_f = (
                self._predict_oriented_botorch(x_pool, s_vec)
                if self.use_botorch
                else self._predict_oriented_numpy(x_pool, s_vec)
            )
            sigma_f = np.maximum(np.sqrt((std_f**2) @ (weights**2)), 1e-6)
            # Fidelity correlation discount: querying s < 1 yields partial variance reduction on s = 1
            corr = math.exp(-0.5 * ((1.0 - fid) / 0.65) ** 2)
            info_factor = corr * np.clip(sigma_f / (sigma_hf + 1e-6), 0.15, 1.25)
            cost = self.cost_of_fidelity(fid)
            score_vec = (ei_hf * info_factor) / cost
            idx = int(np.argmax(score_vec))
            if float(score_vec[idx]) > best_score:
                best_score = float(score_vec[idx])
                best_x = x_pool[idx]
                best_fid = fid

        return MultiFidelitySuggestion(
            parameters=self._from_unit(best_x),
            fidelity=best_fid,
            acquisition_value=max(best_score, 0.0),
            expected_cost=self.cost_of_fidelity(best_fid),
        )


class PreferentialPairwiseOptimizer:
    """Human-in-the-loop pairwise A/B preference optimizer that asks which of two designs is better.

    Dispatches to BoTorch ``PairwiseGP`` + ``AnalyticExpectedUtilityOfBestOption`` when
    available, and falls back to an exact Laplace-approximated Probit GP with analytic
    Expected Utility of Best Option (EUBO) in pure NumPy.
    """

    def __init__(
        self,
        parameters: Sequence[Parameter],
        *,
        seed: int = 0,
        backend: str = "auto",
    ) -> None:
        check_space(parameters, "parameters")
        if backend not in ("auto", "botorch", "numpy"):
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'botorch', or 'numpy'")
        if backend == "botorch" and not _botorch_pairwise_available():
            raise RuntimeError("BoTorch pairwise preference modules are not installed")

        self.parameters = tuple(parameters)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.use_botorch = (
            _botorch_pairwise_available() if backend == "auto" else (backend == "botorch")
        )
        self._points_unit: List[np.ndarray] = []
        self._comparisons: List[Tuple[int, int]] = []
        self._ties: List[Tuple[int, int]] = []
        self._skipped: List[np.ndarray] = []
        self._fitted: Optional[Tuple[int, Any]] = None  # number of comparisons and their BoTorch model

    def _to_unit(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array(
            [
                np.clip((float(params[p.key]) - p.low) / max(p.high - p.low, 1e-12), 0.0, 1.0)
                for p in self.parameters
            ],
            dtype=np.float64,
        )

    def _from_unit(self, x_unit: np.ndarray) -> Dict[str, float]:
        return {
            p.key: float(p.low + np.clip(x_unit[i], 0.0, 1.0) * (p.high - p.low))
            for i, p in enumerate(self.parameters)
        }

    def _register_point(self, x_u: np.ndarray) -> int:
        for idx, existing in enumerate(self._points_unit):
            if float(np.linalg.norm(existing - x_u)) <= 1e-9:
                return idx
        self._points_unit.append(x_u.copy())
        return len(self._points_unit) - 1

    def observe_preference(
        self,
        preferred: Mapping[str, float],
        rejected: Mapping[str, float],
    ) -> None:
        """Record that a participant preferred ``preferred`` over ``rejected``."""
        self._comparisons.append(self._register_pair(preferred, rejected))

    def observe_tie(self, first: Mapping[str, float], second: Mapping[str, float]) -> None:
        """Record that both designs are equally good for a participant: one vote for each."""
        a, b = self._register_pair(first, second)
        self._ties += [(a, b), (b, a)]

    def skip_pair(self, first: Mapping[str, float], second: Mapping[str, float]) -> None:
        """Record that a participant cannot decide. The model learns nothing, and similar pairs are not proposed again."""
        self._skipped.append(np.stack([self._to_unit(first), self._to_unit(second)]))

    def _register_pair(self, first: Mapping[str, float], second: Mapping[str, float]) -> Tuple[int, int]:
        a, b = self._to_unit(first), self._to_unit(second)
        if float(np.linalg.norm(a - b)) <= 1e-9:
            raise ValueError("The two designs must be distinct")
        return self._register_point(a), self._register_point(b)

    def _was_skipped(self, xa: np.ndarray, xb: np.ndarray) -> bool:
        """Whether both designs are within a tenth of the range of a skipped pair, in either order."""
        pair = np.stack([xa, xb])
        return any(min(np.abs(pair - s).max(), np.abs(pair[::-1] - s).max()) < 0.1 for s in self._skipped)

    def _rbf_kernel(self, xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
        ls = 0.30 * math.sqrt(float(max(len(self.parameters), 1)))
        d2 = np.sum(((xa[:, None, :] - xb[None, :, :]) / ls) ** 2, axis=-1)
        return np.exp(-0.5 * d2)

    def _laplace_posterior_numpy(
        self, x_query: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_q = x_query.shape[0]
        if not self._points_unit or not self._comparisons:
            k_qq = self._rbf_kernel(x_query, x_query) + 1e-6 * np.eye(n_q)
            return np.zeros(n_q, dtype=np.float64), k_qq

        x_train = np.vstack(self._points_unit)
        n = x_train.shape[0]
        k_tt = self._rbf_kernel(x_train, x_train) + 1e-4 * np.eye(n)
        k_inv = np.linalg.inv(k_tt)

        f = np.zeros(n, dtype=np.float64)
        scale = 1.0 / math.sqrt(2.0)

        for _ in range(25):
            grad = -k_inv @ f
            hess = k_inv.copy()
            for w, l in self._comparisons + self._ties:
                z = (f[w] - f[l]) * scale
                cdf = max(float(_norm_cdf(np.array([z]))[0]), 1e-9)
                pdf = float(_norm_pdf(np.array([z]))[0])
                r = (pdf / cdf) * scale
                c = (pdf / cdf) * (z * scale + r) * scale
                grad[w] += r
                grad[l] -= r
                hess[w, w] += c
                hess[l, l] += c
                hess[w, l] -= c
                hess[l, w] -= c
            step = np.linalg.solve(hess + 1e-6 * np.eye(n), grad)
            f = f + step
            if float(np.linalg.norm(step)) < 1e-7:
                break

        # Final precision W at mode f
        w_mat = np.zeros((n, n), dtype=np.float64)
        for w, l in self._comparisons + self._ties:
            z = (f[w] - f[l]) * scale
            cdf = max(float(_norm_cdf(np.array([z]))[0]), 1e-9)
            pdf = float(_norm_pdf(np.array([z]))[0])
            r = (pdf / cdf) * scale
            c = max((pdf / cdf) * (z * scale + r) * scale, 0.0)
            w_mat[w, w] += c
            w_mat[l, l] += c
            w_mat[w, l] -= c
            w_mat[l, w] -= c

        k_tq = self._rbf_kernel(x_train, x_query)
        k_qq = self._rbf_kernel(x_query, x_query)
        mean_q = k_tq.T @ (k_inv @ f)
        # Posterior covariance: K_qq - K_qt (K + W^-1)^-1 K_tq == K_qq - K_qt K^-1 (K^-1 + W)^-1 W K_tq + ...
        post_train_cov = np.linalg.inv(k_inv + w_mat + 1e-8 * np.eye(n))
        a = k_inv @ k_tq
        cov_q = k_qq - k_tq.T @ a + a.T @ post_train_cov @ a
        cov_q = 0.5 * (cov_q + cov_q.T) + 1e-8 * np.eye(n_q)
        return mean_q, cov_q

    def _botorch_model(self) -> Any:
        """The BoTorch model of the current comparisons, fitted once per set of comparisons."""
        observed = len(self._comparisons) + len(self._ties)
        if self._fitted is not None and self._fitted[0] == observed:
            return self._fitted[1]
        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood

        points = torch.tensor(np.vstack(self._points_unit), dtype=torch.double)
        with _seeded(self.seed):
            model = PairwiseGP(points, torch.tensor(self._comparisons, dtype=torch.long))
            fit_gpytorch_mll(PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model))
            if self._ties:  # added after the fit, which would take opposite votes for noise and flatten the model
                model.set_train_data(points, torch.tensor(self._comparisons + self._ties, dtype=torch.long))
        self._fitted = (observed, model)
        return model

    def predict_utility(
        self, candidates: Sequence[Mapping[str, float]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return latent utility posterior ``(mean, std)`` over ``candidates``."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        x_q = np.vstack([self._to_unit(c) for c in candidates])

        if self.use_botorch and self._points_unit and self._comparisons:
            try:
                import torch

                model = self._botorch_model()
                with _seeded(self.seed), torch.no_grad():
                    post = model.posterior(torch.tensor(x_q, dtype=torch.double))
                    mean = post.mean.cpu().numpy().reshape(-1)
                    std = np.sqrt(np.maximum(post.variance.cpu().numpy().reshape(-1), 1e-9))
                return mean, std
            except Exception as error:
                _warn_numpy_fallback(error)

        mean_np, cov_np = self._laplace_posterior_numpy(x_q)
        std_np = np.sqrt(np.maximum(np.diag(cov_np), 1e-9))
        return mean_np, std_np

    def best_design(self) -> Dict[str, float]:
        """Return the observed design with highest posterior expected utility."""
        if not self._points_unit:
            raise RuntimeError("No preference comparisons observed yet")
        cands = [self._from_unit(x) for x in self._points_unit]
        means, _ = self.predict_utility(cands)
        return cands[int(np.argmax(means))]

    def suggest_pair(
        self, *, n_candidates: int = 128
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Propose a duel ``(design_a, design_b)`` maximizing Expected Utility of Best Option (EUBO)."""
        d = len(self.parameters)
        if not self._points_unit or not self._comparisons:
            xa = self.rng.uniform(0.0, 1.0, size=d)
            xb = self.rng.uniform(0.0, 1.0, size=d)
            if float(np.linalg.norm(xa - xb)) < 1e-3:
                xb = np.clip(xa + 0.25, 0.0, 1.0)
            return self._from_unit(xa), self._from_unit(xb)

        if self.use_botorch:
            try:
                import torch
                from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
                from botorch.optim import optimize_acqf

                model = self._botorch_model()
                with _seeded(int(self.rng.integers(2**31))):
                    pairs, values = optimize_acqf(
                        acq_function=AnalyticExpectedUtilityOfBestOption(pref_model=model),
                        bounds=torch.tensor([[0.0] * d, [1.0] * d], dtype=torch.double),
                        q=2,
                        num_restarts=4,
                        raw_samples=64,
                        return_best_only=False,
                    )
                for i in values.argsort(descending=True):
                    xa, xb = pairs[i].detach().cpu().numpy()
                    if float(np.linalg.norm(xa - xb)) > 1e-5 and not self._was_skipped(xa, xb):
                        return self._from_unit(xa), self._from_unit(xb)
            except Exception as error:
                _warn_numpy_fallback(error)

        # Analytic bivariate EUBO over anchor (incumbent / top Thompson draws) vs candidate pool
        pool = np.vstack(
            [np.vstack(self._points_unit), self.rng.uniform(0.0, 1.0, size=(max(n_candidates, 16), d))]
        )
        means, cov = self._laplace_posterior_numpy(pool)
        n_obs = len(self._points_unit)
        anchor_idx = int(np.argmax(means[:n_obs]))

        best_challenger = -1
        best_eubo = -1e18
        mu_a = float(means[anchor_idx])
        var_a = float(cov[anchor_idx, anchor_idx])

        for j in range(len(pool)):
            if float(np.linalg.norm(pool[j] - pool[anchor_idx])) <= 1e-4 or self._was_skipped(pool[anchor_idx], pool[j]):
                continue
            mu_b = float(means[j])
            var_b = float(cov[j, j])
            cov_ab = float(cov[anchor_idx, j])
            sigma_diff = math.sqrt(max(var_a + var_b - 2.0 * cov_ab, 1e-9))
            delta = mu_b - mu_a
            z = np.array([delta / sigma_diff], dtype=np.float64)
            # E[max(f_a, f_b)] = mu_a + delta * Phi(z) + sigma_diff * phi(z)
            eubo = mu_a + delta * float(_norm_cdf(z)[0]) + sigma_diff * float(_norm_pdf(z)[0])
            if eubo > best_eubo:
                best_eubo = eubo
                best_challenger = j

        if best_challenger < 0:
            challenger_x = np.clip(pool[anchor_idx] + 0.2, 0.0, 1.0)
        else:
            challenger_x = pool[best_challenger]
        return self._from_unit(pool[anchor_idx]), self._from_unit(challenger_x)

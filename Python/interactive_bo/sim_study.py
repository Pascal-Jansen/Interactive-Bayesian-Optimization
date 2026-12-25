"""Analysis of finished studies: diverse Pareto designs, parameter trade-offs and sim-to-real calibration.

Needs NumPy (``pip install "./Python[simulation]"``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np

from .client import Objective, Parameter
from .sim_runner import Evaluator, finite_number


def check_space(items: Sequence[Union[Parameter, Objective]], label: str) -> None:
    """Refuse missing or duplicate keys and bounds that are not finite with low < high."""
    if not items:
        raise ValueError(f"{label} must be non-empty")
    keys = [item.key for item in items]
    if any(not isinstance(key, str) or not key.strip() for key in keys) or len(set(keys)) != len(keys):
        raise ValueError(f"{label} need unique, non-empty keys, got {keys}")
    for item in items:
        low, high = finite_number(item.low, f"'{item.key}' low"), finite_number(item.high, f"'{item.key}' high")
        if high <= low:
            raise ValueError(f"'{item.key}' needs low < high, got ({low}, {high})")


@dataclass(frozen=True)
class TrialRecord:
    """Completed evaluation record storing design parameters and objective outcomes."""

    iteration: int
    parameters: Dict[str, float]
    objectives: Dict[str, float]


@dataclass(frozen=True)
class StudyResult:
    """Completed study trace supporting exact non-dominated Pareto extraction."""

    trials: Tuple[TrialRecord, ...]

    @classmethod
    def from_history(cls, history: Sequence[Mapping[str, Any]]) -> StudyResult:
        """The result of a study from the history that ``run_study`` and the simulation runners return."""
        return cls(tuple(TrialRecord(h["iteration"], dict(h["parameters"]), dict(h["objectives"])) for h in history))

    def pareto_trials(self, objectives: Sequence[Objective]) -> Tuple[TrialRecord, ...]:
        """Return the non-dominated subset of ``trials`` with respect to ``objectives``."""
        if not self.trials or not objectives:
            return ()
        n = len(self.trials)
        m = len(objectives)
        scores = np.empty((n, m), dtype=np.float64)
        for j, obj in enumerate(objectives):
            sign = -1.0 if obj.minimize else 1.0
            for i, tr in enumerate(self.trials):
                scores[i, j] = sign * float(tr.objectives[obj.key])

        keep: List[TrialRecord] = []
        for i in range(n):
            dominated = False
            for k in range(n):
                if i == k:
                    continue
                if np.all(scores[k] >= scores[i] - 1e-12) and np.any(scores[k] > scores[i] + 1e-12):
                    dominated = True
                    break
            if not dominated:
                keep.append(self.trials[i])
        return tuple(keep)




def select_diverse_pareto_designs(
    result: StudyResult,
    objectives: Sequence[Objective],
    *,
    k: int = 3,
) -> Tuple[TrialRecord, ...]:
    """Select up to ``k`` well-spread non-dominated designs in normalized objective space."""
    if isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer >= 1")
    front = result.pareto_trials(objectives)
    if len(front) <= k:
        return front

    coords = np.zeros((len(front), len(objectives)), dtype=np.float64)
    for m, obj in enumerate(objectives):
        span = max(obj.high - obj.low, 1e-12)
        for i, tr in enumerate(front):
            norm = (tr.objectives[obj.key] - obj.low) / span
            coords[i, m] = 1.0 - norm if obj.minimize else norm

    selected: List[int] = []
    for m in range(len(objectives)):
        if len(selected) >= k:
            break
        best_idx = int(np.argmax(coords[:, m]))
        if best_idx not in selected:
            selected.append(best_idx)

    if not selected:
        selected.append(0)

    while len(selected) < k:
        best_cand = -1
        best_min_dist = -1.0
        for idx in range(len(front)):
            if idx in selected:
                continue
            min_d = min(float(np.linalg.norm(coords[idx] - coords[s])) for s in selected)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_cand = idx
        if best_cand < 0:
            break
        selected.append(best_cand)

    return tuple(front[i] for i in selected)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = _rankdata(x) - np.mean(_rankdata(x))
    ry = _rankdata(y) - np.mean(_rankdata(y))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return 0.0 if denom <= 1e-12 else float(np.dot(rx, ry) / denom)


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
                continue
            if abs(dx) <= 1e-12:
                ties_x += 1
            elif abs(dy) <= 1e-12:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    # No agreement can be shown when one side has the same value everywhere.
    return 0.0 if denom <= 1e-12 else float((concordant - discordant) / denom)


def summarize_parameter_tradeoffs(
    result: StudyResult,
    parameters: Sequence[Parameter],
    objectives: Sequence[Objective],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute Spearman rank correlation and normalized linear slope for each parameter-objective pair."""
    if len(result.trials) < 2:
        raise ValueError("At least two trials are required to summarize parameter trade-offs")

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for p in parameters:
        p_span = max(p.high - p.low, 1e-12)
        px = np.array([(t.parameters[p.key] - p.low) / p_span for t in result.trials], dtype=np.float64)
        px_centered = px - np.mean(px)
        p_var = float(np.dot(px_centered, px_centered))
        per_obj: Dict[str, Dict[str, float]] = {}

        for o in objectives:
            o_span = max(o.high - o.low, 1e-12)
            oy = np.array([(t.objectives[o.key] - o.low) / o_span for t in result.trials], dtype=np.float64)
            oy_centered = oy - np.mean(oy)
            slope = 0.0 if p_var <= 1e-12 else float(np.dot(px_centered, oy_centered) / p_var)
            per_obj[o.key] = {
                "spearman_r": _spearman_corr(px, oy),
                "normalized_slope": slope,
            }
        summary[p.key] = per_obj
    return summary


@dataclass(frozen=True)
class ObjectiveTransferMetrics:
    """Simulation-to-physical discrepancy statistics for one scalar objective."""

    mae: float
    rmse: float
    normalized_mae: float
    bias: float
    kendall_tau: float


@dataclass(frozen=True)
class SimToRealReport:
    """Validation report comparing in-silico predictions against physical measurements."""

    per_objective: Dict[str, ObjectiveTransferMetrics]
    pareto_preservation_rate: float
    needs_recalibration: bool


class SimToRealCalibrator:
    """Quantify Sim-to-Real transfer gaps and fit a regularized affine + parameter residual calibrator."""

    def __init__(
        self,
        parameters: Sequence[Parameter],
        objectives: Sequence[Objective],
        *,
        ridge_lambda: float = 0.25,
    ) -> None:
        check_space(parameters, "parameters")
        check_space(objectives, "objectives")
        lam = finite_number(ridge_lambda, "ridge_lambda")
        if lam <= 0.0:
            raise ValueError("ridge_lambda must be positive")
        self.parameters = tuple(parameters)
        self.objectives = tuple(objectives)
        self.ridge_lambda = lam
        self._weights: Dict[str, np.ndarray] = {}

    def _normalize_params(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array(
            [(float(params[p.key]) - p.low) / max(p.high - p.low, 1e-12) for p in self.parameters],
            dtype=np.float64,
        )

    def evaluate_gap(
        self,
        paired_observations: Sequence[Tuple[Mapping[str, float], Mapping[str, float], Mapping[str, float]]],
        *,
        max_normalized_mae: float = 0.15,
        min_kendall_tau: float = 0.50,
    ) -> SimToRealReport:
        """Compare paired ``(parameters, sim_objectives, real_objectives)`` observations."""
        if not paired_observations:
            raise ValueError("paired_observations must be non-empty")

        per_obj: Dict[str, ObjectiveTransferMetrics] = {}
        recalibrate = False

        for obj in self.objectives:
            span = max(obj.high - obj.low, 1e-12)
            y_sim = np.array([float(s[obj.key]) for _, s, _ in paired_observations], dtype=np.float64)
            y_real = np.array([float(r[obj.key]) for _, _, r in paired_observations], dtype=np.float64)
            diff = y_real - y_sim
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff**2)))
            nmae = mae / span
            bias = float(np.mean(diff))
            tau = _kendall_tau(y_sim, y_real)
            per_obj[obj.key] = ObjectiveTransferMetrics(
                mae=mae,
                rmse=rmse,
                normalized_mae=nmae,
                bias=bias,
                kendall_tau=tau,
            )
            if nmae > max_normalized_mae or (len(paired_observations) >= 3 and tau < min_kendall_tau):
                recalibrate = True

        sim_trials = tuple(
            TrialRecord(i, dict(p), {o.key: float(s[o.key]) for o in self.objectives})
            for i, (p, s, _) in enumerate(paired_observations)
        )
        real_trials = tuple(
            TrialRecord(i, dict(p), {o.key: float(r[o.key]) for o in self.objectives})
            for i, (p, _, r) in enumerate(paired_observations)
        )
        sim_front_ids = {t.iteration for t in StudyResult(sim_trials).pareto_trials(self.objectives)}
        real_front_ids = {t.iteration for t in StudyResult(real_trials).pareto_trials(self.objectives)}
        preserved = (
            1.0
            if not sim_front_ids
            else len(sim_front_ids.intersection(real_front_ids)) / float(len(sim_front_ids))
        )

        return SimToRealReport(
            per_objective=per_obj,
            pareto_preservation_rate=preserved,
            needs_recalibration=recalibrate,
        )

    def fit(
        self,
        paired_observations: Sequence[Tuple[Mapping[str, float], Mapping[str, float], Mapping[str, float]]],
    ) -> SimToRealCalibrator:
        """Fit ridge-regularized discrepancy correction ``y_real ~= y_sim + delta_alpha * y_sim + beta + w . x``."""
        if not paired_observations:
            raise ValueError("paired_observations must be non-empty")

        n = len(paired_observations)
        d = len(self.parameters)
        x_norm = np.vstack([self._normalize_params(p) for p, _, _ in paired_observations])

        self._weights.clear()
        for obj in self.objectives:
            y_sim = np.array([float(s[obj.key]) for _, s, _ in paired_observations], dtype=np.float64)
            y_real = np.array([float(r[obj.key]) for _, _, r in paired_observations], dtype=np.float64)
            residual = y_real - y_sim
            span = max(obj.high - obj.low, 1e-12)
            y_sim_norm = (y_sim - obj.low) / span
            phi = np.column_stack((np.ones(n), y_sim_norm, x_norm))
            reg = np.diag([1e-6, self.ridge_lambda] + [self.ridge_lambda] * d)
            theta = np.linalg.solve(phi.T @ phi + reg, phi.T @ residual)
            self._weights[obj.key] = theta
        return self

    def predict(
        self,
        parameters: Mapping[str, float],
        sim_objectives: Mapping[str, float],
        *,
        clamp_to_bounds: bool = True,
    ) -> Dict[str, float]:
        """Apply fitted Sim-to-Real correction to raw simulated objectives."""
        if not self._weights:
            raise RuntimeError("Call fit() before predict()")
        x_norm = self._normalize_params(parameters)
        corrected: Dict[str, float] = {}
        for obj in self.objectives:
            y_s = finite_number(sim_objectives[obj.key], obj.key)
            span = max(obj.high - obj.low, 1e-12)
            y_s_norm = (y_s - obj.low) / span
            feat = np.concatenate(([1.0, y_s_norm], x_norm))
            y_hat = y_s + float(np.dot(self._weights[obj.key], feat))
            if clamp_to_bounds:
                y_hat = min(obj.high, max(obj.low, y_hat))
            corrected[obj.key] = y_hat
        return corrected

    def wrap_evaluator(
        self,
        sim_evaluator: Evaluator,
        *,
        clamp_to_bounds: bool = True,
    ) -> Evaluator:
        """Return a recalibrated ``Evaluator`` wrapping ``sim_evaluator``."""
        if not self._weights:
            raise RuntimeError("Call fit() before wrap_evaluator()")

        def _calibrated(params: Dict[str, float]) -> Mapping[str, float]:
            raw_sim = sim_evaluator(params)
            return self.predict(params, raw_sim, clamp_to_bounds=clamp_to_bounds)

        return _calibrated

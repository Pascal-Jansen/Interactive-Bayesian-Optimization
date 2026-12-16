"""Standard-library simulation and sim-to-human protocol helpers for ``interactive_bo``.

Runs multi-condition simulation rollouts and simulation-warm-started human-in-the-loop
sessions over the open iBO v1 TCP protocol without requiring PyTorch or NumPy on the client.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from .client import DEFAULT_HOST, DEFAULT_PORT, IboClient, Objective, Study


@dataclass(frozen=True)
class SimCondition:
    """One simulation environment condition (such as a disturbance profile or posture)."""

    condition_id: str
    weight: float = 1.0
    seed: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.condition_id, str) or not self.condition_id.strip():
            raise ValueError("SimCondition.condition_id must be a non-empty string.")
        w = float(self.weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError("SimCondition.weight must be positive and finite.")
        object.__setattr__(self, "weight", w)


def _cvar_upper(values: Sequence[float], weights: Sequence[float], alpha: float) -> float:
    tail_mass = 1.0 - alpha
    if tail_mass <= 1e-12:
        return max(values)
    pairs: List[Tuple[float, float]] = sorted(
        [(float(v), float(w)) for v, w in zip(values, weights)],
        key=lambda item: item[0],
        reverse=True,
    )
    remaining = tail_mass
    accum = 0.0
    for val, w in pairs:
        take = min(remaining, w)
        accum += take * val
        remaining -= take
        if remaining <= 1e-12:
            break
    return accum / tail_mass


def aggregate_condition_scores(
    values: Sequence[float],
    weights: Sequence[float],
    *,
    minimize: bool = False,
    mode: str = "mean",
    risk_beta: float = 1.0,
    cvar_alpha: float = 0.5,
) -> float:
    """Aggregate condition scores in pure Python (`mean`, `worst_case`, `mean_std`, or `cvar`)."""
    if mode not in ("mean", "worst_case", "mean_std", "cvar"):
        raise ValueError(f"Unknown aggregation mode: {mode!r}")
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty sequences of matching length.")

    vals = [float(v) for v in values]
    wts = [float(w) for w in weights]
    if any(not math.isfinite(v) for v in vals) or any(not math.isfinite(w) or w <= 0.0 for w in wts):
        raise ValueError("values must be finite and weights must be positive.")

    total_w = sum(wts)
    w_norm = [w / total_w for w in wts]

    if mode == "mean":
        return sum(w * v for w, v in zip(w_norm, vals))
    if mode == "worst_case":
        return max(vals) if minimize else min(vals)
    if mode == "mean_std":
        if risk_beta < 0.0 or not math.isfinite(risk_beta):
            raise ValueError("risk_beta must be finite and non-negative.")
        mean = sum(w * v for w, v in zip(w_norm, vals))
        var = sum(w * ((v - mean) ** 2) for w, v in zip(w_norm, vals))
        std = math.sqrt(max(var, 0.0))
        return mean + risk_beta * std if minimize else mean - risk_beta * std

    if not (0.0 <= cvar_alpha < 1.0):
        raise ValueError("cvar_alpha must lie in [0, 1).")
    if minimize:
        return _cvar_upper(vals, w_norm, cvar_alpha)
    return -_cvar_upper([-v for v in vals], w_norm, cvar_alpha)


def run_multicondition_study(
    study: Study,
    evaluate_condition: Callable[[Dict[str, float], SimCondition], Mapping[str, float]],
    conditions: Sequence[SimCondition],
    *,
    aggregation: str = "mean",
    risk_beta: float = 1.0,
    cvar_alpha: float = 0.5,
    clamp_to_bounds: bool = True,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    **client_options: Any,
) -> List[Dict[str, Any]]:
    """Run an iBO study aggregating headless simulation rollouts across ``conditions``."""
    if not conditions:
        raise ValueError("conditions must be non-empty.")
    weights = [c.weight for c in conditions]
    objectives_by_key: Dict[str, Objective] = {o.key: o for o in study.objectives}
    history: List[Dict[str, Any]] = []

    with IboClient(host, port, **client_options) as client:
        client.start(study)
        while (design := client.next_design()) is not None:
            per_condition: Dict[str, Dict[str, float]] = {}
            by_obj: Dict[str, List[float]] = {o.key: [] for o in study.objectives}
            for cond in conditions:
                raw = evaluate_condition(dict(design.values), cond)
                cond_scores: Dict[str, float] = {}
                for key, obj in objectives_by_key.items():
                    if key not in raw:
                        raise KeyError(f"Condition {cond.condition_id!r} omitted objective {key!r}")
                    val = float(raw[key])
                    cond_scores[key] = val
                    by_obj[key].append(val)
                per_condition[cond.condition_id] = cond_scores

            aggregated: Dict[str, float] = {}
            for key, obj in objectives_by_key.items():
                score = aggregate_condition_scores(
                    by_obj[key],
                    weights,
                    minimize=obj.minimize,
                    mode=aggregation,
                    risk_beta=risk_beta,
                    cvar_alpha=cvar_alpha,
                )
                if clamp_to_bounds:
                    score = min(obj.high, max(obj.low, score))
                aggregated[key] = score

            client.report(aggregated)
            history.append(
                {
                    "iteration": design.iteration,
                    "parameters": dict(design.values),
                    "objectives": aggregated,
                    "per_condition": per_condition,
                }
            )
    return history


def run_sim_warmstarted_study(
    study: Study,
    sim_evaluator: Callable[[Dict[str, float]], Mapping[str, float]],
    human_evaluator: Callable[[Dict[str, float]], Mapping[str, float]],
    *,
    sim_trials: int,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    **client_options: Any,
) -> List[Dict[str, Any]]:
    """Run ``sim_trials`` simulation evaluations followed by human trials in one iBO session."""
    if sim_trials < 0:
        raise ValueError("sim_trials must be non-negative.")
    history: List[Dict[str, Any]] = []
    step = 0
    with IboClient(host, port, **client_options) as client:
        client.start(study)
        while (design := client.next_design()) is not None:
            use_sim = step < sim_trials
            source = "simulation" if use_sim else "human"
            evaluator = sim_evaluator if use_sim else human_evaluator
            objectives = {str(k): float(v) for k, v in evaluator(dict(design.values)).items()}
            client.report(objectives)
            history.append(
                {
                    "iteration": design.iteration,
                    "fidelity_source": source,
                    "parameters": dict(design.values),
                    "objectives": objectives,
                }
            )
            step += 1
    return history

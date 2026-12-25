"""Studies with simulated evaluations: several simulated conditions per design, or a simulation before the participant.

Standard library only, like the client. Analysis of the results: ``interactive_bo.sim_study`` (needs NumPy).
"""

from __future__ import annotations

import csv
import dataclasses
import math
import numbers
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .client import DEFAULT_HOST, DEFAULT_PORT, Objective, Study, run_study
from .server import launch_server

AGGREGATIONS = ("mean", "worst_case", "mean_std", "cvar")

Evaluator = Callable[[Dict[str, float]], Mapping[str, float]]


def finite_number(value: Any, label: str) -> float:
    """``value`` as a float; refuses booleans, text, NaN and infinity."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class SimCondition:
    """One simulated condition, such as a disturbance, a posture or a simulated user."""

    condition_id: str
    weight: float = 1.0
    seed: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.condition_id, str) or not self.condition_id.strip():
            raise ValueError("SimCondition.condition_id must be a non-empty string.")
        weight = finite_number(self.weight, f"Condition '{self.condition_id}' weight")
        if weight <= 0.0:
            raise ValueError("SimCondition.weight must be positive.")
        object.__setattr__(self, "weight", weight)


def _check_aggregation(mode: str, risk_beta: float, cvar_alpha: float) -> None:
    if mode not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation {mode!r}; expected one of {list(AGGREGATIONS)}.")
    if finite_number(risk_beta, "risk_beta") < 0.0:
        raise ValueError("risk_beta must not be negative.")
    if not 0.0 <= finite_number(cvar_alpha, "cvar_alpha") < 1.0:
        raise ValueError("cvar_alpha must lie in [0, 1).")


def _cvar_upper(values: Sequence[float], weights: Sequence[float], alpha: float) -> float:
    """Weighted mean of the largest values that make up a share of ``1 - alpha``."""
    tail_mass = 1.0 - alpha
    if tail_mass <= 1e-12:
        return max(values)
    remaining = tail_mass
    total = 0.0
    for value, weight in sorted(zip(values, weights), reverse=True):
        take = min(remaining, weight)
        total += take * value
        remaining -= take
        if remaining <= 1e-12:
            break
    return total / tail_mass


def aggregate_condition_scores(
    values: Sequence[float],
    weights: Sequence[float],
    *,
    minimize: bool = False,
    mode: str = "mean",
    risk_beta: float = 1.0,
    cvar_alpha: float = 0.5,
) -> float:
    """Combine one objective's scores from several conditions into one score.

    ``mean``: weighted mean. ``worst_case``: the worst condition. ``mean_std``: mean made worse by ``risk_beta``
    standard deviations. ``cvar``: mean of the worst ``1 - cvar_alpha`` share of the conditions.
    """
    _check_aggregation(mode, risk_beta, cvar_alpha)
    if len(values) == 0 or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty sequences of the same length.")
    vals = [finite_number(v, "values") for v in values]
    wts = [finite_number(w, "weights") for w in weights]
    if min(wts) <= 0.0:
        raise ValueError("weights must be positive.")
    total = sum(wts)
    wts = [w / total for w in wts]

    if mode == "worst_case":
        return max(vals) if minimize else min(vals)
    if mode == "cvar":
        return _cvar_upper(vals, wts, cvar_alpha) if minimize else -_cvar_upper([-v for v in vals], wts, cvar_alpha)
    mean = sum(w * v for w, v in zip(wts, vals))
    if mode == "mean":
        return mean
    std = math.sqrt(sum(w * (v - mean) ** 2 for w, v in zip(wts, vals)))
    return mean + risk_beta * std if minimize else mean - risk_beta * std


def _limit_to_ranges(values: Mapping[str, float], objectives: Sequence[Objective]) -> Dict[str, float]:
    """Limit simulated objective values to the objectives' ranges: the server refuses values outside them."""
    missing = [o.key for o in objectives if o.key not in values]
    if missing:
        raise KeyError(f"The simulation returned no value for {missing}")
    limited: Dict[str, float] = {}
    for obj in objectives:
        value = finite_number(values[obj.key], obj.key)
        limited[obj.key] = min(obj.high, max(obj.low, value))
        if abs(limited[obj.key] - value) > 1e-9 * max(1.0, abs(obj.low), abs(obj.high)):
            warnings.warn(f"Simulated values of '{obj.key}' lie outside its range [{obj.low}, {obj.high}] and are "
                          "limited to it. Consider a wider range.", RuntimeWarning, stacklevel=3)
    return limited


class MultiConditionEvaluator:
    """Turn ``evaluate_condition(parameters, condition)`` into one evaluation over all ``conditions``.

    ``history`` keeps the values of every condition for each evaluated design.
    """

    def __init__(
        self,
        evaluate_condition: Callable[[Dict[str, float], SimCondition], Mapping[str, float]],
        conditions: Sequence[SimCondition],
        objectives: Sequence[Objective],
        *,
        aggregation: str = "mean",
        risk_beta: float = 1.0,
        cvar_alpha: float = 0.5,
        clamp_to_bounds: bool = True,
    ) -> None:
        if not conditions:
            raise ValueError("conditions must be non-empty.")
        if not objectives:
            raise ValueError("objectives must be non-empty.")
        ids = [c.condition_id for c in conditions]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"Condition IDs must be unique, got more than one of {duplicates}.")
        _check_aggregation(aggregation, risk_beta, cvar_alpha)

        self.evaluate_condition = evaluate_condition
        self.conditions = tuple(conditions)
        self.objectives = tuple(objectives)
        self.aggregation = aggregation
        self.risk_beta = risk_beta
        self.cvar_alpha = cvar_alpha
        self.clamp_to_bounds = clamp_to_bounds
        self.history: List[Dict[str, Any]] = []

    def __call__(self, parameters: Mapping[str, float]) -> Dict[str, float]:
        per_condition: Dict[str, Dict[str, float]] = {}
        for cond in self.conditions:
            raw = self.evaluate_condition(dict(parameters), cond)
            missing = [o.key for o in self.objectives if o.key not in raw]
            if missing:
                raise KeyError(f"Condition {cond.condition_id!r} returned no value for {missing}")
            per_condition[cond.condition_id] = {
                o.key: finite_number(raw[o.key], f"{cond.condition_id}.{o.key}") for o in self.objectives
            }

        weights = [c.weight for c in self.conditions]
        aggregated = {
            o.key: aggregate_condition_scores(
                [scores[o.key] for scores in per_condition.values()], weights, minimize=o.minimize,
                mode=self.aggregation, risk_beta=self.risk_beta, cvar_alpha=self.cvar_alpha,
            )
            for o in self.objectives
        }
        if self.clamp_to_bounds:
            aggregated = _limit_to_ranges(aggregated, self.objectives)
        self.history.append(
            {"parameters": dict(parameters), "per_condition": per_condition, "aggregated": dict(aggregated)}
        )
        return aggregated


def run_multicondition_study(
    study: Study,
    evaluate_condition: Callable[[Dict[str, float], SimCondition], Mapping[str, float]],
    conditions: Sequence[SimCondition],
    *,
    aggregation: str = "mean",
    risk_beta: float = 1.0,
    cvar_alpha: float = 0.5,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    **client_options: Any,
) -> List[Dict[str, Any]]:
    """Run a study that evaluates every design under all ``conditions`` and reports the combined scores.

    See ``aggregate_condition_scores`` for ``aggregation``. Returns the history of ``run_study``; each entry also
    holds the values of the single conditions (``per_condition``).
    """
    evaluator = MultiConditionEvaluator(
        evaluate_condition, conditions, study.objectives,
        aggregation=aggregation, risk_beta=risk_beta, cvar_alpha=cvar_alpha,
    )
    history = run_study(study, evaluator, host=host, port=port, **client_options)
    for entry, evaluation in zip(history, evaluator.history):
        entry["per_condition"] = evaluation["per_condition"]
    return history


def _split_study(study: Study, sim_trials: int) -> Tuple[Study, Study]:
    """The simulated study with ``sim_trials`` trials, and the participant's study that starts from its data."""
    study.validate()
    if study.backend != "botorch":
        raise ValueError(f"A simulation before the participant needs backend='botorch', got {study.backend!r}.")
    context = study.extra.get("context")
    if study.config.get("warmStart") or (context and context.get("enabled")):
        raise ValueError("The study already uses a warm start or contexts; "
                         "run_sim_warmstarted_study needs both for the simulated data.")
    # config may override the study's own fields, as in Study.init_message
    settings = study.init_message()["config"]
    sampling, optimization = int(settings["numSamplingIterations"]), int(settings["numOptimizationIterations"])
    total = sampling + optimization
    if isinstance(sim_trials, bool) or not isinstance(sim_trials, int) or not 1 <= sim_trials < total:
        raise ValueError(f"sim_trials must be a whole number from 1 to {total - 1}: the study has {total} trials "
                         f"({sampling} sampling + {optimization} optimization) and needs at least one with the "
                         f"participant, got {sim_trials!r}.")

    config = {k: v for k, v in study.config.items() if k not in ("numSamplingIterations", "numOptimizationIterations")}
    sim_sampling = max(1, min(sampling, sim_trials))
    simulated = dataclasses.replace(
        study, condition_id=f"{study.condition_id}_simulation", config=config,
        sampling_iterations=sim_sampling, optimization_iterations=sim_trials - sim_sampling,
    )
    participant = dataclasses.replace(
        study, sampling_iterations=0, optimization_iterations=total - sim_trials,
        config={**config, "warmStart": True, "initialParametersDataPath": "parameters.csv",
                "initialObjectivesDataPath": "objectives.csv", "warmStartObjectiveFormat": "raw"},
        extra={**study.extra, "context": {
            "enabled": True, "embeddingSource": "learned", "currentContext": "human",
            "contexts": [{"key": "simulation"}, {"key": "human"}]}},
    )
    participant.validate()  # before the simulation runs: contexts reserve a further log column
    return simulated, participant


def _write_warm_start(folder: Path, study: Study, history: Sequence[Mapping[str, Any]]) -> None:
    files = {
        "parameters.csv": (["Context"] + [p.key for p in study.parameters],
                           [["simulation"] + [h["parameters"][p.key] for p in study.parameters] for h in history]),
        "objectives.csv": ([o.key for o in study.objectives],
                           [[h["objectives"][o.key] for o in study.objectives] for h in history]),
    }
    for name, (header, rows) in files.items():
        with open(folder / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=";").writerows([header] + rows)


def run_sim_warmstarted_study(
    study: Study,
    sim_evaluator: Evaluator,
    human_evaluator: Evaluator,
    *,
    sim_trials: int,
    server_options: Optional[Mapping[str, Any]] = None,
    **client_options: Any,
) -> List[Dict[str, Any]]:
    """Evaluate the first ``sim_trials`` trials of ``study`` in a simulation and the others with the participant.

    The simulation is a study of its own, logged under the condition ID ``<condition_id>_simulation``. The
    participant's study starts from its data, but treats the simulation as a separate context (LCE-M): the model
    learns how far the two agree, and the log, ``IsBest`` and ``IsPareto`` cover only the participant's trials.

    Starts an iBO server for each of the two studies with ``launch_server(**server_options)``, for example
    ``{"python": ..., "log_root": ...}``. Only for ``backend="botorch"``. Returns the history of both; the
    ``fidelity_source`` of an entry is ``"simulation"`` or ``"human"``.
    """
    options = dict(server_options or {})
    if "init_root" in options:
        raise ValueError("server_options must not set init_root: it holds the simulated data.")
    simulated, participant = _split_study(study, sim_trials)

    def run(part: Study, evaluate: Evaluator, source: str, **server: Any) -> List[Dict[str, Any]]:
        with launch_server(**options, **server) as process:
            history = run_study(part, evaluate, port=process.port, **client_options)
        return [{**entry, "fidelity_source": source} for entry in history]

    history = run(simulated, lambda x: _limit_to_ranges(sim_evaluator(x), study.objectives), "simulation")
    with tempfile.TemporaryDirectory(prefix="ibo-simulation-") as folder:
        _write_warm_start(Path(folder), study, history)
        return history + run(participant, human_evaluator, "human", init_root=folder)

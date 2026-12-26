"""Python client of the iBO protocol v1 (protocol/README.md).

Standard library only, so it runs inside experiment software (PsychoPy, robot controllers, scripts)
without the optimizer's dependencies. The server proposes designs; the client evaluates them with a
person and reports the objective values back:

    study = Study(parameters=[Parameter("size", 0.1, 1.0)],
                  objectives=[Objective("rating", 1, 7), Objective("time", 0, 30, minimize=True)])
    with IboClient(port=server.port) as client:
        client.start(study)
        while (design := client.next_design()) is not None:
            client.report(evaluate_with_participant(design.values))

A person can refuse a design (``refuse()``) or change it (``report(values, used=settings)``), and an
outcome can have a limit (``Limit``).
"""

from __future__ import annotations

import json
import math
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

PROTOCOL_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 56001

# Unity's defaults (BoForUnityManager), so a study behaves the same in every integration.
DEFAULT_CONFIG = {
    "batchSize": 1,
    "numRestarts": 10,
    "rawSamples": 1024,
    "mcSamples": 128,
    "warmStart": False,
}

KERNEL_PRESETS = (
    "default",
    "matern52_ard",
    "matern32_ard",
    "matern12_ard",
    "matern32_dimscaled_ard",
    "matern32_iso",
    "rq_iso",
    "shared_add_matern32",
    "shared_add_inter_matern32",
)

# Fixed leading columns of ObservationsPerEvaluation.csv across backends (BoConfigValidator).
FIXED_OBSERVATION_LOG_COLUMNS = (
    "UserID",
    "ConditionID",
    "GroupID",
    "Timestamp",
    "Iteration",
    "Phase",
    "IsBest",
    "IsPareto",
)
CONTEXT_LOG_COLUMN = "Context"


def _check_goal(weights: Mapping[str, float], objective_keys: List[str]) -> Dict[str, float]:
    """The weights as floats; ValueError unless every objective has a finite weight >= 0 with a sum above 0."""
    cleaned = {str(key): float(value) for key, value in weights.items()}
    if set(cleaned) != set(objective_keys):
        raise ValueError(f"The goal needs one weight for each objective {list(objective_keys)}, got {list(cleaned)}.")
    if any(not math.isfinite(value) or value < 0 for value in cleaned.values()) or not sum(cleaned.values()) > 0:
        raise ValueError(f"Goal weights must be finite numbers >= 0 with a sum above 0, got {cleaned}.")
    return cleaned


class ProtocolError(RuntimeError):
    """The server broke the protocol or ended the session before the study finished."""


@dataclass(frozen=True)
class Parameter:
    """A design parameter the optimizer may set, within [low, high] in your own units.

    ``label`` and ``unit`` are for people (see ``Preferences``); the server does not get them.
    """

    key: str
    low: float
    high: float
    gated_by: Optional[str] = None
    gate_threshold: float = 0.0
    gate_neutral: float = 0.0
    gate_sharpness: float = 0.0
    label: str = ""
    unit: str = ""

    def to_message(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "key": self.key,
            "init": {"low": float(self.low), "high": float(self.high)},
        }
        parent = (self.gated_by or "").strip()
        if parent:
            payload["gatedBy"] = parent
            payload["gateThreshold"] = float(self.gate_threshold)
            payload["gateNeutral"] = float(self.gate_neutral)
            payload["gateSharpness"] = float(self.gate_sharpness)
        return payload


@dataclass(frozen=True)
class Objective:
    """A score the optimizer improves; expected values lie in [low, high]."""

    key: str
    low: float
    high: float
    minimize: bool = False

    def to_message(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "init": {"low": float(self.low), "high": float(self.high), "minimize": 1 if self.minimize else 0},
        }


@dataclass(frozen=True)
class Limit:
    """An outcome that should stay at or above ``minimum`` and at or below ``maximum``, in its own units.

    ``key`` names an objective, or a further outcome that is reported but not optimized. Only the
    latter needs its range [low, high]. The limit steers the proposals, it guarantees no outcome.
    """

    key: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None

    def to_message(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"key": self.key}
        if self.low is not None and self.high is not None:
            payload["init"] = {"low": float(self.low), "high": float(self.high)}
        if self.minimum is not None:
            payload["min"] = float(self.minimum)
        if self.maximum is not None:
            payload["max"] = float(self.maximum)
        return payload


@dataclass
class Study:
    """Everything the init message describes. ``config`` and ``extra`` pass further settings through.

    ``config`` holds further ``init.config`` keys (backend settings, warm start, ...); ``extra`` holds
    further top-level init fields (``context``, ``cabopGroupCosts``). protocol/README.md lists both.
    """

    parameters: List[Parameter]
    objectives: List[Objective]
    backend: str = "botorch"
    sampling_iterations: Optional[int] = None  # None: 2 * (number of parameters + 1), as in Unity
    optimization_iterations: int = 10
    seed: int = 3
    user_id: str = "-1"
    condition_id: str = "-1"
    group_id: str = "-1"
    config: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    kernel_preset: Optional[str] = None  # None: the backend's default model; only for backend="botorch"
    limits: List[Limit] = field(default_factory=list)  # only for backend="botorch"
    # Weight per objective: optimize their weighted sum, which IboClient.set_goal() may change during the
    # study. None: the Pareto front. Only for backend="botorch" with two or more objectives.
    goal_weights: Optional[Mapping[str, float]] = None

    def validate(self) -> None:
        if not self.parameters or not self.objectives:
            raise ValueError("A study needs at least one parameter and one objective.")
        objective_keys = [o.key for o in self.objectives]
        limited_outcomes = [limit for limit in self.limits if limit.key not in objective_keys]
        keys = [p.key for p in self.parameters] + objective_keys + [limit.key for limit in limited_outcomes]
        if any(not isinstance(k, str) or not k.strip() for k in keys):
            raise ValueError("Parameter, objective and limit keys must be non-empty strings.")
        seen: Dict[str, str] = {}
        duplicates: List[str] = []
        for k in keys:
            trimmed = k.strip()
            folded = trimmed.casefold()
            if folded in seen:
                duplicates.append(trimmed)
            else:
                seen[folded] = trimmed
        if duplicates:
            raise ValueError(f"Keys must be unique across parameters, objectives and limits: {sorted(set(duplicates))}")

        reserved = list(FIXED_OBSERVATION_LOG_COLUMNS)
        ctx = self.extra.get("context") if isinstance(self.extra, Mapping) else None
        if isinstance(ctx, Mapping) and bool(ctx.get("enabled")):
            reserved.append(CONTEXT_LOG_COLUMN)
        reserved_folded = {col.casefold() for col in reserved}
        colliding = sorted({k.strip() for k in keys if k.strip().casefold() in reserved_folded})
        if colliding:
            raise ValueError(
                f"Keys {colliding} collide with fixed columns of ObservationsPerEvaluation.csv ({reserved}). Rename them."
            )

        for item in list(self.parameters) + list(self.objectives):
            if not (math.isfinite(item.low) and math.isfinite(item.high)):
                raise ValueError(f"'{item.key}' needs finite bounds, got ({item.low}, {item.high}).")
            if item.high < item.low:
                raise ValueError(f"'{item.key}' has low {item.low} > high {item.high}.")
            if isinstance(item, Parameter) and item.high == item.low:
                raise ValueError(f"Parameter '{item.key}' needs low < high, got ({item.low}, {item.high}).")
        self._validate_limits()

        if self.goal_weights is not None:
            if self.backend != "botorch" or len(self.objectives) < 2:
                raise ValueError('goal_weights needs backend="botorch" and at least two objectives.')
            _check_goal(self.goal_weights, [o.key for o in self.objectives])

        preset_raw = self.config.get("kernelPreset") if "kernelPreset" in self.config else self.kernel_preset
        if preset_raw is not None:
            preset_norm = str(preset_raw).strip().lower() or "default"
            if preset_norm not in KERNEL_PRESETS:
                raise ValueError(f"kernelPreset must be one of {list(KERNEL_PRESETS)}, got {preset_raw!r}.")

        param_by_folded = {p.key.strip().casefold(): p.key.strip() for p in self.parameters}
        gate_parent: Dict[str, str] = {}
        for p in self.parameters:
            parent = (p.gated_by or "").strip()
            if not parent:
                continue
            child_folded = p.key.strip().casefold()
            parent_folded = parent.casefold()
            if parent_folded not in param_by_folded:
                raise ValueError(f"Parameter '{p.key}' gated_by='{parent}' does not match any parameter.")
            if parent_folded == child_folded:
                raise ValueError(f"Parameter '{p.key}' cannot be gated by itself.")
            if not math.isfinite(p.gate_threshold) or p.gate_threshold < 0.0 or p.gate_threshold >= 1.0:
                raise ValueError(f"Parameter '{p.key}' gate_threshold must lie in [0, 1), got {p.gate_threshold!r}.")
            if not math.isfinite(p.gate_neutral) or p.gate_neutral < 0.0 or p.gate_neutral > 1.0:
                raise ValueError(f"Parameter '{p.key}' gate_neutral must lie in [0, 1], got {p.gate_neutral!r}.")
            if not math.isfinite(p.gate_sharpness) or p.gate_sharpness < 0.0:
                raise ValueError(f"Parameter '{p.key}' gate_sharpness must be >= 0, got {p.gate_sharpness!r}.")
            gate_parent[child_folded] = parent_folded

        visit_state: Dict[str, int] = {}
        for start in gate_parent:
            if start in visit_state:
                continue
            trail: List[str] = []
            cur: Optional[str] = start
            while cur is not None:
                st = visit_state.get(cur, 0)
                if st == 1:
                    idx = trail.index(cur)
                    cycle = [param_by_folded[k] for k in trail[idx:]] + [param_by_folded[cur]]
                    raise ValueError("Parameter gating contains a cycle: " + " -> ".join(cycle) + ".")
                if st == 2:
                    break
                visit_state[cur] = 1
                trail.append(cur)
                cur = gate_parent.get(cur)
            for node in trail:
                visit_state[node] = 2

    def _validate_limits(self) -> None:
        ranges = {o.key: (o.low, o.high) for o in self.objectives}
        for limit in self.limits:
            own_range = (limit.low, limit.high)
            if limit.key in ranges:
                if own_range != (None, None):
                    raise ValueError(f"Limit '{limit.key}' names an objective, which already has a range: remove low and high.")
                low, high = ranges[limit.key]
            elif None in own_range or not all(map(math.isfinite, own_range)) or not limit.low < limit.high:
                raise ValueError(f"Limit '{limit.key}' names no objective, so it needs its range, with finite low < high.")
            else:
                low, high = own_range
            bounds = [bound for bound in (limit.minimum, limit.maximum) if bound is not None]
            if not bounds:
                raise ValueError(f"Limit '{limit.key}' needs a minimum or a maximum.")
            if not all(low <= bound <= high for bound in bounds) or bounds != sorted(bounds):
                raise ValueError(f"Limit '{limit.key}' needs minimum <= maximum within [{low:g}, {high:g}], "
                                 f"got ({limit.minimum}, {limit.maximum}).")

    def init_message(self) -> Dict[str, Any]:
        self.validate()
        sampling = self.sampling_iterations
        if sampling is None:
            sampling = 2 * (len(self.parameters) + 1)
        config = dict(DEFAULT_CONFIG)
        config.update({
            "optimizerBackend": self.backend,
            "numSamplingIterations": int(sampling),
            "numOptimizationIterations": int(self.optimization_iterations),
            "seed": int(self.seed),
            "nParameters": len(self.parameters),
            "nObjectives": len(self.objectives),
        })
        if self.kernel_preset is not None:
            config["kernelPreset"] = str(self.kernel_preset).strip().lower() or "default"
        objectives = [o.to_message() for o in self.objectives]
        if self.goal_weights is not None:
            config["goalWeighting"] = True
            for objective in objectives:
                objective["weight"] = float(self.goal_weights[objective["key"]])
        config.update(self.config)
        message = {
            "type": "init",
            "protocolVersion": PROTOCOL_VERSION,
            "config": config,
            "parameters": [p.to_message() for p in self.parameters],
            "objectives": objectives,
            "user": {"userId": str(self.user_id), "conditionId": str(self.condition_id), "groupId": str(self.group_id)},
        }
        if self.limits:
            message["limits"] = [limit.to_message() for limit in self.limits]
        message.update(self.extra)
        return message


@dataclass(frozen=True)
class Design:
    """A design proposed by the server: parameter values in your units, and its log iteration."""

    values: Dict[str, float]
    iteration: Optional[int] = None


class IboClient:
    """One session with an iBO server: start(), then alternate next_design() and report() or refuse().

    ``on_message`` is called with every server message (dict), including progress messages.
    Unknown message types are ignored, so newer servers can add messages.
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 3600.0,
                 on_message: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.on_message = on_message
        self.coverage: Optional[float] = None           # hypervolume (several objectives) or best value
        self.sampling_progress: Optional[float] = None  # 0..1 during the sampling phase
        self.finished = False
        self._sock: Optional[socket.socket] = None
        self._buffer = b""
        self._awaiting_report = False
        self._objective_ranges: Dict[str, Tuple[float, float]] = {}  # of the started study, limited outcomes included
        self._parameter_ranges: Dict[str, Tuple[float, float]] = {}
        self._has_limits = False
        self._goal_keys: List[str] = []  # the objectives of a study with a weighted goal
        self._supports: List[str] = []  # optional features the server announces with every design

    # -- connection --------------------------------------------------------------------------
    def connect(self, connect_timeout: float = 30.0) -> "IboClient":
        """Connect, retrying while the server is still starting up."""
        deadline = time.monotonic() + connect_timeout
        while True:
            try:
                self._sock = socket.create_connection((self.host, self.port), timeout=connect_timeout)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._sock.settimeout(self.timeout)
        return self

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "IboClient":
        if self._sock is None:
            self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- protocol ----------------------------------------------------------------------------
    def start(self, study: "Study | Mapping[str, Any]") -> None:
        """Send the init message (a Study, or a ready init dict)."""
        message = study.init_message() if isinstance(study, Study) else dict(study)
        if message.get("type") != "init":
            raise ValueError("The init message needs \"type\": \"init\".")
        self._send(message)
        limits = message.get("limits") or []
        self._has_limits = bool(limits)
        self._objective_ranges = _ranges((message.get("objectives") or []) + limits)
        self._parameter_ranges = _ranges(message.get("parameters") or [])
        weighted = (message.get("config") or {}).get("goalWeighting")
        self._goal_keys = [str(o["key"]) for o in message.get("objectives") or []] if weighted else []

    def next_design(self) -> Optional[Design]:
        """Block for the next design; None once the server reports that the study is finished."""
        if self._awaiting_report:
            raise RuntimeError("Report the objectives of the current design before asking for the next one.")
        while True:
            message = self._receive()
            if message is None:
                if self.finished:
                    return None
                raise ProtocolError("The server closed the connection before the study finished "
                                    "(see its console output for the reason).")
            kind = message.get("type")
            if kind == "parameters":
                values = message.get("values")
                if not isinstance(values, dict):
                    raise ProtocolError("Malformed 'parameters' message: 'values' is not an object.")
                iteration = message.get("iteration")
                self._supports = list(message.get("supports") or [])
                if self._has_limits and "limits" not in self._supports:
                    raise ProtocolError("The server ignores the study's limits. Update the iBO server.")
                if self._goal_keys and "goal" not in self._supports:
                    raise ProtocolError("The server ignores the study's goal weights. Update the iBO server.")
                self._awaiting_report = True
                return Design({str(k): float(v) for k, v in values.items()},
                              int(iteration) if iteration is not None else None)
            if kind == "optimization_finished":
                self.finished = True
                return None
            if kind == "coverage":
                self.coverage = float(message.get("value"))
            elif kind == "tempCoverage":
                self.sampling_progress = float(message.get("value"))

    def report(self, values: Mapping[str, float], used: Optional[Mapping[str, float]] = None) -> None:
        """Send the objective values (in their own units) measured for the current design.

        ``used`` holds the settings (in their own units) that the person changed before the measurement, or all
        settings if they went back to an earlier design. The server then learns from these settings.

        Values the server would refuse (it ends the study then) raise a ValueError and are not sent: a missing or
        misspelt objective, or a value outside its range. Correct the values and report again.
        """
        if not self._awaiting_report:
            raise RuntimeError("There is no design to report on: call next_design() first.")
        cleaned = _finite_numbers("Objective", values)
        if self._objective_ranges:
            missing = [key for key in self._objective_ranges if key not in cleaned]
            unknown = [key for key in cleaned if key not in self._objective_ranges]
            if missing or unknown:
                raise ValueError(f"The values must name the study's objectives {list(self._objective_ranges)}: "
                                 f"missing {missing}, unknown {unknown}.")
            for key, number in cleaned.items():
                low, high = self._objective_ranges[key]
                if not low - 1e-9 <= number <= high + 1e-9:  # the server's tolerance
                    raise ValueError(f"Objective '{key}' is {number:g}, outside its range [{low:g}, {high:g}]. Widen the "
                                     "range in the study, or limit the value if that is how you want to count it.")
        message: Dict[str, Any] = {"type": "objectives", "values": cleaned}
        if used:
            self.require("parameters", "learn from settings that the person changed")
            message["parameters"] = _finite_numbers("Parameter", used)
            for key, number in message["parameters"].items():
                low, high = self._parameter_ranges.get(key, (math.nan, math.nan))
                if not low <= number <= high:
                    raise ValueError(f"The used setting '{key}' = {number:g} names no parameter of the study, or lies outside "
                                     f"its range [{low:g}, {high:g}].")
        self._send(message)
        self._awaiting_report = False

    def refuse(self, reason: str = "") -> None:
        """Tell the server that the person does not want the current design; next_design() returns another one."""
        if not self._awaiting_report:
            raise RuntimeError("There is no design to refuse: call next_design() first.")
        self.require("refuse", "replace a refused design")
        self._send({"type": "refuse", "reason": reason})
        self._awaiting_report = False

    def set_goal(self, weights: Mapping[str, float]) -> None:
        """Change the goal of a study with ``goal_weights``; all earlier ratings stay in use.

        Call it before report(), so that the next design already follows the new goal. After report(),
        the next design may have been computed for the old goal, and the design after it follows the new one.
        """
        if not self._goal_keys:
            raise RuntimeError("This study has no weighted goal: set Study.goal_weights before start().")
        self._send({"type": "goal", "weights": _check_goal(weights, self._goal_keys)})

    def stop(self, reason: str = "") -> None:
        """End the study early; every completed evaluation stays logged."""
        self._send({"type": "stop", "reason": reason})

    def supports(self, feature: str) -> bool:
        """Whether the server offers an optional feature, such as "refuse". Known once the first design has arrived."""
        return feature in self._supports

    def require(self, feature: str, purpose: str) -> None:
        """Raise a RuntimeError if the server does not offer the feature."""
        if not self.supports(feature):
            raise RuntimeError(f"This iBO server cannot {purpose}. Update it and use the backend 'botorch'.")

    # -- framing -----------------------------------------------------------------------------
    def _send(self, message: Mapping[str, Any]) -> None:
        if self._sock is None:
            raise RuntimeError("Not connected: call connect() first.")
        line = json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n"
        self._sock.sendall(line.encode("utf-8"))

    def _receive(self) -> Optional[Dict[str, Any]]:
        if self._sock is None:
            raise RuntimeError("Not connected: call connect() first.")
        while True:
            cut = self._buffer.find(b"\n")
            if cut >= 0:
                line, self._buffer = self._buffer[:cut], self._buffer[cut + 1:]
                text = line.decode("utf-8").strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError as e:
                    raise ProtocolError(f"Malformed JSON from the server: {e}: {text[:200]!r}") from e
                if not isinstance(message, dict):
                    continue
                if self.on_message is not None:
                    self.on_message(message)
                return message
            chunk = self._sock.recv(65536)
            if not chunk:
                return None
            self._buffer += chunk


def _ranges(items: List[Mapping[str, Any]]) -> Dict[str, Tuple[float, float]]:
    """Key and range of the init message's parameters, objectives or limits that have a range."""
    return {item["key"]: (float(item["init"]["low"]), float(item["init"]["high"]))
            for item in items if isinstance(item.get("init"), dict)}


def _finite_numbers(kind: str, values: Mapping[str, float]) -> Dict[str, float]:
    cleaned = {}
    for key, value in values.items():
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{kind} '{key}' is not a finite number: {value!r}")
        cleaned[str(key)] = number
    return cleaned


def run_study(study: Study, evaluate: Callable[[Dict[str, float]], Mapping[str, float]],
              host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, start: Optional[Mapping[str, float]] = None,
              **client_options) -> List[Dict[str, Any]]:
    """Run a whole study with ``evaluate(parameter values) -> objective values``; returns the history.

    ``start`` holds settings that the first trial shows instead of the proposed ones, such as ``Preferences.start()``.
    """
    history = []
    with IboClient(host, port, **client_options) as client:
        client.start(study)
        while (design := client.next_design()) is not None:
            used = {} if history else dict(start or {})
            settings = {**design.values, **used}
            objectives = dict(evaluate(dict(settings)))
            client.report(objectives, used=used)
            history.append({"iteration": design.iteration, "parameters": settings, "objectives": objectives})
    return history

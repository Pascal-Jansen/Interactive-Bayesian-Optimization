# person_choice.py - outcome limits, refused designs and settings the person chose (bo.py, mobo.py).
#
# Three optional parts of the protocol (protocol/README.md); a study without them runs as before:
#   limits      (init)        an outcome has to stay above a minimum or below a maximum
#   refuse      (message)     the person does not want the proposed design; another one follows
#   parameters  (objectives)  the settings in use when the outcomes were measured, because the
#                             person changed the design or went back to an earlier one
#
# Limits and refusals enter the acquisition function as constraints: BoTorch weights the expected
# improvement of a design by the probability that it meets them. That steers the proposals, it does
# not guarantee an outcome, and the sampling phase knows nothing yet.
#
# Only numpy and torch-free modules are imported at module scope, like in botorch_common.py.

import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

import bo_library
import bo_normalize
from bo_protocol import append_csv_rows, recv_reply_blocking

# Announced with every design, so that a client can tell this server from one that ignores them.
SUPPORTS = ["limits", "refuse", "parameters"]
CHOICES_LOG = "PersonChoices.csv"
# Rated designs are labelled 1 and refused ones -1. A proposal needs a predicted label above 0.5,
# not 0: with 0 the next design lies next to the refused one. 40 simulated people who refused 45% of
# the design space refused 4.1 instead of 10.4 designs during 10 optimization trials.
ACCEPTANCE_THRESHOLD = 0.5
_EPS = 1e-9
# Settings this close to the proposal (fraction of the range) are the proposal: float32 clients.
_SAME_SETTING = 1e-6


@dataclass(frozen=True)
class Limit:
    """Bounds of one outcome, in the [-1, 1] frame of bo_normalize but without its sign flip."""

    key: str
    index: int                # column of the outcome
    sign: int                 # -1: the column is sign-flipped (minimized objective)
    minimum: Optional[float]
    maximum: Optional[float]
    record: dict              # as in the init message, for RunInfo.json


# -------------------- init --------------------
def add_limited_outcomes(init_msg):
    """The init message with every outcome that only has a limit appended to its objectives.

    Such an outcome is reported, modelled and logged like an objective, but not optimized. The
    result has no ``limits`` left; parse_limits() reads them from the original message.
    """
    limits = init_msg.get("limits") or []
    if not isinstance(limits, list) or not all(isinstance(limit, dict) for limit in limits):
        raise ValueError("'limits' must be a list of objects.")
    objectives = list(init_msg.get("objectives") or [])
    known = {objective.get("key") for objective in objectives}
    for limit in limits:
        key, init = limit.get("key"), limit.get("init")
        if key in known:
            if init is not None:
                raise ValueError(f"Limit '{key}' names an objective, which already has a range: remove its 'init'.")
        elif isinstance(init, dict):
            objectives.append({"key": key, "init": {**init, "minimize": 0}})
        else:
            raise ValueError(f"Limit '{key}' names no objective, so it needs its range ('init' with 'low' and 'high').")
    return {**{k: v for k, v in init_msg.items() if k != "limits"}, "objectives": objectives}


def parse_limits(init_msg, outcome_names, outcomes_info):
    """The init message's limits as Limit objects; ``outcomes_info`` items are (low, high, minimize)."""
    limits = []
    for raw in init_msg.get("limits") or []:
        key = raw.get("key")
        index = outcome_names.index(key)
        lo, hi, minflag = outcomes_info[index]
        if any(limit.key == key for limit in limits):
            raise ValueError(f"'{key}' has two limits: give 'min' and 'max' in one.")
        bounds = {}
        for name in ("min", "max"):
            value = raw.get(name)
            if value is None:
                bounds[name] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi or lo == hi:
                raise ValueError(f"Limit '{key}': '{name}' must be a number within its range [{lo}, {hi}], got {value!r}.")
            bounds[name] = (value - lo) / (hi - lo) * 2 - 1
        if bounds["min"] is None and bounds["max"] is None:
            raise ValueError(f"Limit '{key}' needs 'min' or 'max'.")
        if None not in bounds.values() and bounds["min"] > bounds["max"]:
            raise ValueError(f"Limit '{key}': 'min' is above 'max'.")
        limits.append(Limit(key, index, -1 if minflag == 1 else 1, bounds["min"], bounds["max"], raw))
    return limits


# -------------------- outcomes --------------------
def within_limits(outcomes, limits):
    """Boolean mask of the rows (normalized outcomes) that meet every limit."""
    outcomes = np.asarray(outcomes, dtype=np.float64)
    mask = np.ones(outcomes.shape[0], dtype=bool)
    for limit in limits:
        values = limit.sign * outcomes[:, limit.index]
        if limit.minimum is not None:
            mask &= values >= limit.minimum - _EPS
        if limit.maximum is not None:
            mask &= values <= limit.maximum + _EPS
    return mask


# -------------------- the answer to a design --------------------
def receive_answer(conn, design, iteration, parameter_names, parameters_info, log_folder, on_message=None):
    """Wait for the answer to a proposed design (numpy, [0,1]).

    Returns (used design, objective values). The used design is the proposal unless the person used
    other settings. (design, None) means that the person refused it, None that the client is gone.
    ``on_message`` receives other messages that arrive first, such as goal changes.
    """
    reply = recv_reply_blocking(conn, on_message)
    if reply is None:
        return None
    proposed = {name: bo_normalize.denormalize_to_original_param(x, lo, hi)
                for name, x, (lo, hi) in zip(parameter_names, design, parameters_info)}
    if reply["type"] == "refuse":
        _log_choice(log_folder, iteration, "refused", reply.get("reason"), proposed, {})
        return design, None
    used = _used_design(reply.get("parameters"), design, parameter_names, parameters_info)
    if np.any(used != design):
        settings = {name: bo_normalize.denormalize_to_original_param(x, lo, hi)
                    for name, x, (lo, hi) in zip(parameter_names, used, parameters_info)}
        _log_choice(log_folder, iteration, "own settings", None, proposed, settings)
    return used, reply["values"]


def _used_design(settings, design, parameter_names, parameters_info):
    if settings is None:
        return design
    if not isinstance(settings, dict):
        raise RuntimeError("Received malformed 'objectives' message: 'parameters' is not an object.")
    unknown = sorted(set(settings) - set(parameter_names))
    if unknown:
        raise KeyError(f"The used 'parameters' contain unexpected key(s): {unknown}")
    used = np.array(design, dtype=np.float64)
    for i, (name, (lo, hi)) in enumerate(zip(parameter_names, parameters_info)):
        if name not in settings:
            continue
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"The used value of parameter '{name}' must be a finite number, got {value!r}")
        x = (value - lo) / (hi - lo)
        if not -_SAME_SETTING <= x <= 1 + _SAME_SETTING:
            raise ValueError(f"The used value {value} of parameter '{name}' is out of bounds [{lo}, {hi}]")
        if abs(x - used[i]) > _SAME_SETTING:
            used[i] = min(max(x, 0.0), 1.0)
    return used


def _log_choice(folder, iteration, choice, reason, proposed, used):
    append_csv_rows(
        os.path.join(folder, CHOICES_LOG),
        [[iteration, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), choice, reason or "",
          *proposed.values(), *(used.get(name, "") for name in proposed)]],
        header=["Iteration", "Timestamp", "Choice", "Reason",
                *(f"Proposed {name}" for name in proposed), *(f"Used {name}" for name in proposed)],
    )


# -------------------- sampling phase --------------------
def further_designs(draw_sobol_samples, bounds, n, seed):
    """Points n+1, n+2, ... of the sampling phase's Sobol sequence: they replace refused designs."""
    while True:
        n += 1
        yield draw_sobol_samples(bounds=bounds, n=n, q=1, seed=seed).squeeze(1)[n - 1]


# -------------------- model and acquisition --------------------
def add_acceptance_output(mll, model, rated, refused, library):
    """(mll, model) with one more output: 1 where the person rates designs, -1 where they refuse.

    A second GP on the labels, fitted together with the outcome model. Without a refusal the
    arguments are returned unchanged.
    """
    if not refused:
        return mll, model
    import torch

    names = bo_library.namespace(library)
    designs = torch.cat([rated, torch.stack(refused)])
    labels = torch.cat([torch.ones(len(rated), 1, dtype=torch.double),
                        -torch.ones(len(refused), 1, dtype=torch.double)])
    outcome_models = model.models if isinstance(model, names.ModelListGP) else [model]
    combined = names.ModelListGP(*outcome_models, names.SingleTaskGP(designs, labels))
    return names.SumMarginalLogLikelihood(combined.likelihood, combined), combined


def acquisition_options(n_objectives, n_outcomes, limits, refused, library):
    """Keyword arguments that make qLogNEI / qLogNEHVI respect the limits and refusals ({} without)."""
    constraints = []  # met where the function is below 0
    for limit in limits:
        if limit.minimum is not None:
            constraints.append(lambda Z, m=limit: m.minimum - m.sign * Z[..., m.index])
        if limit.maximum is not None:
            constraints.append(lambda Z, m=limit: m.sign * Z[..., m.index] - m.maximum)
    if refused:
        constraints.append(lambda Z: ACCEPTANCE_THRESHOLD - Z[..., n_outcomes])
    if not constraints:
        return {}
    names = bo_library.namespace(library)
    if n_objectives > 1:
        objective = names.IdentityMCMultiOutputObjective(outcomes=list(range(n_objectives)))
    else:
        import torch

        weights = torch.zeros(n_outcomes + bool(refused), dtype=torch.double)
        weights[0] = 1.0
        objective = names.LinearMCObjective(weights)
    return {"objective": objective, "constraints": constraints}

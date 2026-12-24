# dbo_runtime.py — single-objective Dynamic Bayesian Optimization (NDJSON protocol).
#
# Speaks the same wire protocol as bo.py (TCP server on port 56001, newline-delimited
# JSON: one init message, then a parameters -> objectives loop with tempCoverage /
# coverage / optimization_finished updates) and writes the same CSV family, but the
# optimizer is dbo_torch's DynamicBO: a GP whose covariance is the product of a spatial
# factor over the design parameters and a temporal factor alpha ** |t - t'| over an
# appended TIME column. alpha is fitted jointly with the other hyperparameters, so the
# model infers how fast the participant is drifting (fatigue, adaptation, learning)
# instead of assuming the objective is stationary.
#
# TIME IS THE ITERATION INDEX, AND IT IS CONTINUOUS ACROSS BOTH PHASES.
# iBO runs a sampling phase (numSamplingIterations) followed by an optimization
# phase (numOptimizationIterations). Both phases are fed to ONE DynamicBO instance via
# suggest()/observe(), so the sampling points are iterations 1..N_INITIAL and the
# optimization points continue at N_INITIAL+1 .. N_INITIAL+N_ITERATIONS on the same
# axis. That matters: restarting the clock at the optimization phase would tell the
# model the sampling observations were taken at the same time as the optimization ones,
# which is precisely the drift the temporal kernel exists to model. The sampling phase
# is supplied through DBOConfig.seed_points (Sobol, same draw as bo.py), which is the
# package's own mechanism for "fixed inputs at the first iterations" and keeps the
# ask/tell loop uniform across phases.
#
# SIGN CONVENTION. iBO's canonical frame (bo_normalize.py) is: parameters in
# [0,1]^d, objectives in [-1,1] as a MAXIMIZATION problem, with the per-objective
# 'minimize' flag from the init message already folded in via a sign flip. DynamicBO
# MINIMISES cost. The bridge is therefore cost = -f, applied at exactly two places
# (observe() and the diagnostics log); everything else — CSV denormalization, the
# coverage metric, IsBest — stays in the canonical maximization frame so the existing
# analysis tooling keeps working unchanged.
#
# Deliberate scope limits (validated, not silently ignored):
#   - single objective only (nObjectives == 1): DBO models one drifting cost,
#   - no contextual optimization in the DBO bridge.
#
# dbo_torch is VENDORED into ./dbo_torch/ (the package's .py modules, LICENSE and
# PROVENANCE.md) from https://github.com/M-Colley/dbo-torch so a study machine needs
# the botorch-rust and GPyTorch stack used by the other optimizers. The standalone bridge
# (docs/standalone-bridge/) is deliberately NOT vendored: it implements a different,
# incompatible request/response protocol.
#
# REPRODUCIBILITY. DynamicBO owns a private RNG seeded from DBOConfig.seed and never
# touches torch's global generator, so a run is a function of the init message alone.
# Results differ between dbo_torch versions for the same seed, so every run records the
# version (and the full optimizer state) in DboRunState.json.

import os
import socket
import sys
import time

import numpy as np
import pandas as pd
import torch

# Sibling module imports (and the vendored dbo_torch package) must work both when
# running this file as a script and when loading it from another working directory
# (e.g. the test suite).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bo_normalize
from bo_library import draw_sobol_samples
import dbo_torch
from dbo_torch import DBOConfig, DBOModelConfig, DynamicBO
# Socket, NDJSON, init parsing and log-writing plumbing shared by every backend.
from bo_protocol import (
    SOCKET_ACCEPT_TIMEOUT_SEC, SOCKET_TIMEOUT_SEC, StopRequested,
    accept_unity_connection, append_csv_rows, close_connection, configure_listener_socket,
    create_csv_file, flush_pending_logs, get_cfg_bool, get_cfg_float, get_cfg_int, get_cfg_str,
    get_unique_folder, parse_obj_init, parse_param_init, parse_user_ids, read_semicolon_csv,
    receive_init_message, recv_objectives_blocking, send_json_line, validate_objective_bounds,
    validate_parameter_bounds, validate_raw_samples, write_csv_rows, write_data_to_csv,
)

# -------------------- defaults (overwritten by Unity init) --------------------
N_INITIAL = 5
N_ITERATIONS = 10
BATCH_SIZE = 1
NUM_RESTARTS = 10
RAW_SAMPLES = 1024
MC_SAMPLES = 512   # read for parity only: DBO uses analytic LogEI, not an MC sampler
SEED = 3

PROBLEM_DIM = None
NUM_OBJS = None  # must be 1

# DBO configuration (overwritten from the init message's dbo* fields).
DBO_SPATIAL_KERNEL = "rbf"              # rbf | matern52
DBO_ALPHA_PARAMETERIZATION = "decay"    # decay | direct
DBO_INITIAL_ALPHA = 0.99
DBO_ACQUISITION_TIME_OFFSET = 0.0       # 0 scores candidates now, 1 at their eval time
DBO_VALIDATION_EVERY = 0                # 0/negative disables validation iterations
DBO_VALIDATION_CONFIDENCE = 0.01        # tail mass, not confidence level
DBO_VALIDATION_VISITED_ONLY = True
DBO_STATIONARY_BASELINE = False         # True freezes alpha=1 -> plain stationary BO
EXPLORATION_RATIO = 0.1                 # 0 disables the over-exploitation guard

# paths/state
PROJECT_PATH = ""
OBSERVATIONS_LOG_PATH = ""

# warm start placeholders
WARM_START = False
CSV_PATH_PARAMETERS = ""
CSV_PATH_OBJECTIVES = ""
WARM_START_OBJECTIVE_FORMAT = "auto"  # auto|raw|normalized_max|normalized_native

# study info
USER_ID = ""
CONDITION_ID = ""
GROUP_ID = ""
USER_LOG_ID = ""
CONDITION_LOG_ID = ""

# names and meta parsed from init
parameter_names = []
objective_names = []
parameters_info = []   # [(lo, hi)]
objectives_info = []   # [(lo, hi, minimizeFlag)]  # minimizeFlag==1 means minimize in original scale

# run bookkeeping. ALL_NORM_MAX holds the canonical [-1,1] MAXIMIZATION value of every
# observation handed to the optimizer (warm-start rows included); OBSERVATION_ROWS holds
# only this run's live evaluations, which are the rows that reach the CSV.
ALL_NORM_MAX = []
OBSERVATION_ROWS = []  # [(iteration, phase, timestamp, y_denormalized, [x_denormalized])]

# Dtype/device are owned by DBOConfig (float64 on CPU), so there is no tkwargs here.

# -------------------- threading --------------------
# Single-objective GPs at study sizes are too small for intra-op parallelism: one torch
# thread was 1.4-1.6x faster per suggestion with identical candidates (d=2..8, n=12..80),
# and leaves the remaining cores to Unity. BO_TORCH_THREADS overrides it.
TORCH_THREADS = int(os.environ.get("BO_TORCH_THREADS", "1"))

# Frame transforms live in bo_normalize so that this backend, bo.py, mobo.py and the
# offline Meta-TAF source generators cannot drift apart. Thin wrappers keep the call
# sites (and the test suite) unchanged.
def denormalize_to_original_param(val01, lo, hi, decimals="log"):
    return bo_normalize.denormalize_to_original_param(val01, lo, hi, decimals)


def denormalize_to_original_obj(v_m1p1, lo, hi, smaller_is_better):
    return bo_normalize.denormalize_to_original_obj(v_m1p1, lo, hi, smaller_is_better)


def normalize_param_column(col, lo, hi):
    return bo_normalize.normalize_param_column(col, lo, hi)


def normalize_obj_column(col, lo, hi, minflag):
    # The warm-start format stays a module global here (it is set once from the Unity
    # init message); bo_normalize takes it explicitly so offline generators can request
    # "raw" without mutating shared state.
    return bo_normalize.normalize_obj_column(
        col, lo, hi, minflag, fmt=WARM_START_OBJECTIVE_FORMAT
    )


# Same layout as bo.py minus the context column (contexts are BoTorch-only).
OBSERVATION_FIXED_COLUMNS = ['UserID', 'ConditionID', 'GroupID', 'Timestamp', 'Iteration', 'Phase', 'IsBest']


def expected_observation_columns():
    return OBSERVATION_FIXED_COLUMNS + objective_names + parameter_names


# Per-iteration DBO diagnostics. Alpha is the one that matters: it is the fitted
# temporal decay rate, i.e. how much the model believes the objective moved between
# consecutive iterations. alpha == 1 means "no drift detected"; the further below 1,
# the more aggressively old observations are being discounted.
DBO_DIAGNOSTICS_FIELDS = [
    'Iteration', 'Phase', 'IsValidation', 'Alpha',
    'PredictedCost', 'PredictedSd', 'ObservedCost', 'ObservedObjective', 'SuggestSeconds',
]

# Full optimizer state (config, dbo_torch/torch/botorch-rust versions, RNG state, every
# observation with its prediction), rewritten atomically after each evaluation.
DBO_STATE_FILENAME = "DboRunState.json"

# -------------------- objective evaluation --------------------
def objective_function(conn, x_norm, iteration):
    """Send one design to Unity, block for its objective, return the canonical frame.

    ``x_norm`` is a list of d values in [0,1]; ``iteration`` is the global iteration it is
    logged under (Unity receives it with the parameters). Returns ``(f_max, raw_value)``
    where ``f_max`` is in [-1,1] and points UP (maximization, minimize flag folded in) and
    ``raw_value`` is what Unity reported, in the objective's original units. The caller
    negates ``f_max`` before handing it to DynamicBO, which minimises cost.
    """
    values = {}
    for i, name in enumerate(parameter_names):
        lo, hi = parameters_info[i]
        values[name] = denormalize_to_original_param(x_norm[i], lo, hi, decimals=None)
    payload = {"type": "parameters", "values": values, "iteration": int(iteration)}
    print("Send parameters:", payload, flush=True)
    send_json_line(conn, payload)

    resp = recv_objectives_blocking(conn)  # a dict, or None once Unity disconnected
    if resp is None:
        raise RuntimeError("No objectives received from Unity.")

    name = objective_names[0]
    missing = [k for k in objective_names if k not in resp]
    if missing:
        raise KeyError(f"Unity objectives missing required key(s): {missing}")
    unexpected = sorted([k for k in resp.keys() if k not in set(objective_names)])
    if unexpected:
        raise KeyError(f"Unity objectives payload contains unexpected key(s): {unexpected}")
    try:
        val = float(resp[name])
    except (TypeError, ValueError) as e:
        raise ValueError(f"Objective '{name}' must be numeric, got {resp[name]!r}") from e

    lo, hi, minflag = objectives_info[0]
    # Identical transform to bo.py: bounds check, map to [-1,1], flip if smaller is better.
    f = bo_normalize.normalize_objective_value(val, lo, hi, minflag, name=name)
    return float(f), float(val)

# -------------------- optimizer construction --------------------
def sobol_seed_points(n_samples):
    """Sampling-phase designs, drawn exactly as bo.py draws its initial data.

    Same Sobol call and same seed, so a DBO run and a BoTorch run configured
    identically visit the same sampling points and only diverge once the model
    takes over. n_samples points of a d-dimensional sequence (n=N, q=1); the
    former n=1, q=N drew ONE point of an N*d-dimensional sequence, which spreads
    no better than independent uniform draws.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1 for non-warm-start runs.")
    bounds = torch.stack(
        [torch.zeros(PROBLEM_DIM, dtype=torch.double),
         torch.ones(PROBLEM_DIM, dtype=torch.double)],
        dim=0
    )
    pts = draw_sobol_samples(bounds=bounds, n=n_samples, q=1, seed=SEED).squeeze(1)
    print("Initial Sobol X in [0,1]:", pts, flush=True)
    return [[float(v) for v in row] for row in pts]


def build_optimizer(seed_points, num_seed_points):
    """Map the Unity init settings onto DynamicBO.

    The search box is the canonical [0,1]^d, so the frame is identical to bo.py's;
    dbo_torch appends the time column itself. Validation iterations are scheduled on
    the global iteration index; DynamicBO never schedules one while seed points are
    still unspent, so the sampling phase is never displaced.
    """
    model_config = DBOModelConfig(
        spatial_kernel=DBO_SPATIAL_KERNEL,
        alpha_parameterization=DBO_ALPHA_PARAMETERIZATION,
        initial_alpha=DBO_INITIAL_ALPHA,
        stationary=DBO_STATIONARY_BASELINE,
    )
    config = DBOConfig(
        model=model_config,
        seed_points=seed_points,
        num_seed_points=num_seed_points,
        validation_every=DBO_VALIDATION_EVERY if DBO_VALIDATION_EVERY > 0 else None,
        exploration_ratio=EXPLORATION_RATIO,
        validation_confidence=DBO_VALIDATION_CONFIDENCE,
        validation_visited_only=DBO_VALIDATION_VISITED_ONLY,
        acquisition_time_offset=DBO_ACQUISITION_TIME_OFFSET,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        seed=SEED,
    )
    return DynamicBO(bounds=[(0.0, 1.0)] * PROBLEM_DIM, config=config)


def load_warm_start(dbo):
    """Replay warm-start CSV rows as the leading iterations of the time axis.

    Warm-start rows come from an EARLIER session and carry no timestamp, so the only
    coherent placement on a per-iteration time axis is in front of the live run: they
    become iterations 1..k and the live run continues at k+1. The temporal kernel then
    discounts them exactly as it discounts any other old observation, which is the
    behaviour you want — prior-session data should inform the model but not pin it.
    They are not written to ObservationsPerEvaluation.csv, matching bo.py: that file
    records the evaluations of this run.
    """
    if not CSV_PATH_PARAMETERS or not CSV_PATH_OBJECTIVES:
        raise ValueError("Warm start is enabled, but initial CSV paths are missing.")

    init_root = os.environ.get("BO_INIT_ROOT") or os.path.join(os.getcwd(), "InitData")
    x_path = os.path.join(init_root, CSV_PATH_PARAMETERS)
    y_path = os.path.join(init_root, CSV_PATH_OBJECTIVES)
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Warm-start parameter CSV not found: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Warm-start objective CSV not found: {y_path}")

    x_df = read_semicolon_csv(x_path, keys=parameter_names)
    y_df = read_semicolon_csv(y_path, keys=objective_names)

    missing_param_cols = [k for k in parameter_names if k not in x_df.columns]
    missing_obj_cols = [k for k in objective_names if k not in y_df.columns]
    if missing_param_cols:
        raise ValueError(f"Warm-start parameter CSV is missing columns: {missing_param_cols}")
    if missing_obj_cols:
        raise ValueError(f"Warm-start objective CSV is missing columns: {missing_obj_cols}")

    x_raw = x_df[parameter_names].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    y_raw = y_df[objective_names].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    if x_raw.shape[0] != y_raw.shape[0]:
        raise ValueError(f"Warm-start rows mismatch: parameters={x_raw.shape[0]}, objectives={y_raw.shape[0]}")
    if x_raw.shape[0] < 1:
        raise ValueError("Warm-start CSVs must contain at least one data row.")
    if not np.all(np.isfinite(x_raw)):
        raise ValueError("Warm-start parameter CSV contains NaN/Inf values.")
    if not np.all(np.isfinite(y_raw)):
        raise ValueError("Warm-start objective CSV contains NaN/Inf values.")

    x_norm = np.zeros_like(x_raw, dtype=np.float64)
    for j in range(PROBLEM_DIM):
        lo, hi = parameters_info[j]
        x_norm[:, j] = normalize_param_column(x_raw[:, j], lo, hi)

    lo, hi, minflag = objectives_info[0]
    y_norm = normalize_obj_column(y_raw[:, 0], lo, hi, minflag)

    if not np.all(np.isfinite(x_norm)):
        raise ValueError("Warm-start normalized parameters contain non-finite values.")
    if not np.all(np.isfinite(y_norm)):
        raise ValueError("Warm-start normalized objectives contain non-finite values.")

    for i in range(x_norm.shape[0]):
        f = float(y_norm[i])
        dbo.observe([float(v) for v in x_norm[i]], -f)  # cost = -f, DynamicBO minimises
        ALL_NORM_MAX.append(f)
    print(f"Warm start: replayed {x_norm.shape[0]} prior observation(s) as iterations "
          f"1..{x_norm.shape[0]} of the time axis.", flush=True)

# -------------------- logging --------------------
def best_objective_so_far():
    """Best normalized objective over every observation of this run (maximization).

    Kept bit-identical to bo.py's 'coverage' metric so the Unity progress display and
    the downstream analysis scripts behave the same. Note this is a best-EVER record:
    under drift the value that produced it may no longer be attainable, which is what
    the per-iteration alpha in DboDiagnosticsPerEvaluation.csv is there to expose.
    """
    if not ALL_NORM_MAX:
        print("Warning: no observations yet; reporting metric -1.0.", flush=True)
        return -1.0
    return max(ALL_NORM_MAX)


def record_observation(iteration, phase, f_max, x_norm):
    """Buffer one evaluation for ObservationsPerEvaluation.csv, then rewrite the file."""
    lo, hi, minflag = objectives_info[0]
    y_den = denormalize_to_original_obj(f_max, lo, hi, minflag)
    x_den = [denormalize_to_original_param(x_norm[j], parameters_info[j][0], parameters_info[j][1])
             for j in range(PROBLEM_DIM)]
    OBSERVATION_ROWS.append((
        iteration, phase,
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        y_den, x_den,
    ))
    write_observations_csv()


def write_observations_csv():
    """Rewrite ObservationsPerEvaluation.csv with globally correct IsBest flags.

    PROJECT_PATH is a freshly created run folder, so this file only ever holds the
    current run; rewriting it in full is simpler than bo.py's append-then-patch dance
    and produces the same artifact. IsBest competes over ALL observations, warm-start
    rows included, so a run whose best point came from the warm-start data has no
    TRUE row — same as bo.py.
    """
    obs_csv = os.path.join(PROJECT_PATH, "ObservationsPerEvaluation.csv")

    flags = []
    if ALL_NORM_MAX:
        best_norm = max(ALL_NORM_MAX)
        flags = ['TRUE' if abs(v - best_norm) < 1e-12 else 'FALSE' for v in ALL_NORM_MAX]
    tail = flags[-len(OBSERVATION_ROWS):] if OBSERVATION_ROWS else []

    rows = []
    for row, is_best in zip(OBSERVATION_ROWS, tail):
        iteration, phase, timestamp, y_den, x_den = row
        rows.append([USER_ID, CONDITION_ID, GROUP_ID, timestamp,
                     iteration, phase, is_best, y_den, *x_den])
    write_csv_rows(obs_csv, expected_observation_columns(), rows)


def metric_scale():
    """`Scale` column of the metric logs: the frame of BestObjective and the objective's direction."""
    if int(objectives_info[0][2]) == 1:
        return "normalized maximize-space [-1,1] (objective minimized: sign-flipped)"
    return "normalized maximize-space [-1,1] (objective maximized)"


def save_metric_to_file(metric_values, iteration):
    """Append the best-so-far metric of one evaluation, with the same columns as bo.py.

    BestObjective is the normalized [-1,1] maximize-space value Unity's coverage reports;
    BestObjectiveRaw is the same best observation in the objective's own units and direction.
    """
    best = metric_values[-1]
    lo, hi, minflag = objectives_info[0]
    raw = denormalize_to_original_obj(best, lo, hi, minflag) if ALL_NORM_MAX else ""
    scale = metric_scale()
    append_csv_rows(os.path.join(PROJECT_PATH, "BestObjectivePerEvaluation.csv"),
                    [[best, iteration, scale, raw]],
                    header=["BestObjective", "Iteration", "Scale", "BestObjectiveRaw"])
    # Legacy mirror for older analysis scripts that still read this file.
    append_csv_rows(os.path.join(PROJECT_PATH, "HypervolumePerEvaluation.csv"),
                    [[best, iteration, scale, raw]],
                    header=["Hypervolume", "Iteration", "Scale", "BestObjectiveRaw"])


def save_dbo_diagnostics(iteration, phase, observation, alpha, raw_value, suggest_seconds):
    """Append the DBO-specific per-iteration diagnostics, alpha first among them."""
    diag_csv = os.path.join(PROJECT_PATH, "DboDiagnosticsPerEvaluation.csv")
    write_data_to_csv(diag_csv, DBO_DIAGNOSTICS_FIELDS, [{
        'Iteration': iteration,
        'Phase': phase,
        'IsValidation': 'TRUE' if observation.is_validation else 'FALSE',
        # Empty during the sampling phase: no model has been fitted yet. Kept at 8
        # decimals because the interesting regime is just below 1: 0.99 already means
        # a 1% discount per iteration, which is a lot over a 40-iteration study.
        'Alpha': '' if alpha is None else round(float(alpha), 8),
        # Predicted/observed values are COSTS (= -objective in the canonical frame).
        'PredictedCost': '' if observation.predicted_y is None else round(float(observation.predicted_y), 6),
        'PredictedSd': '' if observation.predicted_sd is None else round(float(observation.predicted_sd), 6),
        'ObservedCost': round(float(observation.y), 6),
        'ObservedObjective': raw_value,
        'SuggestSeconds': round(float(suggest_seconds), 4),
    }])


def save_dbo_state(dbo):
    """Write DboRunState.json: provenance and an exact record of the optimizer.

    Records the dbo_torch/torch/botorch-rust/gpytorch versions next to the full config, RNG
    state and every observation with its prediction, so a run can be attributed to the
    library version that produced it and re-analysed offline (``DynamicBO.load``). The
    write is atomic; a failure (e.g. the file briefly locked by Unity's asset importer)
    only skips this snapshot, since provenance logging must never end a study.
    """
    path = os.path.join(PROJECT_PATH, DBO_STATE_FILENAME)
    try:
        dbo.save(path)
    except OSError as e:
        print(f"Warning: could not write {DBO_STATE_FILENAME}: {e}", flush=True)

# -------------------- main loop --------------------
def dbo_execute(conn, iterations, initial_samples):
    global PROJECT_PATH, OBSERVATIONS_LOG_PATH
    base = os.environ.get("BO_LOG_ROOT") or os.path.join(os.getcwd(), "LogData")
    condition_base = os.path.join(base, USER_LOG_ID, CONDITION_LOG_ID)
    os.makedirs(condition_base, exist_ok=True)
    PROJECT_PATH = get_unique_folder(condition_base, "run")
    OBSERVATIONS_LOG_PATH = os.path.join(PROJECT_PATH, "ObservationsPerEvaluation.csv")

    exec_csv = os.path.join(PROJECT_PATH, 'ExecutionTimes.csv')
    create_csv_file(exec_csv, ['Optimization', 'Execution_Time'])
    create_csv_file(os.path.join(PROJECT_PATH, 'DboDiagnosticsPerEvaluation.csv'),
                    DBO_DIAGNOSTICS_FIELDS)

    if WARM_START:
        # Warm-start rows already occupy the leading time slots, so no seed points.
        dbo = build_optimizer(None, 0)
        load_warm_start(dbo)
    else:
        dbo = build_optimizer(sobol_seed_points(initial_samples), initial_samples)
    save_dbo_state(dbo)

    metric_values = []  # best normalized objective per evaluation

    # ---- sampling phase: global iterations 1..initial_samples ----------------
    # suggest() replays the Sobol seed points here; observe() stamps each one with
    # time = its global iteration index. Nothing resets between phases.
    if not WARM_START:
        for i in range(initial_samples):
            print(f"---- Initial Sample {i+1}", flush=True)
            t0 = time.time()
            x = dbo.suggest()
            suggest_seconds = time.time() - t0
            f, raw_value = objective_function(conn, x, dbo.next_iteration)
            obs = dbo.observe(x, -f)  # cost = -f
            ALL_NORM_MAX.append(f)
            record_observation(obs.iteration, 'sampling', f, x)
            # One metric row per evaluation on the global index, as bo.py writes it.
            metric_values.append(best_objective_so_far())
            save_metric_to_file(metric_values, obs.iteration)
            save_dbo_diagnostics(obs.iteration, 'sampling', obs, dbo.alpha, raw_value, suggest_seconds)
            save_dbo_state(dbo)
            send_json_line(conn, {"type": "tempCoverage",
                                  "value": float(i + 1) / float(max(1, initial_samples))})

    # Validation iterations need a fitted model, so DynamicBO only schedules them once
    # the seed points (= the sampling phase) are spent. The schedule is evaluated on the
    # GLOBAL iteration index, which is also the model's time coordinate: with 5 sampling
    # iterations and dboValidationEvery=5, the first validation step is global iteration 10.

    best = best_objective_so_far()
    if WARM_START:
        # Baseline over the replayed rows, at the iteration of the last of them (as bo.py).
        metric_values.append(best)
        save_metric_to_file(metric_values, dbo.num_observations)
    send_json_line(conn, {"type": "coverage", "value": float(best)})

    # ---- optimization phase: global iterations continue from the sampling phase ----
    for it in range(1, iterations + 1):
        is_validation = dbo.is_validation_iteration()
        t0 = time.time()
        x = dbo.suggest()  # fits the GP (alpha included) and maximises LogEI at time t
        suggest_seconds = time.time() - t0
        write_data_to_csv(exec_csv, ['Optimization', 'Execution_Time'],
                          [{'Optimization': it, 'Execution_Time': suggest_seconds}])

        alpha = dbo.alpha
        print(f"---- Optimization {it} (global iteration {dbo.next_iteration}"
              f"{', validation' if is_validation else ''}): "
              f"alpha={'unfitted' if alpha is None else f'{alpha:.6f}'}", flush=True)

        f, raw_value = objective_function(conn, x, dbo.next_iteration)
        obs = dbo.observe(x, -f)  # cost = -f
        ALL_NORM_MAX.append(f)

        best = best_objective_so_far()
        metric_values.append(best)
        record_observation(obs.iteration, 'optimization', f, x)
        save_metric_to_file(metric_values, obs.iteration)
        save_dbo_diagnostics(obs.iteration, 'optimization', obs, alpha, raw_value, suggest_seconds)
        save_dbo_state(dbo)
        send_json_line(conn, {"type": "coverage", "value": float(best)})

    final_alpha = dbo.alpha
    print("DBO finished:", dict(
        observations=dbo.num_observations,
        alpha='unfitted' if final_alpha is None else round(float(final_alpha), 8),
        best_normalized_objective=best_objective_so_far(),
    ), flush=True)

    send_json_line(conn, {"type": "optimization_finished"})
    return metric_values, dbo

# -------------------- boot --------------------
def main():
    global N_INITIAL, N_ITERATIONS, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES, MC_SAMPLES, SEED
    global PROBLEM_DIM, NUM_OBJS
    global WARM_START, CSV_PATH_PARAMETERS, CSV_PATH_OBJECTIVES, WARM_START_OBJECTIVE_FORMAT
    global USER_ID, CONDITION_ID, GROUP_ID, USER_LOG_ID, CONDITION_LOG_ID
    global parameter_names, objective_names, parameters_info, objectives_info
    global DBO_SPATIAL_KERNEL, DBO_ALPHA_PARAMETERIZATION, DBO_INITIAL_ALPHA
    global DBO_ACQUISITION_TIME_OFFSET, DBO_VALIDATION_EVERY, DBO_VALIDATION_CONFIDENCE
    global DBO_VALIDATION_VISITED_ONLY, DBO_STATIONARY_BASELINE, EXPLORATION_RATIO

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    configure_listener_socket(s)
    conn = None
    try:
        if TORCH_THREADS < 1:
            raise ValueError(f"BO_TORCH_THREADS must be >= 1, got {TORCH_THREADS}")
        torch.set_num_threads(TORCH_THREADS)
        conn = accept_unity_connection(s, SOCKET_ACCEPT_TIMEOUT_SEC)
        init_msg = receive_init_message(conn, SOCKET_TIMEOUT_SEC)

        cfg = init_msg.get("config", {}) or {}
        N_INITIAL      = get_cfg_int(cfg, "numSamplingIterations", default=N_INITIAL)
        N_ITERATIONS   = get_cfg_int(cfg, "numOptimizationIterations", default=N_ITERATIONS)
        BATCH_SIZE     = get_cfg_int(cfg, "batchSize", default=BATCH_SIZE)
        NUM_RESTARTS   = get_cfg_int(cfg, "numRestarts", default=NUM_RESTARTS)
        RAW_SAMPLES    = get_cfg_int(cfg, "rawSamples", default=RAW_SAMPLES)
        MC_SAMPLES     = get_cfg_int(cfg, "mcSamples", default=MC_SAMPLES)
        SEED           = get_cfg_int(cfg, "seed", default=SEED)
        PROBLEM_DIM    = get_cfg_int(cfg, "nParameters", required=True)
        NUM_OBJS       = get_cfg_int(cfg, "nObjectives", required=True)
        WARM_START     = bool(cfg.get("warmStart", False))
        CSV_PATH_PARAMETERS = str(cfg.get("initialParametersDataPath") or "")
        CSV_PATH_OBJECTIVES = str(cfg.get("initialObjectivesDataPath") or "")
        WARM_START_OBJECTIVE_FORMAT = str(
            cfg.get("warmStartObjectiveFormat", WARM_START_OBJECTIVE_FORMAT) or "auto"
        ).strip().lower()

        # DBO-specific settings. Every one of them is optional: a Unity build that does
        # not know about this backend yet still produces a valid, sensible run.
        DBO_SPATIAL_KERNEL = get_cfg_str(cfg, "dboSpatialKernel", DBO_SPATIAL_KERNEL)
        DBO_ALPHA_PARAMETERIZATION = get_cfg_str(cfg, "dboAlphaParameterization", DBO_ALPHA_PARAMETERIZATION)
        DBO_INITIAL_ALPHA = get_cfg_float(cfg, "dboInitialAlpha", default=DBO_INITIAL_ALPHA)
        DBO_ACQUISITION_TIME_OFFSET = get_cfg_float(cfg, "dboAcquisitionTimeOffset", default=DBO_ACQUISITION_TIME_OFFSET)
        DBO_VALIDATION_EVERY = get_cfg_int(cfg, "dboValidationEvery", default=DBO_VALIDATION_EVERY)
        DBO_VALIDATION_CONFIDENCE = get_cfg_float(cfg, "dboValidationConfidence", default=DBO_VALIDATION_CONFIDENCE)
        DBO_VALIDATION_VISITED_ONLY = get_cfg_bool(cfg, "dboValidationVisitedOnly", default=DBO_VALIDATION_VISITED_ONLY)
        DBO_STATIONARY_BASELINE = get_cfg_bool(cfg, "dboStationaryBaseline", default=DBO_STATIONARY_BASELINE)
        EXPLORATION_RATIO = get_cfg_float(cfg, "explorationRatio", default=EXPLORATION_RATIO)

        if PROBLEM_DIM < 1:
            raise ValueError(f"nParameters must be >= 1, got {PROBLEM_DIM}")
        if NUM_OBJS != 1:
            raise ValueError(
                f"The DBO backend is single-objective: it models ONE drifting cost. "
                f"Got nObjectives={NUM_OBJS}. Configure exactly one objective, or use the "
                f"BoTorch/MetaTAF backends for multi-objective studies."
            )
        if N_INITIAL < 0 or N_ITERATIONS < 0:
            raise ValueError(f"Iteration counts must be non-negative, got sampling={N_INITIAL}, optimization={N_ITERATIONS}")
        if (not WARM_START) and N_INITIAL < 1:
            raise ValueError(
                "numSamplingIterations must be >= 1 when warmStart is disabled. "
                f"Got sampling={N_INITIAL}, warmStart={WARM_START}."
            )
        if NUM_RESTARTS < 1 or RAW_SAMPLES < 1:
            raise ValueError(
                f"numRestarts/rawSamples must be >=1, got {NUM_RESTARTS}/{RAW_SAMPLES}"
            )
        validate_raw_samples(NUM_RESTARTS, RAW_SAMPLES)
        if WARM_START_OBJECTIVE_FORMAT not in ("auto", "raw", "normalized_max", "normalized_native"):
            raise ValueError(
                "warmStartObjectiveFormat must be one of: auto, raw, normalized_max, normalized_native; "
                f"got '{WARM_START_OBJECTIVE_FORMAT}'"
            )
        if BATCH_SIZE != 1:
            print(f"Warning: batchSize={BATCH_SIZE} is not supported in this HITL loop; forcing batchSize=1.", flush=True)
            BATCH_SIZE = 1

        if DBO_SPATIAL_KERNEL not in ("rbf", "matern52"):
            raise ValueError(f"dboSpatialKernel must be 'rbf' or 'matern52', got '{DBO_SPATIAL_KERNEL}'")
        if DBO_ALPHA_PARAMETERIZATION not in ("decay", "direct"):
            raise ValueError(
                f"dboAlphaParameterization must be 'decay' or 'direct', got '{DBO_ALPHA_PARAMETERIZATION}'"
            )
        if DBO_STATIONARY_BASELINE:
            # alpha is pinned at 1 and the starting value is never used.
            if not (0.0 < DBO_INITIAL_ALPHA <= 1.0):
                raise ValueError(f"dboInitialAlpha must lie in (0, 1], got {DBO_INITIAL_ALPHA}")
        elif not (0.0 < DBO_INITIAL_ALPHA < 1.0):
            # Rejected here rather than at the first model fit, which would only happen
            # after the participant has completed the sampling phase.
            raise ValueError(
                f"dboInitialAlpha must lie in (0, 1), got {DBO_INITIAL_ALPHA}. Fitting can never "
                "move alpha away from exactly 1 (its gradient vanishes there), so the run would "
                "be stationary BO labelled as DBO. Use 0.99 (the reference value), or enable "
                "dboStationaryBaseline for a stationary control condition."
            )
        if not np.isfinite(DBO_ACQUISITION_TIME_OFFSET):
            raise ValueError(f"dboAcquisitionTimeOffset must be finite, got {DBO_ACQUISITION_TIME_OFFSET}")
        if not (0.0 < DBO_VALIDATION_CONFIDENCE < 1.0):
            raise ValueError(
                "dboValidationConfidence is a tail mass and must lie in (0, 1); "
                f"got {DBO_VALIDATION_CONFIDENCE} (pass 0.01, not 0.99)."
            )
        if not np.isfinite(EXPLORATION_RATIO) or EXPLORATION_RATIO < 0.0:
            raise ValueError(f"explorationRatio must be >= 0, got {EXPLORATION_RATIO}")
        if DBO_STATIONARY_BASELINE:
            print("Warning: dboStationaryBaseline is on; alpha is frozen at 1 and this run is a "
                  "stationary-BO control, not a DBO run.", flush=True)

        USER_ID, CONDITION_ID, GROUP_ID, USER_LOG_ID, CONDITION_LOG_ID = parse_user_ids(init_msg)

        parameters = init_msg.get("parameters", []) or []
        objectives = init_msg.get("objectives", []) or []

        parameter_names = [p.get("key") for p in parameters]
        objective_names = [o.get("key") for o in objectives]
        if len(set(parameter_names)) != len(parameter_names):
            raise ValueError("Duplicate parameter keys in init message.")
        if len(set(objective_names)) != len(objective_names):
            raise ValueError("Duplicate objective keys in init message.")
        overlap = sorted(set(parameter_names).intersection(set(objective_names)))
        if overlap:
            raise ValueError(f"Parameter and objective keys must be distinct. Overlap: {overlap}")
        # Keys become CSV columns next to the fixed ones; a key such as "Phase" would
        # duplicate a column and make the observation log ambiguous.
        reserved = sorted(set(parameter_names + objective_names).intersection(OBSERVATION_FIXED_COLUMNS))
        if reserved:
            raise ValueError(f"Parameter/objective keys collide with log columns: {reserved}. Rename them.")

        if len(parameter_names) != PROBLEM_DIM:
            raise ValueError(f"parameter_names len {len(parameter_names)} != nParameters {PROBLEM_DIM}")
        if len(objective_names) != NUM_OBJS:
            raise ValueError(f"objective_names len {len(objective_names)} != nObjectives {NUM_OBJS}")

        parameters_info = [parse_param_init(p.get("init")) for p in parameters]
        objectives_info = [parse_obj_init(o.get("init")) for o in objectives]
        # DynamicBO requires hi > lo on every axis; a frozen parameter has no search
        # dimension and must be removed from the study configuration.
        validate_parameter_bounds(parameter_names, parameters_info, "DBO")
        validate_objective_bounds(objective_names, objectives_info)

        context_cfg = init_msg.get("context") or {}
        if isinstance(context_cfg, dict) and bool(context_cfg.get("enabled", False)):
            raise ValueError(
                "Contextual optimization (LCE-M GP) is not supported by the DBO backend: "
                "DBO's extra input dimension is time, not a context embedding. "
                "Disable contextual optimization or use the BoTorch backend."
            )

        print("Init OK:", dict(
            BATCH_SIZE=BATCH_SIZE, NUM_RESTARTS=NUM_RESTARTS, RAW_SAMPLES=RAW_SAMPLES,
            N_ITERATIONS=N_ITERATIONS, MC_SAMPLES=MC_SAMPLES,
            N_INITIAL=N_INITIAL, SEED=SEED, PROBLEM_DIM=PROBLEM_DIM, NUM_OBJS=NUM_OBJS,
            WARM_START=WARM_START,
        ), flush=True)
        print("DBO settings:", dict(
            dboTorchVersion=dbo_torch.__version__,
            spatialKernel=DBO_SPATIAL_KERNEL,
            alphaParameterization=DBO_ALPHA_PARAMETERIZATION,
            initialAlpha=DBO_INITIAL_ALPHA,
            acquisitionTimeOffset=DBO_ACQUISITION_TIME_OFFSET,
            validationEvery=DBO_VALIDATION_EVERY,
            validationConfidence=DBO_VALIDATION_CONFIDENCE,
            validationVisitedOnly=DBO_VALIDATION_VISITED_ONLY,
            stationaryBaseline=DBO_STATIONARY_BASELINE,
            explorationRatio=EXPLORATION_RATIO,
        ), flush=True)
        if WARM_START:
            print(f"Time axis: replayed warm-start rows first, then live iterations; "
                  f"one continuous clock, optimization spans {N_ITERATIONS} live iterations.",
                  flush=True)
        else:
            print(f"Time axis: iterations 1..{N_INITIAL + N_ITERATIONS} "
                  f"(sampling 1..{N_INITIAL}, "
                  f"optimization {N_INITIAL + 1}..{N_INITIAL + N_ITERATIONS}); "
                  "one continuous clock across both phases.", flush=True)

        dbo_execute(conn, N_ITERATIONS, N_INITIAL)
    except StopRequested:
        pass  # Unity ended the study on purpose; every completed evaluation is logged
    finally:
        close_connection(conn)
        s.close()
        flush_pending_logs()


if __name__ == "__main__":
    main()

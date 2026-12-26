# bo.py — single-objective Bayesian Optimization (NDJSON protocol)
# Uses qLogNoisyExpectedImprovement.
# Logs observations to ObservationsPerEvaluation.csv ('IsBest' flag) and
# best-so-far metric to BestObjectivePerEvaluation.csv.
# Also mirrors the metric to legacy HypervolumePerEvaluation.csv for compatibility.

import itertools
import json
import socket
import time
import os
import numpy as np
import torch

# The model-library names below are BoTorch's. main() resolves BO_MODEL_LIBRARY once the
# context configuration is known and rebinds them to botorch_rs when that library runs
# (select_model_library; see bo_library.py).
from botorch.acquisition.logei import qLogNoisyExpectedImprovement  # LogNEI
from botorch.fit import fit_gpytorch_mll
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.sampling import draw_sobol_samples

import sys

# Sibling module imports must work both when running this file as a script and
# when loading it from another working directory (e.g. the test suite).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import context_support
import bo_kernels
import bo_normalize
# BoTorch or botorch-rust (BO_MODEL_LIBRARY), shared with mobo.py and MetaTAF.
import bo_library
# Warm-start loading, model construction, context bookkeeping and the observation-log append,
# shared with mobo.py.
import botorch_common
# Outcome limits, refused designs and settings the person chose, shared with mobo.py.
import person_choice
# Socket, NDJSON, init parsing and log-writing plumbing shared by every backend.
from bo_protocol import (
    SOCKET_ACCEPT_TIMEOUT_SEC, SOCKET_TIMEOUT_SEC, StopRequested,
    accept_unity_connection, append_csv_rows, close_connection, configure_listener_socket,
    create_csv_file, flush_pending_logs, get_cfg_bool, get_cfg_int, get_unique_folder,
    log_exists, parse_keys, parse_obj_init, parse_param_init, parse_user_ids, read_observation_log,
    receive_init_message, send_json_line,
    validate_objective_bounds, validate_parameter_bounds, validate_raw_samples,
    write_csv_rows, write_data_to_csv, write_dataframe_csv, write_log_text,
)

# -------------------- defaults (overwritten by Unity init) --------------------
N_INITIAL = 5
N_ITERATIONS = 10
BATCH_SIZE = 1
NUM_RESTARTS = 10
RAW_SAMPLES = 1024
# Matches Unity's default (was 512); used only when the init message omits mcSamples.
MC_SAMPLES = 128
SEED = 3

PROBLEM_DIM = None
NUM_OBJS = None  # must be 1

# derived at init
problem_bounds = None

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
objective_names = []   # the objective, then the outcomes that only have a limit
parameters_info = []   # [(lo, hi)]
objectives_info = []   # [(lo, hi, minimizeFlag)]  # minimizeFlag==1 means minimize in original scale
LIMITS = []            # person_choice.Limit
REFUSED_DESIGNS = []   # designs in [0,1]^d the person refused in this run

# contextual optimization (LCE-M GP); None => plain SingleTaskGP behaviour
CONTEXT_SETUP = None

# GP kernel preset and optional hierarchical parameter gating (bo_kernels.py)
KERNEL_PRESET = bo_kernels.DEFAULT_KERNEL_PRESET
PARAMETER_GATES = ()

# device
tkwargs = {"dtype": torch.double, "device": torch.device("cpu")}
device = torch.device("cpu")

# -------------------- threading --------------------
# Single-objective GPs at study sizes are too small for intra-op parallelism: one torch
# thread was 1.4-1.6x faster per suggestion with identical candidates (d=2..8, n=12..80),
# and leaves the remaining cores to Unity. BO_TORCH_THREADS overrides it. botorch_rs runs on
# the same number of threads: one thread takes 0.03-0.06 s per suggestion there.
TORCH_THREADS = int(os.environ.get("BO_TORCH_THREADS", "1"))

# -------------------- model library --------------------
# Names main() rebinds when the run uses botorch_rs (bind_model_library).
MODEL_LIBRARY_NAMES = (
    "qLogNoisyExpectedImprovement", "fit_gpytorch_mll", "optimize_acqf",
    "SobolQMCNormalSampler", "draw_sobol_samples",
)
MODEL_LIBRARY = bo_library.BOTORCH  # the library the names above belong to
MODEL_LIBRARY_INFO = None           # RunInfo.json's model_library block (select_model_library)
# Optimization iteration of the suggestion being computed; seeds botorch_rs's optimize_acqf.
OPTIMIZATION_ITERATION = 0

# Frame transforms live in bo_normalize so that this backend, mobo.py and the offline
# Meta-TAF source generators cannot drift apart. Thin wrappers keep the call sites
# (and the test suite) unchanged.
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


def fixed_observation_columns():
    return botorch_common.fixed_observation_columns(CONTEXT_SETUP, 'IsBest')


def expected_observation_columns():
    return fixed_observation_columns() + objective_names + parameter_names


def observation_context_cells():
    """Extra CSV cells for the context column (empty when contexts are disabled)."""
    return botorch_common.observation_context_cells(CONTEXT_SETUP)


def current_context_mask(x_sample):
    """Boolean numpy row mask of observations that belong to the current context."""
    return botorch_common.current_context_mask(x_sample, CONTEXT_SETUP)

# -------------------- objective evaluation --------------------
def objective_function(conn, x_tensor, iteration):
    """Send one design to Unity and block for the answer: (design in use, outcomes).

    ``iteration`` is the Iteration the design is logged under in ObservationsPerEvaluation.csv;
    Unity receives it with the parameters. The design in use is ``x_tensor`` unless the person
    used other settings. The outcomes (normalized, maximized) are the objective and then the
    outcomes that only have a limit; they are None if the person refused the design.
    """
    x = x_tensor.cpu().numpy()
    values = {}
    for i, name in enumerate(parameter_names):
        lo, hi = parameters_info[i]
        values[name] = denormalize_to_original_param(x[i], lo, hi, decimals=None)
    payload = {"type": "parameters", "values": values, "iteration": int(iteration),
               "supports": person_choice.SUPPORTS}
    print("Send parameters:", payload, flush=True)
    send_json_line(conn, payload)

    answer = person_choice.receive_answer(conn, x, iteration, parameter_names, parameters_info, PROJECT_PATH)
    if answer is None:
        raise RuntimeError("No objectives received from Unity.")
    used, resp = answer
    if resp is None:
        return x_tensor, None

    missing = [k for k in objective_names if k not in resp]
    if missing:
        raise KeyError(f"Unity objectives missing required key(s): {missing}")
    unexpected = sorted([k for k in resp.keys() if k not in set(objective_names)])
    if unexpected:
        raise KeyError(f"Unity objectives payload contains unexpected key(s): {unexpected}")
    # normalize to [-1,1] and maximize: the transform every backend applies to Unity's values
    fs = [bo_normalize.normalize_objective_value(resp[name], lo, hi, minflag, name=name)
          for name, (lo, hi, minflag) in zip(objective_names, objectives_info)]
    if used is not x:
        x_tensor = torch.tensor(used, dtype=torch.double)
    return x_tensor, torch.tensor(fs, dtype=torch.double)

# -------------------- data IO --------------------
def generate_initial_data(conn, n_samples, metric_values=None):
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1 for non-warm-start runs.")

    obs_csv = os.path.join(PROJECT_PATH, "ObservationsPerEvaluation.csv")
    if not log_exists(obs_csv):
        # NOTE: 'IsBest' replaces 'IsPareto'
        write_csv_rows(obs_csv, expected_observation_columns(), [])

    # n_samples points of a d-dimensional Sobol sequence (n=N, q=1). The former n=1, q=N
    # drew ONE point of an N*d-dimensional sequence, which spreads no better than
    # independent uniform draws.
    sobol_x = draw_sobol_samples(bounds=problem_bounds, n=n_samples, q=1, seed=SEED).squeeze(1)
    print("Initial Sobol X in [0,1]:", sobol_x, flush=True)
    designs = itertools.chain(
        sobol_x, person_choice.further_designs(draw_sobol_samples, problem_bounds, n_samples, SEED))

    used_x = []
    train_obj = []
    best_so_far, observed = -1.0, False  # of the designs within the limits
    for i in range(n_samples):
        print(f"---- Initial Sample {i+1}", flush=True)
        y = None
        while y is None:
            x, y = objective_function(conn, next(designs), i + 1)  # y: shape [outcomes]
            if y is None:
                REFUSED_DESIGNS.append(x)
        used_x.append(x)
        train_obj.append(y)

        x_np = x.cpu().numpy()
        y_np = y.cpu().numpy()  # normalized [-1,1]
        # denormalize the outcomes back to original scale for logging
        y_den = [denormalize_to_original_obj(v, *info) for v, info in zip(y_np, objectives_info)]
        x_den = [denormalize_to_original_param(x_np[j], parameters_info[j][0], parameters_info[j][1]) for j in range(PROBLEM_DIM)]

        if person_choice.within_limits(y_np[None], LIMITS)[0]:
            best_so_far, observed = max(best_so_far, float(y_np[0])), True
        row = [USER_ID, CONDITION_ID, GROUP_ID,
               time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
               i+1, 'sampling', *observation_context_cells(),
               'FALSE', *y_den, *x_den]
        append_csv_rows(obs_csv, [row])
        update_sampling_flags(obs_csv, train_obj)

        if metric_values is not None:
            metric_values.append(best_so_far)
            save_metric_to_file(metric_values, i + 1, observed)

        send_json_line(conn, {"type": "tempCoverage", "value": float(i+1)/float(max(1,n_samples))})

    train_x = torch.stack(used_x, dim=0)
    Y = torch.tensor(np.stack([t.numpy() for t in train_obj], axis=0), dtype=torch.double)  # shape [n, outcomes]
    if CONTEXT_SETUP is not None:
        # All freshly sampled observations belong to the current context.
        train_x = context_support.append_task_column(train_x, CONTEXT_SETUP.current_index)
    return train_x, Y

def update_sampling_flags(obs_csv, train_obj):
    """IsBest over the sampling rows so far: correct after every row, however the run ends."""
    flags = is_best_flags(np.stack([t.numpy() for t in train_obj], axis=0))
    df = read_observation_log(obs_csv)
    if len(df) >= len(flags):
        df.loc[df.index[:len(flags)], 'IsBest'] = flags
        write_dataframe_csv(obs_csv, df)

def load_data():
    """Warm-start CSVs -> (train_x, train_y) in the canonical frame (see botorch_common)."""
    return botorch_common.load_warm_start_data(
        CSV_PATH_PARAMETERS, CSV_PATH_OBJECTIVES, parameter_names, parameters_info,
        objective_names, objectives_info, CONTEXT_SETUP,
        normalize_param_column=normalize_param_column, normalize_obj_column=normalize_obj_column,
    )

# -------------------- model library --------------------
def bind_model_library(library):
    """Bind this module's model-library names (MODEL_LIBRARY_NAMES) to ``library``'s."""
    global MODEL_LIBRARY
    if library == MODEL_LIBRARY:
        return  # already bound (keeps names a test or caller replaced)
    names = bo_library.namespace(library)
    for name in MODEL_LIBRARY_NAMES:
        globals()[name] = getattr(names, name)
    MODEL_LIBRARY = library


def select_model_library(requested=None):
    """Resolve BO_MODEL_LIBRARY for this run and bind it; returns the library.

    Called once CONTEXT_SETUP is parsed: contextual mode runs on botorch_rs only where
    botorch_rs supports it (bo_library.resolve). Also sets botorch_rs's threads.
    """
    global MODEL_LIBRARY_INFO
    requested = bo_library.requested_library() if requested is None else requested
    contextual = CONTEXT_SETUP.embedding_source if CONTEXT_SETUP is not None else None
    library, reason = bo_library.resolve(
        requested,
        contextual=contextual,
        kernel_preset=KERNEL_PRESET,
        parameter_gates=PARAMETER_GATES,
    )
    warning = bo_library.fallback_message(requested, library, reason)
    if warning:
        print(warning, flush=True)
    bind_model_library(library)
    threads = bo_library.configure_rs_threads(library, TORCH_THREADS)
    MODEL_LIBRARY_INFO = bo_library.library_record(requested, library, reason, threads)
    print(f"Model library: {bo_library.describe(MODEL_LIBRARY_INFO)} ({reason})", flush=True)
    return library


def write_run_info():
    """RunInfo.json in the run folder: model library, versions and seed of this run."""
    info = MODEL_LIBRARY_INFO or bo_library.library_record(
        MODEL_LIBRARY, MODEL_LIBRARY, "bound without select_model_library()")
    payload = bo_library.run_info(
        "Backend/bo.py",
        SEED,
        info,
        kernel_preset=KERNEL_PRESET,
        parameter_gates=PARAMETER_GATES,
        limits=[limit.record for limit in LIMITS],
    )
    write_log_text(os.path.join(PROJECT_PATH, bo_library.RUN_INFO_FILENAME),
                   json.dumps(payload, indent=1, ensure_ascii=False, default=str))

# -------------------- model --------------------
def initialize_model(train_x, train_obj):
    mll, model = botorch_common.initialize_model(
        train_x,
        train_obj,
        CONTEXT_SETUP,
        library=MODEL_LIBRARY,
        kernel_preset=KERNEL_PRESET,
        parameter_gates=PARAMETER_GATES,
    )
    return person_choice.add_acceptance_output(
        mll, model, acquisition_baseline(train_x), REFUSED_DESIGNS, MODEL_LIBRARY)

# -------------------- acquisition (single-objective, LogNEI) --------------------
def optimize_candidates(model, sampler, X_baseline):
    if X_baseline.dim() == 3:
        X_baseline = X_baseline[0]
    acq = qLogNoisyExpectedImprovement(
        model=model,
        X_baseline=X_baseline,
        sampler=sampler,
        # tau=1e-3,  # optional smoothing
        **person_choice.acquisition_options(
            NUM_OBJS, len(objectives_info), LIMITS, REFUSED_DESIGNS, MODEL_LIBRARY),
    )
    candidates, _ = optimize_acqf(
        acq_function=acq,
        bounds=problem_bounds,
        q=BATCH_SIZE,
        num_restarts=NUM_RESTARTS,
        raw_samples=RAW_SAMPLES,
        # init_batch_limit scores the raw samples 128 at a time instead of batch_limit's 5:
        # same candidates, a fraction of the wait. batch_limit stays 5: polishing all restarts
        # in one batch saved < 0.1 s but ended at a different local optimum in ~1% of problems.
        # botorch_rs also gets a per-iteration seed (it ignores torch.manual_seed).
        options=bo_library.acqf_options(
            MODEL_LIBRARY, {"batch_limit": 5, "init_batch_limit": 128, "maxiter": 200},
            SEED, OPTIMIZATION_ITERATION,
        ),
        sequential=True,
    )
    return candidates.detach()  # in [0,1]

def acquisition_baseline(train_x):
    """Baseline design points for the acquisition function (task column stripped)."""
    return botorch_common.acquisition_baseline(train_x, CONTEXT_SETUP)

def current_mask_within_limits(train_x, train_y):
    """Boolean numpy mask of the current context's observations that meet the limits."""
    return current_context_mask(train_x) & person_choice.within_limits(outcome_matrix(train_y), LIMITS)

def best_current_context_objective(train_x, train_y):
    """Best normalized objective among current-context observations within the limits.

    Returns -1.0 (the normalized minimum) when there is none yet (e.g. a warm start that only
    contains other contexts, or designs that all broke a limit).
    """
    vals = outcome_matrix(train_y)[current_mask_within_limits(train_x, train_y), 0]
    if not len(vals):
        print(
            "Warning: no current-context observations within the limits yet; reporting metric -1.0."
            if LIMITS else "Warning: no current-context observations yet; reporting metric -1.0.",
            flush=True,
        )
        return -1.0
    return float(vals.max())

# -------------------- logging --------------------
def outcome_matrix(y):
    """[n, outcomes] numpy array of normalized outcomes (tensor or array)."""
    y = np.asarray(y.detach().cpu().numpy() if hasattr(y, "detach") else y, dtype=np.float64)
    return y.reshape(y.shape[0], -1)

def is_best_flags(y):
    """'TRUE' for the best observation within the limits (and its ties), otherwise 'FALSE'."""
    y = outcome_matrix(y)
    allowed = person_choice.within_limits(y, LIMITS)
    best = y[allowed, 0].max() if allowed.any() else None
    return ['TRUE' if ok and abs(v - best) < 1e-12 else 'FALSE' for v, ok in zip(y[:, 0], allowed)]

def save_xy(x_sample, y_sample, iteration):
    """Log the newest evaluation to ObservationsPerEvaluation.csv; returns its Iteration."""
    return botorch_common.append_optimization_observation(
        os.path.join(PROJECT_PATH, "ObservationsPerEvaluation.csv"), x_sample, y_sample,
        context_setup=CONTEXT_SETUP, parameters_info=parameters_info, objectives_info=objectives_info,
        id_cells=[USER_ID, CONDITION_ID, GROUP_ID], expected_columns=expected_observation_columns(),
        # Only current-context observations compete for IsBest; warm-start rows from
        # other contexts inform the model but are not part of this run's metric.
        flag_column='IsBest', current_context_flags=lambda y, ctx_mask: is_best_flags(outcome_matrix(y)[ctx_mask]),
    )

def metric_scale():
    """`Scale` column of the metric logs: the frame of BestObjective and the objective's direction."""
    if int(objectives_info[0][2]) == 1:
        return "normalized maximize-space [-1,1] (objective minimized: sign-flipped)"
    return "normalized maximize-space [-1,1] (objective maximized)"

def save_metric_to_file(metric_values, iteration, observed=True):
    """Append the best-so-far metric of one evaluation to the metric logs.

    BestObjective is the normalized [-1,1] maximize-space value Unity's coverage reports (kept
    for existing analysis scripts); BestObjectiveRaw is the same best observation in the
    objective's own units and direction, like every other log column. ``observed=False`` (no
    current-context observation within the limits yet) leaves BestObjectiveRaw empty.
    """
    best = metric_values[-1]
    lo, hi, minflag = objectives_info[0]
    raw = denormalize_to_original_obj(best, lo, hi, minflag) if observed else ""
    scale = metric_scale()
    append_csv_rows(os.path.join(PROJECT_PATH, "BestObjectivePerEvaluation.csv"),
                    [[best, iteration, scale, raw]],
                    header=["BestObjective", "Iteration", "Scale", "BestObjectiveRaw"])
    # Legacy mirror for older analysis scripts that still read this file.
    append_csv_rows(os.path.join(PROJECT_PATH, "HypervolumePerEvaluation.csv"),
                    [[best, iteration, scale, raw]],
                    header=["Hypervolume", "Iteration", "Scale", "BestObjectiveRaw"])

# -------------------- main loop --------------------
def bo_execute(conn, seed, iterations, initial_samples):
    global PROJECT_PATH, OBSERVATIONS_LOG_PATH, OPTIMIZATION_ITERATION
    base = os.environ.get("BO_LOG_ROOT") or os.path.join(os.getcwd(), "LogData")
    condition_base = os.path.join(base, USER_LOG_ID, CONDITION_LOG_ID)
    os.makedirs(condition_base, exist_ok=True)
    PROJECT_PATH = get_unique_folder(condition_base, "run")
    OBSERVATIONS_LOG_PATH = os.path.join(PROJECT_PATH, "ObservationsPerEvaluation.csv")
    REFUSED_DESIGNS.clear()
    write_run_info()

    exec_csv = os.path.join(PROJECT_PATH, 'ExecutionTimes.csv')
    create_csv_file(exec_csv, ['Optimization', 'Execution_Time'])

    torch.manual_seed(seed)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]), seed=SEED)

    metric_values = []  # best normalized objective per evaluation (current context only)

    if WARM_START:
        train_x, train_y = load_data()
    else:
        train_x, train_y = generate_initial_data(
            conn, n_samples=initial_samples, metric_values=metric_values
        )

    mll, model = initialize_model(train_x, train_y)

    best = best_current_context_objective(train_x, train_y)
    if WARM_START:
        # Baseline over the warm-start data, at the Iteration of the last current-context
        # warm-start row: the axis ObservationsPerEvaluation.csv uses (0 if none).
        metric_values.append(best)
        save_metric_to_file(metric_values, int(np.sum(current_context_mask(train_x))),
                            observed=current_mask_within_limits(train_x, train_y).any())
    send_json_line(conn, {"type": "coverage", "value": float(best)})

    for it in range(1, iterations + 1):
        OPTIMIZATION_ITERATION = it
        # The Iteration save_xy will log this design under: this run's rows so far + 1.
        iteration = int(np.sum(current_context_mask(train_x))) + 1
        new_y = None
        while new_y is None:
            t0 = time.time()
            botorch_common.fit_model(fit_gpytorch_mll, mll)
            new_x = optimize_candidates(model, sampler, X_baseline=acquisition_baseline(train_x))
            t_elapsed = time.time() - t0
            write_data_to_csv(exec_csv, ['Optimization', 'Execution_Time'],
                              [{'Optimization': it, 'Execution_Time': t_elapsed}])
            new_x, new_y = objective_function(conn, new_x[0], iteration)  # shapes [d], [outcomes]
            if new_y is None:  # refused: propose another design for the same iteration
                REFUSED_DESIGNS.append(new_x)
                mll, model = initialize_model(train_x, train_y)
        new_x = new_x.unsqueeze(0)
        if CONTEXT_SETUP is not None:
            new_x = context_support.append_task_column(new_x, CONTEXT_SETUP.current_index)
        train_x = torch.cat([train_x, new_x])
        train_y = torch.cat([train_y, new_y.unsqueeze(0)])  # shape [n+1, outcomes]

        best = best_current_context_objective(train_x, train_y)
        metric_values.append(best)
        # The metric row carries the same Iteration as the evaluation's observation row.
        save_metric_to_file(metric_values, save_xy(train_x, train_y, it),
                            observed=current_mask_within_limits(train_x, train_y).any())
        send_json_line(conn, {"type": "coverage", "value": float(best)})

        mll, model = initialize_model(train_x, train_y)

    send_json_line(conn, {"type": "optimization_finished"})
    return metric_values, train_x, train_y

# -------------------- boot --------------------
def main():
    global N_INITIAL, N_ITERATIONS, BATCH_SIZE, NUM_RESTARTS, RAW_SAMPLES, MC_SAMPLES, SEED
    global PROBLEM_DIM, NUM_OBJS, problem_bounds
    global WARM_START, CSV_PATH_PARAMETERS, CSV_PATH_OBJECTIVES, WARM_START_OBJECTIVE_FORMAT
    global USER_ID, CONDITION_ID, GROUP_ID, USER_LOG_ID, CONDITION_LOG_ID
    global parameter_names, objective_names, parameters_info, objectives_info
    global CONTEXT_SETUP, KERNEL_PRESET, PARAMETER_GATES, LIMITS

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
        WARM_START     = get_cfg_bool(cfg, "warmStart", default=False)
        CSV_PATH_PARAMETERS = str(cfg.get("initialParametersDataPath") or "")
        CSV_PATH_OBJECTIVES = str(cfg.get("initialObjectivesDataPath") or "")
        WARM_START_OBJECTIVE_FORMAT = str(
            cfg.get("warmStartObjectiveFormat", WARM_START_OBJECTIVE_FORMAT) or "auto"
        ).strip().lower()

        if PROBLEM_DIM < 1:
            raise ValueError(f"nParameters must be >= 1, got {PROBLEM_DIM}")
        if NUM_OBJS != 1:
            raise ValueError(f"bo.py expects exactly 1 objective, got {NUM_OBJS}")
        if N_INITIAL < 0 or N_ITERATIONS < 0:
            raise ValueError(f"Iteration counts must be non-negative, got sampling={N_INITIAL}, optimization={N_ITERATIONS}")
        if (not WARM_START) and N_INITIAL < 1:
            raise ValueError(
                "numSamplingIterations must be >= 1 when warmStart is disabled. "
                f"Got sampling={N_INITIAL}, warmStart={WARM_START}."
            )
        if NUM_RESTARTS < 1 or RAW_SAMPLES < 1 or MC_SAMPLES < 1:
            raise ValueError(
                f"numRestarts/rawSamples/mcSamples must be >=1, got {NUM_RESTARTS}/{RAW_SAMPLES}/{MC_SAMPLES}"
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

        USER_ID, CONDITION_ID, GROUP_ID, USER_LOG_ID, CONDITION_LOG_ID = parse_user_ids(init_msg)

        CONTEXT_SETUP = context_support.parse_context_config(init_msg)  # adds a log column
        outcomes_msg = person_choice.add_limited_outcomes(init_msg)
        n_limited_only = len(outcomes_msg["objectives"]) - len(init_msg.get("objectives") or [])
        parameters, objectives, parameter_names, objective_names = parse_keys(
            outcomes_msg, PROBLEM_DIM, NUM_OBJS + n_limited_only, fixed_observation_columns())
        parameters_info = [parse_param_init(p.get("init")) for p in parameters]
        objectives_info = [parse_obj_init(o.get("init")) for o in objectives]
        validate_parameter_bounds(parameter_names, parameters_info, "BoTorch")
        validate_objective_bounds(objective_names, objectives_info)
        LIMITS = person_choice.parse_limits(init_msg, objective_names, objectives_info)

        # RunInfo.json records the settings of the model that runs; contexts have their own model.
        KERNEL_PRESET, PARAMETER_GATES = bo_kernels.DEFAULT_KERNEL_PRESET, ()
        if CONTEXT_SETUP is None:
            KERNEL_PRESET = bo_kernels.parse_kernel_preset(cfg)
            PARAMETER_GATES = bo_kernels.parse_parameter_gates(parameters, parameter_names)
        else:
            init_root = os.environ.get("BO_INIT_ROOT") or os.path.join(os.getcwd(), "InitData")
            context_support.resolve_embeddings(CONTEXT_SETUP, init_root=init_root)
            print("Contextual optimization:", context_support.describe(CONTEXT_SETUP), flush=True)
            bo_kernels.warn_about_unused_settings(cfg, parameters, "contextual optimization")

        # normalized search box [0,1]^d
        problem_bounds = torch.stack(
            [torch.zeros(PROBLEM_DIM, dtype=torch.double),
             torch.ones (PROBLEM_DIM, dtype=torch.double)],
            dim=0
        )

        # BoTorch or botorch_rs, now that the context configuration is known.
        select_model_library()

        print("Init OK:", dict(
            BATCH_SIZE=BATCH_SIZE, NUM_RESTARTS=NUM_RESTARTS, RAW_SAMPLES=RAW_SAMPLES,
            N_ITERATIONS=N_ITERATIONS, MC_SAMPLES=MC_SAMPLES,
            N_INITIAL=N_INITIAL, SEED=SEED, PROBLEM_DIM=PROBLEM_DIM, NUM_OBJS=NUM_OBJS,
            KERNEL_PRESET=KERNEL_PRESET, PARAMETER_GATES=len(PARAMETER_GATES),
            MODEL_LIBRARY=bo_library.describe(MODEL_LIBRARY_INFO),
        ), flush=True)

        bo_execute(conn, SEED, N_ITERATIONS, N_INITIAL)
    except StopRequested:
        pass  # Unity ended the study on purpose; every completed evaluation is logged
    finally:
        close_connection(conn)
        s.close()
        flush_pending_logs()

if __name__ == "__main__":
    main()

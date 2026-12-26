# iBO Protocol, version 1

How an integration (Unity, Unreal, Python, or a program of your own) runs a human-in-the-loop study with the iBO
server. Version 1 is the protocol that Bayesian Optimization for Unity has used up to 1.9, written
down; the Unity integration already speaks it. The machine-readable form is
[`ibo-protocol-v1.schema.json`](ibo-protocol-v1.schema.json).

## Roles and session

- The **server** is `Backend/ibo_server.py` (it picks the optimizer backend from the init message) or one
  backend script (`bo.py`, `mobo.py`, `cabop_bo.py`, `cabop_mobo.py`, `meta_mobo.py`, `dbo.py`).
  It listens on **127.0.0.1**, port **56001** or `BO_PORT`, accepts **one** client and exits when the study ends.
- The **client** is the integration. It describes the study once, then shows each proposed design to a
  person and reports the measured objective values.
- The server prints `Server starts, waiting for connection...` on stdout right before it accepts.
  Launchers wait for that line; clients may also retry the connection for a few seconds.
- The server binds to loopback and has no authentication. Never expose it to a network.

## Framing

- TCP, UTF-8, one JSON object per line (NDJSON) ending in `\n`. `\r\n` and blank lines are tolerated.
- Every message is an object with a string `type`. Receivers **ignore unknown types**, so later
  versions can add messages. (The Unity and Unreal integrations still reject unknown server messages: the study stops.)
- Numbers are finite JSON numbers; `NaN` and `Infinity` are not allowed.
- A line may hold up to 64 MiB (`BO_MAX_RECV_BUF_BYTES`), enough for large context embeddings.

## Sequence

```
client                                         server
  | --- init -------------------------------->  |
  | <--------------------------- parameters ---  |  design to show
  |       the person experiences the design      |
  | --- objectives -------------------------->  |
  | <------------------------- tempCoverage ---  |  sampling progress, 0..1 (optional)
  | <----------------------------- coverage ---  |  optimization progress (optional)
  | <--------------------------- parameters ---  |  next design
  |              ... objectives / parameters ... |
  | <---------------- optimization_finished ---  |
  |                                  connection closed by the server
```

Instead of `objectives`, the client may send `refuse`: the person does not want this design. The server answers with
another design for the same `iteration`.

The client may send `stop` at any time instead of the next message: the server logs the reason and
ends; every completed evaluation stays logged. A `stop` in place of the init refuses the study.

## Client to server

### `init`

| Field | Type | Meaning |
|---|---|---|
| `type` | `"init"` | |
| `protocolVersion` | integer, optional | `1`. Absent means 1. |
| `config` | object | Study and optimizer settings (below) |
| `parameters` | array | Design parameters, in the order they are logged |
| `objectives` | array | Objectives, in the order they are logged |
| `user` | object | `userId`, `conditionId`, `groupId` (strings, default `"-1"`). Each study is logged in `<userId>/<conditionId>/run/` (`run_1`, `run_2`, ... for later runs); CABOP studies in `<userId>/<conditionId>/CABOP/<single or multi>/run/`. |
| `context` | object or null, optional | Contextual optimization (LCE-M GP), manual section 8.13 |
| `cabopGroupCosts` | array, optional | CABOP cost model per parameter group, manual section 8.7 |
| `limits` | array, optional | Outcomes that should stay above a minimum or below a maximum (below); only with `botorch` |

**Parameter**: `key` (unique string), `init: {"low", "high"}` with `low < high`, in the parameter's own
units. BoTorch optionally reads hierarchical parameter gating metadata: `gatedBy` (parent parameter key),
`gateThreshold` (normalized parent threshold in `[0, 1)`, default `0`), `gateNeutral` (normalized inactive
anchor `c_0` in `[0, 1]`, default `0`), and `gateSharpness` (`0` for a linear ramp, `> 0` for a smooth
logistic switch). CABOP also reads `group` (string), `tolerance` (fraction of the range, 0..1) and
`prefabValues` (numbers); `optSeqOrder` (integer) is informational.

**Objective**: `key` (unique, distinct from parameter keys), `init: {"low", "high", "minimize"}` with
`low <= high` and `minimize` 0 (larger is better) or 1 (smaller is better). CABOP's scalarized
multi-objective mode (above 0) and `goalWeighting` (0 or more) also read `weight` (default 1).

**Limit**: `key`, and `min`, `max` or both, in the outcome's own units and within its range. The key names an
objective, or a further outcome, such as the number of errors, that is measured but not optimized. Such an outcome
also needs its range, `init: {"low", "high"}`, and a value in every `objectives` message. The server prefers designs
that are likely to keep the limits. This does not guarantee an outcome: the sampling phase does not know the limits,
and the model learns from designs that break them. `IsBest`, `IsPareto` and `coverage` only count designs within all
limits.

Older clients may send `init` as a string, `"low,high"` or `"low,high,minimize"`; servers accept both.

**`config`** (unknown keys are ignored; the defaults are the Unity integration's):

| Key | Default | Applies to | Meaning |
|---|---|---|---|
| `optimizerBackend` | `"botorch"` | all | `botorch`, `cabop`, `meta-taf` or `dbo` |
| `kernelPreset` | `"default"` | botorch | GP covariance preset (`default`, `matern52_ard`, `matern32_ard`, `matern12_ard`, `matern32_dimscaled_ard`, `matern32_iso`, `rq_iso`, `shared_add_matern32`, `shared_add_inter_matern32`) |
| `goalWeighting` | `false` | botorch, 2 or more objectives | Optimize the weighted sum of the objectives instead of the Pareto front; a `goal` message changes the weights. Not with `context`. |
| `nParameters`, `nObjectives` | required | all | Must equal the array lengths |
| `numSamplingIterations` | 2·(nParameters+1) | all | Initial space-filling designs (Unity and the Python client send 2·(n+1); a server that receives no value uses 5) |
| `numOptimizationIterations` | 10 | all | Model-based designs after sampling |
| `seed` | 3 | all | Reproducibility |
| `batchSize` | 1 | botorch | Only 1 is supported in the human-in-the-loop loop |
| `numRestarts`, `rawSamples`, `mcSamples` | 10, 1024, 128 | botorch, meta-taf | Acquisition optimization |
| `warmStart`, `initialParametersDataPath`, `initialObjectivesDataPath`, `warmStartObjectiveFormat` | `false` | botorch, cabop, dbo | Start from earlier data (manual section 8.10) |
| `cabopObjectiveMode`, `cabopUseCostAwareAcquisition`, `cabopUpdateRule`, `cabopEnableCostBudget`, `cabopMaxCumulativeCost` | | cabop | Manual section 8.7 |
| `metaSourceDir`, `metaRequireSources`, `metaWeightMode`, `metaRho`, `metaTargetWeight`, `metaWarmupIters`, `metaDecayStartIter`, `metaDecayRate` | | meta-taf | Manual section 8.14 |
| `dboSpatialKernel`, `dboAlphaParameterization`, `dboInitialAlpha`, `dboAcquisitionTimeOffset`, `dboValidationEvery`, `dboValidationConfidence`, `dboValidationVisitedOnly`, `dboStationaryBaseline`, `explorationRatio` | | dbo | Manual section 8.15 |

`ibo_server.py` runs `bo.py` for `botorch` with one objective and `mobo.py` with more, `cabop_runtime`
for `cabop` (mode from `cabopObjectiveMode`), `meta_mobo_runtime` for `meta-taf` and `dbo_runtime` for
`dbo`. Each backend validates the rest and refuses an inconsistent study before the first design.

### `objectives`

`{"type": "objectives", "values": {"<objective key>": number, ...}}`, exactly once after each
`parameters` message, with one value per objective in the objective's own units (within its bounds).
Several measurements of one objective (questionnaire items) are averaged by the client first.

If the person used other settings than the proposed ones, because they changed the design or went back to an earlier
one, add them: `"parameters": {"<parameter key>": number, ...}`, in the parameters' own units and within their
ranges. A parameter that is left out kept its proposed value. The server logs these settings and learns from them.

### `refuse`

`{"type": "refuse", "reason": "<text, optional>"}`, instead of `objectives`: the person does not want to try or keep
this design. The next `parameters` message holds another design with the same `iteration`, so a refusal costs no
trial. In the sampling phase it is the next space-filling design. In the optimization phase the server also learns
which designs the person refuses and avoids similar ones. The number of refusals is not limited; send `stop` to end.

The server logs refusals and changed settings in `PersonChoices.csv`. `refuse`, `limits` and the used `parameters`
need the `botorch` optimizer. Its server lists them in `supports` (below); do not send them to a server that does not.
The other optimizers end the study with the reason in the console.

### `goal`

`{"type": "goal", "weights": {"<objective key>": number, ...}}`, only with `goalWeighting`: one weight of 0 or
more for every objective, not all 0. The server scales them to sum to 1. A weight is the value of the objective's
whole range (`low` to `high`), relative to the other objectives. Send it before the `objectives` of the current
design: the next design then follows the new goal, and all earlier ratings stay in use. A goal sent while the server
computes a design applies to the design after it. The server lists `goal` in `supports` when it understands this message.

### `stop`

`{"type": "stop", "reason": "<text, optional>"}`

## Server to client

| Message | Fields | Meaning |
|---|---|---|
| `parameters` | `values: {"<parameter key>": number}`, `iteration` (integer; every iBO server sends it, and the Unreal plugin requires it), `supports` (array of strings, optional) | The next design, in the parameters' own units within their bounds. `iteration` is the row's `Iteration` in `ObservationsPerEvaluation.csv`. `supports` names the optional parts this server understands: `limits`, `refuse`, `parameters` (used settings), `goal`. |
| `tempCoverage` | `value` (0..1) | Progress of the sampling phase; of the whole study with `cabop` |
| `coverage` | `value` (number) | Hypervolume of the observed designs (several objectives) or best objective value (one) |
| `optimization_finished` | | No further designs; the server closes the connection |

## Preferences file

With this file a person takes approved settings from one system to another. It is no protocol message, and other programs
can read and write it as well. The schema is [`ibo-preferences-v1.schema.json`](ibo-preferences-v1.schema.json).

```json
{
  "format": "ibo-preferences",
  "version": 1,
  "approved": "2026-12-26",
  "settings": [
    {"key": "volume", "label": "Volume of the voice", "unit": "dB", "value": 58, "max": 70, "origin": "chosen"},
    {"key": "lead", "label": "Time between message and start", "unit": "s", "value": 3.5, "origin": "learned"}
  ]
}
```

- Write only settings that the person approved, and nothing else about them.
- `min` and `max` are the person's own limits. Never show a value beyond them.
- Match settings by `key` and `unit`. Ignore keys that your system does not know, and never apply a value in another unit.
- `origin` says whether the value was learned from the person's ratings or set by the person.

## Errors and timeouts

Version 1 has no error message. A server that cannot run the study prints the reason to its console
and closes the connection; clients should show the server's console output (the launchers keep it).
The server waits up to `BO_ACCEPT_TIMEOUT_SEC` (300 s) for the connection and up to
`BO_SOCKET_TIMEOUT_SEC` (3600 s) for each message.

## Server environment

| Variable | Default | Meaning |
|---|---|---|
| `BO_PORT` | 56001 | Listening port; Unity passes its **Optimizer TCP Port**, Unreal its launcher's `--port` (both default to 56001) |
| `BO_LOG_ROOT` | `./LogData` | Root of the run folders (`user` above; manual section 8.12) |
| `BO_INIT_ROOT` | `./InitData` | Warm-start files and context data |
| `BO_ACCEPT_TIMEOUT_SEC`, `BO_SOCKET_TIMEOUT_SEC`, `BO_MAX_RECV_BUF_BYTES` | 300, 3600, 64 MiB | Limits above |
| `BO_MODEL_LIBRARY` | `botorch` | `botorch`, `botorch_rs` (botorch-rust) or `auto`; a study factor, never changed within a study (`Backend/bo_library.py`) |
| `BO_TORCH_THREADS` | | Threads for BO and DBO (default 1) and for botorch-rust; MOBO and MetaTAF on BoTorch use PyTorch's default |

## Implementations

| Side | Where |
|---|---|
| Server | `Backend/ibo_server.py` and the backends next to it; `tools/sync_backends.py` copies them into the engines |
| Unity client | `Unity/Assets/iBO/Scripts/SocketNetwork.cs`, started by `PythonStarter.cs` |
| Unreal client | `Unreal/Plugins/BayesianOptimization/Source/BayesianOptimization/Private/BoProtocol.cpp` and `BoTransport.cpp`, started by `Unreal/launch_backend.py` |
| Python client | `Python/interactive_bo/client.py`, launcher `Python/interactive_bo/server.py` |

## Planned for version 2

Not part of version 1; listed so integrations can prepare:

- an `error` message, so clients can show why a study was refused;
- a `hello` handshake announcing the server's version and capabilities;
- client-driven commands (`suggest`, `observe`) for pairwise preferences and designer steering;
- a WebSocket transport for browsers.

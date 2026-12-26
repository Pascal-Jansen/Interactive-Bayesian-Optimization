# iBO for Python (`interactive-bo`)

The Python client for the [iBO protocol](../protocol/README.md) and a launcher for the iBO server
(`Backend/ibo_server.py`). Any program that can show a design to a person and measure the response can run a study
with it, without a game engine: experiment scripts, PsychoPy, robot or lab-hardware controllers.

## Install

From the repository root (the launcher finds `Backend/` there):

```bash
python -m pip install ./Python
```

For development, install it editable (`python -m pip install -e ./Python`). The client needs only the standard library
and runs on Python 3.9 or newer. The server needs **Python 3.13** with the packages of
[Backend/requirements.txt](../Backend/requirements.txt); pass that interpreter as `python` (`--python`).

## Use

```python
from interactive_bo import IboClient, Objective, Parameter, Study, launch_server

study = Study(
    parameters=[Parameter("size", 0.2, 2.0), Parameter("contrast", 0.0, 1.0)],
    objectives=[Objective("usability", 0, 100), Objective("time", 0, 10, minimize=True)],
    sampling_iterations=4, optimization_iterations=10, user_id="P01", condition_id="A",
)

with launch_server(python="/path/to/python-with-the-requirements") as server:
    with IboClient(port=server.port) as client:
        client.start(study)
        while (design := client.next_design()) is not None:
            client.report(run_trial_with_participant(design.values))  # {"usability": ..., "time": ...}
```

- `Study` builds the init message. `backend=` selects the optimizer (`botorch`, `cabop`, `dbo`, `meta-taf`);
  `config={...}` passes further settings (backend options, warm start) and `extra={...}` further init fields
  (`context`, `cabopGroupCosts`), as listed in the protocol.
- `Study(..., kernel_preset="matern32_iso")` and `Parameter("size", 0, 1, gated_by="opacity")` set the kernel preset and
  dependent parameters ([manual 8.17](../docs/unity-manual.md#817-kernel-presets-and-dependent-parameters)).
- A participant can refuse or change a design, and outcomes can have limits ([below](#limits-and-the-participants-own-choice)).
- `Study(..., goal_weights={"comfort": 4, "learning": 1})` optimizes the weighted sum of the objectives instead of the
  Pareto front. `client.set_goal({"comfort": 1, "learning": 4})`, called before `report()`, changes the goal and keeps all
  earlier ratings in use ([manual 8.18](../docs/unity-manual.md#818-goals-that-change-during-a-study)).
- A participant can take the learned settings to another study ([below](#settings-that-a-participant-takes-along)).
- A participant can answer on a web page, with their own screen reader ([below](#answers-on-a-web-page)).
- `run_study(study, evaluate, port=...)` runs the whole loop with a function.
- The run logs land in `<log_root>/<userId>/<conditionId>/run/` (default `log_root`: `./LogData`; CABOP adds
  `CABOP/single/` or `CABOP/multi/` before `run/`), in the same format as the Unity integration.
- `client.report()` raises a `ValueError` for a missing or misspelt objective and for a value outside its range, and
  sends nothing: correct the values and report again.
- `client.stop("reason")` ends a study early; leaving the `with` blocks lets the server save its logs first.
- `launch_server` looks for the backend in `IBO_BACKEND_DIR`, then in the repository the package lives in, then in
  `./Backend`; pass `backend_dir=` to use another copy.

## Limits and the participant's own choice

These options need `backend="botorch"`, with one or more objectives.

```python
from interactive_bo import Limit

study = Study(
    parameters=[Parameter("speed", 0.2, 2.0), Parameter("volume", 0, 100)],
    objectives=[Objective("comfort", 1, 7)],
    limits=[Limit("comfort", minimum=3), Limit("errors", maximum=2, low=0, high=10)],
    sampling_iterations=6, optimization_iterations=12,
)
...
        while (design := client.next_design()) is not None:
            answer = show_to_participant(design.values)
            if answer.refused:
                client.refuse("too loud")
            else:
                client.report({"comfort": answer.comfort, "errors": answer.errors}, used=answer.changed_settings)
```

- `Limit` names an objective, or a further outcome that is measured but not optimized (`errors`). iBO then prefers
  designs that are likely to keep the limit. It learns this from the ratings, so some designs still break the limit,
  above all in the sampling phase. In a simulation with 24 people, 23 of whom preferred settings beyond the limit, 26%
  of the optimized designs broke it, against 87% without the limit. **A limit is no safety function:** exclude
  dangerous settings with the parameter ranges, or check each design before you show it.
- `client.refuse(reason)` skips a design without using up a trial. iBO proposes another one and, in the optimization
  phase, avoids similar designs.
- `used={"volume": 40}` reports the settings that the participant changed before the rating. To let a participant go
  back to an earlier design, show that design and report all its settings as `used`. iBO learns from the settings in use.
- Refusals and changed settings are logged in `PersonChoices.csv`, with the proposed and the used settings.
  `ObservationsPerEvaluation.csv` holds the used settings, and `IsBest` and `IsPareto` only mark designs within the limits.

## Settings that a participant takes along

After a study, participants can take their settings to another system. They read what iBO learned, correct it, set limits
and save a file with the settings that they choose. The next study starts from these settings and stays within the limits.

```python
from interactive_bo import Parameter, Preferences

# First system: write the page and open it for the participant.
study = Study(parameters=[Parameter("volume", 40, 80, label="Volume of the voice", unit="dB")], ...)
Preferences.from_log(study, "LogData/P01/A/run").write_page("P01.html")

# Second system: read the file that the participant saved.
own = Preferences.load("my-settings.json")
study = own.limit(second_study)
history = run_study(study, run_trial_with_participant, port=server.port, start=own.start(study))
```

- `from_log` takes the design that Unity's final design round would show
  ([manual 8.10.8](../docs/unity-manual.md#8108-final-design-round-optional)). It also reads the logs of Unity and
  Unreal, if `study` has the same parameters and objectives.
- The page works without a server or a network, with a keyboard and with a screen reader. No setting is chosen in advance.
  For another language, translate a copy of `interactive_bo/preferences.html` and pass it as `template=`.
- The participant's limits cut the ranges of the parameters. Unlike a `Limit`, they therefore hold in every trial.
- Both systems need the same key and unit for a setting. `load(..., names={"volume": "voice_volume"})` renames a key.
  iBO converts no units and refuses a file with another unit. The
  [GPII Common Terms](https://remexlabs.github.io/GTx_HDM1.2aX/gpii-common-terms) define names and units for common
  settings, such as `speechRate` in words per minute.
- The [file](../protocol/README.md#preferences-file) holds one approved value for each setting, and no name, ID or
  rating. A warm start carries over all ratings instead, and needs the same parameters.
- The first trial with `start` needs `backend="botorch"`. In your own loop, show the settings in the first trial and
  report them: `client.report(values, used=own.start(study))`.

## Answers on a web page

Participants can start each design and answer the questions on a page in the browser of their own phone or computer, with
the screen reader, magnification or keyboard that they know. Your program presents the design:

```python
from interactive_bo import Question, run_page_study

def show(settings):  # returns when the presentation has ended
    speaker.play("please-cross.wav", volume=settings["volume"])

questions = [Question("comfort", "How pleasant was it?", "very unpleasant", "very pleasant"),
             Question("effort", "How hard was it to understand?", "not at all", "extremely")]

with launch_server(python="/path/to/python-with-the-requirements") as server:
    history = run_page_study(study, show, questions, change=["volume"], port=server.port,
                             caption=lambda settings: "A voice says: Please cross.", page_host="192.168.0.12")
```

- iBO prints the address of the page. `page_host` is the address of your computer in the participant's network. Without
  it, only your computer can open the page. The connection is not encrypted, so use a network that you trust.
- A `Question` measures an objective or a limited outcome of the study. Several questions with the same key are averaged.
  Whole numbers up to 10 apart, such as 1 to 7, become a choice, and other ranges a number to type in.
- `show` can return further outcomes that it measured, such as `{"errors": 2}`. It runs in the thread that called
  `run_page_study`, so it can use a window or a serial port.
- `change` lists the parameters that the participant may change before they answer. They can also skip a design. Both need
  `backend="botorch"` ([above](#limits-and-the-participants-own-choice)).
- `caption` is a text on the page for people who do not hear the design, for example the words of a voice.
- The participant starts each design, and the page keeps a screen reader silent until `show` returns, because its voice
  would cover a sound. We checked the page with the keyboard alone, with axe-core and with the screen reader Orca in
  Chromium. Test it with the devices of your participants before a study.
- For another language, translate a copy of the folder `interactive_bo/rating_page` and pass it as `page=`.

**A choice instead of a rating.** `run_pair_study` lets the participant start two versions and choose one of them, "No
difference" or "I cannot decide". The optimizer learns from the choice and proposes the next pair. This needs NumPy
(`python -m pip install "./Python[simulation]"`) and no iBO server:

```python
from interactive_bo import run_pair_study
from interactive_bo.multifidelity_preferential import PreferentialPairwiseOptimizer

optimizer = PreferentialPairwiseOptimizer(study.parameters)
choices = run_pair_study(optimizer, show, trials=20, log="P01.csv", page_host="192.168.0.12")
best = optimizer.best_design()
```

- `log` is a new CSV file with both versions and the choice of every trial. The order of the two versions is random.
- "No difference" is one vote for each version. After "I cannot decide" the model learns nothing, and similar pairs are not
  proposed again. We simulated 60 people who only notice large differences, with the BoTorch model and 20 choices each.
  The final design lost 2.4% of the range between their worst and best design with "No difference", 6.5% with "I cannot
  decide", and 9.7% if they had to guess.
- `answers` holds the names of the versions and of the two other answers, for example in another language.

**Your own page**, such as a jsPsych experiment, can replace it (`page="my-folder"`, with an `index.html`). It uses these
addresses, relative to its own. `show` can be `None` if the page presents the designs itself.

| Request | JSON body | Reply |
|---|---|---|
| `GET trial` | | The current trial, once the design is ready and no presentation is running: `id`, `trial`, `trials`, `settings`, `changes`, `shown`, `questions`, `change`, `refuse`. At the end `{"finished": true}` |
| `POST play` | `id`, `changes` (settings that the participant changed) | `caption`, before the presentation starts |
| `POST answer` | `id`, `answers` (one number for each question, in their order) | `{}`, or status 409 if the trial has already been answered |
| `POST refuse` | `id`, `reason` | as for `answer` |

In a trial with two versions, `versions` holds their names, `settings` and `shown` have one entry for each of them, and
`questions[0].answers` names the four answers, which the page sends as 0 to 3. `POST play` also needs `version` (0 or 1).

## Simulated trials

If you can simulate your study, for example with a simulated user, the simulation can take over part of the trials.

**Simulation first, then the participant.** `run_sim_warmstarted_study` evaluates the first `sim_trials` trials of the
study in the simulation and the others with the participant:

```python
from interactive_bo import run_sim_warmstarted_study

history = run_sim_warmstarted_study(
    study, simulate_trial, run_trial_with_participant, sim_trials=8,
    server_options={"python": "/path/to/python-with-the-requirements"},
)
```

- It starts the server itself, once for each part. The simulation is logged as a study of its own, under the condition
  ID `<condition_id>_simulation`.
- The participant's study starts from the simulated data but treats it as a separate context
  ([manual 8.13](../docs/unity-manual.md#813-contextual-optimization-and-context-embeddings-lce-m-gp)). The model learns
  how far the simulation agrees with the participant, and the participant's log, `IsBest` and `IsPareto` contain only
  the participant's trials.
- It needs `backend="botorch"` and at least one trial with the participant.
- Simulated trials help only if the simulation finds good designs in the same region as people do. In our tests with a
  simulation whose best design was a quarter of the range away, the study ended with worse designs than a study with
  the participant alone. Compare both on a few designs first (`SimToRealCalibrator`, below).

**Several simulated conditions per design.** `run_multicondition_study` evaluates each design under several conditions,
such as disturbances or postures, and reports one combined score: the mean, the worst condition, the mean made worse by
the spread (`mean_std`), or the mean of the worst share (`cvar`). It connects to a running server like `run_study`.

**Analysis and further optimizers** need NumPy (`python -m pip install "./Python[simulation]"`):

- `interactive_bo.sim_study`: `SimToRealCalibrator` compares simulated with measured values and corrects the simulation;
  `select_diverse_pareto_designs` picks a few different good designs; `summarize_parameter_tradeoffs` shows how each
  parameter relates to each objective. `StudyResult.from_history(history)` turns the history of a study into their input.
- `interactive_bo.multifidelity_preferential`: `MultiFidelitySurrogateOptimizer` decides for each trial whether the
  simulation or the participant is worth its cost; `PreferentialPairwiseOptimizer` learns from "A or B?" answers
  ([with a page for the participant](#answers-on-a-web-page)). Your script calls them directly: they work without the iBO
  server, so your script also has to save the data. With torch and BoTorch installed they use BoTorch's models, otherwise
  a simpler NumPy model.

## Command line

Run a complete study with a simulated participant:

```bash
ibo demo --python /path/to/python-with-the-requirements
```

Run the server for another program to connect to (one study per start):

```bash
ibo serve --python /path/to/python-with-the-requirements --port 56001
```

`python -m interactive_bo` works the same way without the `ibo` command.

## Tests

The tests of the simulation analysis are skipped without NumPy. The end-to-end tests run real studies when `IBO_TEST_PYTHON` points to an interpreter with the requirements:

```bash
python -m unittest discover Python/tests
```

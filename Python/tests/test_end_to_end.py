"""End-to-end: real studies through ibo_server.py and the Python client, without any engine.

Runs only when IBO_TEST_PYTHON names an interpreter with the optimizer stack (torch, botorch, ...),
e.g. the private environment Unity creates, or a CI job that installs requirements.txt.
"""

import csv
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from interactive_bo import (  # noqa: E402
    IboClient, Limit, Objective, Parameter, Preferences, Study, launch_server, run_sim_warmstarted_study, run_study,
)
from interactive_bo.demo import STUDY_OBJECTIVES, STUDY_PARAMETERS, simulated_participant  # noqa: E402

PYTHON = os.environ.get("IBO_TEST_PYTHON")


def can_import(modules):
    if not PYTHON:
        return False
    probe = subprocess.run([PYTHON, "-c", f"import {modules}"], capture_output=True, timeout=300)
    return probe.returncode == 0


@unittest.skipUnless(can_import("torch, botorch, gpytorch, moocore, pandas"), "set IBO_TEST_PYTHON to an interpreter with the optimizer stack")
class EndToEndTests(unittest.TestCase):
    def run_and_check(self, study, evaluate, expected_designs):
        with tempfile.TemporaryDirectory() as tmp:
            log_root = pathlib.Path(tmp) / "LogData"
            with launch_server(python=PYTHON, log_root=log_root, ready_timeout=300) as server:
                history = run_study(study, evaluate, port=server.port, timeout=600)
                code = server.wait(timeout=120)
            output = "\n".join(server.output)
            self.assertEqual(code, 0, output)
            self.assertEqual([h["iteration"] for h in history], list(range(1, expected_designs + 1)), output)
            for row in history:
                for p in study.parameters:
                    self.assertTrue(p.low <= row["parameters"][p.key] <= p.high, (p.key, row))
            log = log_root / study.user_id / study.condition_id / "run" / "ObservationsPerEvaluation.csv"
            self.assertTrue(log.is_file(), output)
            with open(log, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), expected_designs, output)
            return history, output

    def test_goal_change_moves_the_designs(self):
        """Comfort peaks at 0.2 and learning at 0.8: the designs follow the goal without a second sampling phase."""
        study = Study([Parameter("pace", 0, 1)], [Objective("comfort", 0, 1), Objective("learning", 0, 1)],
                      sampling_iterations=4, optimization_iterations=8, user_id="goal",
                      goal_weights={"comfort": 1, "learning": 0})
        for library in ("botorch", "botorch_rs"):
            with self.subTest(library=library), tempfile.TemporaryDirectory() as tmp:
                with launch_server(python=PYTHON, log_root=tmp, ready_timeout=300,
                                   env={"BO_MODEL_LIBRARY": library}) as server:
                    designs = []
                    with IboClient(port=server.port, timeout=600) as client:
                        client.start(study)
                        while (design := client.next_design()) is not None:
                            designs.append(design.values["pace"])
                            if len(designs) == 8:
                                client.set_goal({"comfort": 0, "learning": 1})
                            client.report({"comfort": 1 - (designs[-1] - 0.2) ** 2,
                                           "learning": 1 - (designs[-1] - 0.8) ** 2})
                    self.assertEqual(server.wait(timeout=120), 0, "\n".join(server.output))
                self.assertAlmostEqual(designs[7], 0.2, delta=0.1)
                self.assertGreater(designs[8], 0.5)  # the first design after the change already follows it
                self.assertAlmostEqual(designs[-1], 0.8, delta=0.1)
                run = pathlib.Path(tmp) / "goal" / "-1" / "run"
                with open(run / "GoalWeightsPerEvaluation.csv", newline="", encoding="utf-8") as f:
                    goals = [(int(r["Iteration"]), float(r["comfort"]), float(r["learning"]))
                             for r in csv.DictReader(f, delimiter=";")]
                self.assertEqual(goals, [(i, float(i < 8), float(i >= 8)) for i in range(1, 13)])
                with open(run / "ObservationsPerEvaluation.csv", newline="", encoding="utf-8") as f:
                    best = [float(r["pace"]) for r in csv.DictReader(f, delimiter=";") if r["IsBest"] == "TRUE"]
                self.assertEqual(len(best), 1)
                self.assertAlmostEqual(best[0], 0.8, delta=0.1)

    def test_goal_with_a_limit_and_a_refusal(self):
        """Learning peaks at 0.8, but errors stay within the limit only below 0.6, and one design is refused."""
        study = Study([Parameter("pace", 0, 1)], [Objective("comfort", 0, 1), Objective("learning", 0, 1)],
                      sampling_iterations=4, optimization_iterations=8, user_id="goal",
                      goal_weights={"comfort": 0, "learning": 1}, limits=[Limit("errors", maximum=6, low=0, high=10)])
        for library in ("botorch", "botorch_rs"):
            with self.subTest(library=library), tempfile.TemporaryDirectory() as tmp:
                with launch_server(python=PYTHON, log_root=tmp, ready_timeout=300,
                                   env={"BO_MODEL_LIBRARY": library}) as server:
                    designs, refused = [], False
                    with IboClient(port=server.port, timeout=600) as client:
                        client.start(study)
                        while (design := client.next_design()) is not None:
                            if len(designs) == 6 and not refused:
                                refused = True
                                client.refuse("not now")
                                continue
                            pace = design.values["pace"]
                            designs.append(pace)
                            client.report({"comfort": 1 - (pace - 0.2) ** 2, "learning": 1 - (pace - 0.8) ** 2,
                                           "errors": 10 * pace})
                    self.assertEqual(server.wait(timeout=120), 0, "\n".join(server.output))
                with open(pathlib.Path(tmp) / "goal" / "-1" / "run" / "ObservationsPerEvaluation.csv", newline="",
                          encoding="utf-8") as f:
                    best = [float(r["pace"]) for r in csv.DictReader(f, delimiter=";") if r["IsBest"] == "TRUE"]
                self.assertEqual((len(designs), len(best)), (12, 1))
                self.assertEqual(round(best[0], 4), round(max(d for d in designs if d <= 0.6), 4))
                self.assertGreater(best[0], 0.45)

    def test_warm_start_reuses_ratings_under_another_goal(self):
        """Ratings of an earlier session serve a new goal: the first design is already near the new optimum."""
        study = Study([Parameter("pace", 0, 1)], [Objective("comfort", 0, 1), Objective("learning", 0, 1)],
                      sampling_iterations=0, optimization_iterations=2, user_id="goal",
                      goal_weights={"comfort": 0, "learning": 1})
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pace = [0.0, 0.2, 0.35, 0.6, 1.0]
            for name, header, rows in (("p.csv", "pace", [[x] for x in pace]),
                                       ("o.csv", "comfort;learning", [[1 - (x - 0.2) ** 2, 1 - (x - 0.8) ** 2] for x in pace])):
                (root / name).write_text("\n".join([header] + [";".join(map(str, r)) for r in rows]) + "\n", encoding="utf-8")
            study.config.update(warmStart=True, warmStartObjectiveFormat="raw",
                                initialParametersDataPath=str(root / "p.csv"), initialObjectivesDataPath=str(root / "o.csv"))
            with launch_server(python=PYTHON, log_root=root / "log", ready_timeout=300) as server:
                history = run_study(study, lambda x: {"comfort": 1 - (x["pace"] - 0.2) ** 2,
                                                      "learning": 1 - (x["pace"] - 0.8) ** 2}, port=server.port, timeout=600)
                self.assertEqual(server.wait(timeout=120), 0, "\n".join(server.output))
            self.assertAlmostEqual(history[0]["parameters"]["pace"], 0.8, delta=0.1)

    def test_simulation_before_the_participant(self):
        def score(x):
            return 1 - (x["a"] - 0.6) ** 2

        for objectives in (["q"], ["q", "r"]):
            with self.subTest(objectives=len(objectives)), tempfile.TemporaryDirectory() as tmp:
                study = Study([Parameter("a", 0, 1)], [Objective(key, 0, 1.5) for key in objectives],
                              sampling_iterations=3, optimization_iterations=4, user_id="e2e", condition_id="sim",
                              config={"rawSamples": 64, "numRestarts": 2})
                history = run_sim_warmstarted_study(
                    study, lambda x: {key: score(x) + 0.3 for key in objectives},
                    lambda x: {key: score(x) for key in objectives},
                    sim_trials=4, server_options={"python": PYTHON, "log_root": tmp, "ready_timeout": 300}, timeout=600)
                self.assertEqual([h["fidelity_source"] for h in history], ["simulation"] * 4 + ["human"] * 3)
                logs = {}
                for condition in ("sim_simulation", "sim"):
                    log = pathlib.Path(tmp) / "e2e" / condition / "run" / "ObservationsPerEvaluation.csv"
                    with open(log, newline="", encoding="utf-8") as f:
                        logs[condition] = list(csv.DictReader(f, delimiter=";"))
                self.assertEqual([len(logs["sim_simulation"]), len(logs["sim"])], [4, 3])
                self.assertEqual({row["Context"] for row in logs["sim"]}, {"human"})
                flag = "IsBest" if len(objectives) == 1 else "IsPareto"
                self.assertIn("TRUE", {row[flag] for row in logs["sim"]})

    def test_multi_objective_botorch(self):
        study = Study(STUDY_PARAMETERS, STUDY_OBJECTIVES, sampling_iterations=3, optimization_iterations=2,
                      user_id="e2e", condition_id="mobo", config={"rawSamples": 128, "numRestarts": 4})
        _, output = self.run_and_check(study, simulated_participant(random.Random(1)), 5)
        self.assertIn("iBO server: running backend 'mobo'.", output)

    def test_single_objective_botorch(self):
        study = Study([Parameter("x", -2.0, 2.0)], [Objective("score", 0.0, 10.0)],
                      sampling_iterations=2, optimization_iterations=2, user_id="e2e", condition_id="bo",
                      config={"rawSamples": 128, "numRestarts": 4})
        _, output = self.run_and_check(study, lambda d: {"score": 10.0 - (d["x"] - 0.5) ** 2}, 4)
        self.assertIn("iBO server: running backend 'bo'.", output)

    def test_a_person_limits_refuses_and_changes_designs(self):
        def outcomes(x):
            return {"comfort": 1 - (x["speed"] - 0.8) ** 2, "duration": 5 - 4 * x["speed"], "errors": 10 * x["speed"]}

        context = {"context": {"enabled": True, "embeddingSource": "learned", "currentContext": "rain",
                               "contexts": [{"key": "rain"}, {"key": "sun"}]}}
        cases = [(1, "botorch", {}), (2, "botorch", {}), (2, "botorch", context)]
        if can_import("botorch_rs"):
            cases += [(1, "botorch_rs", {}), (2, "botorch_rs", {})]
        for i, (n_objectives, library, extra) in enumerate(cases):
            objectives = [Objective("comfort", 0, 1), Objective("duration", 0, 5, minimize=True)][:n_objectives]
            study = Study([Parameter("speed", 0, 1), Parameter("gap", 0, 10)], objectives, sampling_iterations=4,
                          optimization_iterations=3, user_id="e2e", condition_id=f"person{i}", extra=extra,
                          config={"rawSamples": 64, "numRestarts": 2}, limits=[Limit("errors", maximum=6, low=0, high=10)])
            with self.subTest(n_objectives=n_objectives, library=library, context=bool(extra)), \
                    tempfile.TemporaryDirectory() as tmp:
                refused, trial = [], 0
                with launch_server(python=PYTHON, log_root=tmp, ready_timeout=300, env={"BO_MODEL_LIBRARY": library}) as server, \
                        IboClient(port=server.port, timeout=600) as client:
                    client.start(study)
                    while (design := client.next_design()) is not None:
                        x = design.values
                        if x["gap"] > 5 or (trial == 5 and 6 not in refused):
                            refused.append(design.iteration)  # from both phases
                            client.refuse("gap too large")
                            continue
                        trial += 1
                        self.assertEqual(design.iteration, trial)
                        used = {"speed": 0.25} if trial == 2 else {}
                        measured = outcomes({**x, **used})
                        client.report({key: measured[key] for key in [o.key for o in objectives] + ["errors"]}, used=used)
                output = "\n".join(server.output)
                logs = {}
                for name in ("ObservationsPerEvaluation", "PersonChoices"):
                    with open(pathlib.Path(tmp) / "e2e" / f"person{i}" / "run" / f"{name}.csv", newline="", encoding="utf-8") as f:
                        logs[name] = list(csv.DictReader(f, delimiter=";"))
                rows, choices = logs["ObservationsPerEvaluation"], logs["PersonChoices"]
                self.assertEqual(len(rows), 7, output)
                self.assertEqual(float(rows[1]["speed"]), 0.25)
                self.assertEqual([int(c["Iteration"]) for c in choices if c["Choice"] == "refused"], refused)
                self.assertEqual([c["Used speed"] for c in choices if c["Choice"] == "own settings"], ["0.25"])
                self.assertIn(6, refused)
                flagged = [row for row in rows if row["IsBest" if n_objectives == 1 else "IsPareto"] == "TRUE"]
                self.assertTrue(flagged, output)
                self.assertTrue(all(float(row["errors"]) <= 6 for row in flagged), flagged)

    def test_a_person_takes_settings_to_a_second_study(self):
        def rate(x):
            return {"comfort": 7 - abs(x["volume"] - 60) / 10}

        studies = [Study([Parameter("volume", low, high, unit="dB")], [Objective("comfort", 0, 7)], sampling_iterations=sampling,
                         optimization_iterations=3, user_id="e2e", condition_id=condition, config={"rawSamples": 64, "numRestarts": 2})
                   for low, high, sampling, condition in ((40, 80, 3, "first"), (30, 100, 1, "second"))]
        with tempfile.TemporaryDirectory() as tmp:
            def run(study, **options):
                with launch_server(python=PYTHON, log_root=tmp, ready_timeout=300) as server:
                    history = run_study(study, rate, port=server.port, timeout=600, **options)
                    self.assertEqual(server.wait(timeout=120), 0, "\n".join(server.output))
                return history, pathlib.Path(tmp) / "e2e" / study.condition_id / "run"

            history, folder = run(studies[0])
            learned = Preferences.from_log(studies[0], folder)
            best = max(history, key=lambda h: h["objectives"]["comfort"])["parameters"]["volume"]
            self.assertAlmostEqual(learned.settings[0].value, best, delta=0.05)

            approved = Preferences((replace(learned.settings[0], maximum=learned.settings[0].value + 5),), "2026-12-26")
            approved.save(pathlib.Path(tmp) / "my-settings.json")
            own = Preferences.load(pathlib.Path(tmp) / "my-settings.json")
            study = own.limit(studies[1])
            history, folder = run(study, start=own.start(study))
            self.assertEqual(len(history), 4)
            self.assertEqual(history[0]["parameters"], {"volume": own.settings[0].value})
            self.assertLessEqual(max(h["parameters"]["volume"] for h in history), own.settings[0].maximum)
            with open(folder / "ObservationsPerEvaluation.csv", newline="", encoding="utf-8") as f:
                self.assertEqual(float(next(csv.DictReader(f, delimiter=";"))["volume"]), own.settings[0].value)

    def test_stopping_early_keeps_the_last_reported_trial(self):
        study = Study(STUDY_PARAMETERS, STUDY_OBJECTIVES, sampling_iterations=3, optimization_iterations=2,
                      user_id="e2e", condition_id="stop")
        evaluate = simulated_participant(random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            with launch_server(python=PYTHON, log_root=tmp, ready_timeout=300) as server:
                with IboClient(port=server.port, timeout=600) as client:
                    client.start(study)
                    client.report(evaluate(client.next_design().values))
                    client.report(evaluate(client.next_design().values))
                    client.stop("participant left")
            log = pathlib.Path(tmp) / "e2e" / "stop" / "run" / "ObservationsPerEvaluation.csv"
            with open(log, newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f, delimiter=";"))), 2, "\n".join(server.output))

    def test_dynamic_bo_backend(self):
        study = Study([Parameter("stiffness", 0.0, 1.0)], [Objective("effort", 0.0, 5.0, minimize=True)],
                      backend="dbo", sampling_iterations=2, optimization_iterations=2,
                      user_id="e2e", condition_id="dbo", config={"dboInitialAlpha": 0.99})
        _, output = self.run_and_check(study, lambda d: {"effort": 1.0 + abs(d["stiffness"] - 0.3)}, 4)
        self.assertIn("iBO server: running backend 'dbo_runtime'.", output)


if __name__ == "__main__":
    unittest.main()

"""Loopback protocol tests for interactive_bo.sim_runner."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import threading
import unittest
from dataclasses import replace
from unittest import mock

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from interactive_bo import (  # noqa: E402
    MultiConditionEvaluator,
    Objective,
    Parameter,
    SimCondition,
    Study,
    aggregate_condition_scores,
    run_multicondition_study,
    run_sim_warmstarted_study,
)


class _LoopbackIboServer:
    """Minimal protocol-v1 TCP server proposing deterministic designs."""

    def __init__(self, designs: list[dict[str, float]]) -> None:
        self._designs = designs
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.port = int(self._sock.getsockname()[1])
        self.reported: list[dict[str, float]] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _LoopbackIboServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._sock.close()
        self._thread.join(timeout=5.0)

    def designs(self, init: dict) -> list[dict[str, float]]:
        return self._designs

    def _serve(self) -> None:
        conn, _ = self._sock.accept()
        with conn:
            reader = conn.makefile("r", encoding="utf-8")
            init_line = reader.readline()
            init_msg = json.loads(init_line)
            assert init_msg["type"] == "init"
            for idx, values in enumerate(self.designs(init_msg)):
                msg = json.dumps({"type": "parameters", "iteration": idx, "values": values}) + "\n"
                conn.sendall(msg.encode("utf-8"))
                reply = json.loads(reader.readline())
                assert reply["type"] == "objectives"
                self.reported.append(reply["values"])
            conn.sendall((json.dumps({"type": "optimization_finished"}) + "\n").encode("utf-8"))


class SimRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.study = Study(
            parameters=[Parameter("size", 0.05, 0.25)],
            objectives=[
                Objective("time", 0.1, 5.0, minimize=True),
                Objective("usability", 0.0, 100.0, minimize=False),
            ],
            sampling_iterations=2,
            optimization_iterations=1,
        )

    def test_aggregate_condition_scores_modes(self) -> None:
        self.assertAlmostEqual(aggregate_condition_scores([1.0, 3.0], [1.0, 1.0], minimize=True, mode="mean"), 2.0)
        self.assertAlmostEqual(
            aggregate_condition_scores([1.0, 3.0], [1.0, 1.0], minimize=True, mode="worst_case"), 3.0
        )
        self.assertGreater(
            aggregate_condition_scores([1.0, 2.0, 5.0], [1.0, 1.0, 1.0], minimize=True, mode="cvar", cvar_alpha=0.5),
            2.66,
        )

    def test_run_multicondition_study_over_ibo_protocol(self) -> None:
        designs = [{"size": 0.10}, {"size": 0.20}]
        conditions = [SimCondition("low_motion", weight=1.0), SimCondition("high_motion", weight=1.0)]
        with _LoopbackIboServer(designs) as srv:
            history = run_multicondition_study(
                self.study,
                lambda p, c: {
                    "time": (1.0 if c.condition_id == "low_motion" else 2.0) / (10.0 * p["size"]),
                    "usability": 85.0 if c.condition_id == "low_motion" else 65.0,
                },
                conditions,
                aggregation="mean",
                port=srv.port,
            )
        self.assertEqual(len(history), 2)
        self.assertAlmostEqual(history[0]["objectives"]["usability"], 75.0)
        self.assertIn("high_motion", history[0]["per_condition"])
        self.assertEqual(len(srv.reported), 2)

    def test_a_condition_study_reports_values_within_the_ranges(self) -> None:
        with _LoopbackIboServer([{"size": 0.1}]) as srv, self.assertWarnsRegex(RuntimeWarning, "outside its range"):
            history = run_multicondition_study(
                self.study, lambda p, c: {"time": 7.0, "usability": 50.0}, [SimCondition("a")], port=srv.port)
        self.assertEqual(srv.reported, [{"time": 5.0, "usability": 50.0}])
        self.assertEqual(history[0]["per_condition"]["a"]["time"], 7.0)

    def test_a_wrong_condition_setup_is_refused_before_the_study_starts(self) -> None:
        def evaluate(p, c):
            self.fail("must not be called")

        one = [SimCondition("a")]
        for conditions, options, message in (
            ([], {}, "non-empty"),
            ([SimCondition("a"), SimCondition("a")], {}, "unique"),
            (one, {"aggregation": "avarage"}, "Unknown aggregation"),
            (one, {"aggregation": "mean_std", "risk_beta": -1.0}, "risk_beta"),
            (one, {"aggregation": "cvar", "cvar_alpha": 1.0}, "cvar_alpha"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                run_multicondition_study(self.study, evaluate, conditions, port=1, **options)

    def test_the_evaluator_keeps_the_values_of_each_condition(self) -> None:
        evaluator = MultiConditionEvaluator(
            lambda p, c: {"time": 1.0 if c.condition_id == "calm" else 2.5, "usability": 80.0},
            [SimCondition("calm", weight=2.0), SimCondition("perturbed")], self.study.objectives)
        self.assertAlmostEqual(evaluator({"size": 0.1})["time"], (2.0 * 1.0 + 2.5) / 3.0)
        self.assertEqual(evaluator.history[0]["per_condition"]["perturbed"]["time"], 2.5)

    def run_warm_started(self, study: Study, **options) -> tuple:
        """Run with stand-ins for the two servers; returns (history, [(init message, warm-start files)])."""
        sessions = []

        class Server(_LoopbackIboServer):
            def __init__(self, init_root=None, **_):
                super().__init__([])
                self.files = {f.name: f.read_text(encoding="utf-8") for f in Path(init_root).iterdir()} if init_root else {}

            def designs(self, init):
                sessions.append((init, self.files))
                config = init["config"]
                count = config["numSamplingIterations"] + config["numOptimizationIterations"]
                return [{"size": i / 8} for i in range(count)]

        with mock.patch("interactive_bo.sim_runner.launch_server", Server):
            history = run_sim_warmstarted_study(
                study,
                sim_evaluator=lambda p: {"time": 1.2, "usability": 70.0},
                human_evaluator=lambda p: {"time": 1.5, "usability": 82.0},
                **options,
            )
        return history, sessions

    def test_simulated_trials_are_a_study_of_their_own(self) -> None:
        history, sessions = self.run_warm_started(self.study, sim_trials=2)
        self.assertEqual([h["fidelity_source"] for h in history], ["simulation", "simulation", "human"])
        self.assertEqual(history[2]["objectives"]["usability"], 82.0)
        (simulated, no_files), (human, files) = sessions
        self.assertEqual(simulated["user"]["conditionId"], "-1_simulation")
        self.assertEqual((human["user"]["conditionId"], human["context"]["currentContext"]), ("-1", "human"))
        self.assertTrue(human["config"]["warmStart"])
        self.assertEqual(no_files, {})
        self.assertEqual(files["parameters.csv"].splitlines(), ["Context;size", "simulation;0.0", "simulation;0.125"])
        self.assertEqual(files["objectives.csv"].splitlines(), ["time;usability", "1.2;70.0", "1.2;70.0"])

    def test_the_trials_are_split_between_simulation_and_participant(self) -> None:
        for in_config in (False, True):
            study = self.study
            if in_config:  # config overrides the fields, as in Study.init_message
                study = replace(study, sampling_iterations=9, config={"numSamplingIterations": 2})
            for sim_trials, expected in ((1, [(1, 0), (0, 2)]), (2, [(2, 0), (0, 1)])):
                with self.subTest(in_config=in_config, sim_trials=sim_trials):
                    _, sessions = self.run_warm_started(study, sim_trials=sim_trials)
                    self.assertEqual([(init["config"]["numSamplingIterations"],
                                       init["config"]["numOptimizationIterations"]) for init, _ in sessions], expected)

    def test_a_warm_started_study_needs_a_trial_with_the_participant(self) -> None:
        for study, sim_trials, message in (
            (self.study, 0, "from 1 to 2"),
            (self.study, 3, "from 1 to 2"),
            (self.study, 1.5, "from 1 to 2"),
            (replace(self.study, backend="cabop"), 1, "botorch"),
            (replace(self.study, config={"warmStart": True}), 1, "already uses"),
            (replace(self.study, extra={"context": {"enabled": True}}), 1, "already uses"),
            (replace(self.study, parameters=[Parameter("Context", 0, 1)]), 1, "collide"),
        ):
            with self.subTest(message=message, sim_trials=sim_trials), self.assertRaisesRegex(ValueError, message):
                self.run_warm_started(study, sim_trials=sim_trials)


if __name__ == "__main__":
    unittest.main()

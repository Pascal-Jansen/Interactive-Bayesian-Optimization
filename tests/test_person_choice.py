"""Outcome limits, refused designs and own settings in bo.py and mobo.py (stubbed model libraries)."""

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _stubs import FakeConn, FakeServerSocket, FakeTensor, install_stub_modules, json_line, protocol_module  # noqa: E402

protocol_module()  # puts Backend/ on sys.path
import person_choice  # noqa: E402
from test_bo import load_bo_module  # noqa: E402
from test_mobo import load_mobo_module  # noqa: E402


def init_message(n_objectives=1, **extra):
    return {
        "type": "init",
        "config": {"numSamplingIterations": 2, "numOptimizationIterations": 2, "numRestarts": 2, "rawSamples": 8,
                   "mcSamples": 4, "seed": 5, "nParameters": 2, "nObjectives": n_objectives},
        "parameters": [{"key": "speed", "init": {"low": 0, "high": 10}}, {"key": "gap", "init": {"low": 1, "high": 3}}],
        "objectives": [{"key": f"o{j}", "init": {"low": 0, "high": 10, "minimize": j % 2}} for j in range(n_objectives)],
        "user": {"userId": "u", "conditionId": "c", "groupId": "g"},
        **extra,
    }


def run_backend(n_objectives, answers, **extra):
    """Run bo.py or mobo.py on scripted client messages: (messages sent, log rows, choice rows, module)."""
    install_stub_modules()
    module = load_bo_module() if n_objectives == 1 else load_mobo_module()
    module.SobolQMCNormalSampler = lambda sample_shape, seed: None
    module.draw_sobol_samples = lambda bounds, n, q, seed: FakeTensor(
        np.stack([[0.1 * (i + 1), 0.05 * (i + 1)] for i in range(n)]).reshape(n, q, 2))
    proposals = iter([[0.5, 0.5], [0.6, 0.6], [0.7, 0.7], [0.8, 0.8]])
    optimize = "optimize_candidates" if n_objectives == 1 else "optimize_qnehvi"
    setattr(module, optimize, lambda model, sampler, X_baseline: FakeTensor([next(proposals)]))
    module.initialize_model = lambda train_x, train_y: (mock.Mock(), None)  # the real models: Python/tests/test_end_to_end.py
    conn = FakeConn([json_line(init_message(n_objectives, **extra)), *map(json_line, answers)])
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"BO_LOG_ROOT": tmp}), \
            mock.patch.object(module.socket, "socket", lambda *a, **k: FakeServerSocket(conn)), \
            redirect_stdout(io.StringIO()):
        module.main()

        def rows(name):
            path = os.path.join(tmp, "u", "c", "run", name)
            if not os.path.exists(path):
                return None
            with open(path, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f, delimiter=";"))
        with open(os.path.join(tmp, "u", "c", "run", "RunInfo.json"), encoding="utf-8") as f:
            info = json.load(f)
        observations, choices = rows("ObservationsPerEvaluation.csv"), rows(person_choice.CHOICES_LOG)
        metrics = rows("BestObjectivePerEvaluation.csv" if n_objectives == 1 else "HypervolumePerEvaluation.csv")
    sent = [json.loads(line) for data in conn.sent for line in data.decode("utf-8").splitlines()]
    return sent, observations, choices, metrics, info


def objectives(n=1, value=5.0, parameters=None, **further):
    message = {"type": "objectives", "values": {**{f"o{j}": value for j in range(n)}, **further}}
    return message if parameters is None else {**message, "parameters": parameters}


class AnswerTests(unittest.TestCase):
    def test_a_refused_design_is_replaced_and_is_no_trial(self):
        for n in (1, 2):
            with self.subTest(objectives=n):
                sent, log, choices, _, _ = run_backend(n, [
                    {"type": "refuse", "reason": "too fast"}, objectives(n), objectives(n),
                    {"type": "refuse"}, {"type": "refuse"}, objectives(n), objectives(n)])
                designs = [m for m in sent if m["type"] == "parameters"]
                self.assertEqual([m["iteration"] for m in designs], [1, 1, 2, 3, 3, 3, 4])
                # The next points of the Sobol sequence, then the next proposals of the optimizer.
                np.testing.assert_allclose([m["values"]["speed"] for m in designs], [1, 2, 3, 5, 6, 7, 8])
                self.assertEqual([row["Iteration"] for row in log], ["1", "2", "3", "4"])
                np.testing.assert_allclose([float(row["speed"]) for row in log], [2, 3, 7, 8])
                self.assertEqual([(c["Iteration"], c["Choice"], c["Reason"], c["Proposed speed"], c["Used speed"])
                                  for c in choices],
                                 [("1", "refused", "too fast", "1.0", ""), ("3", "refused", "", "5.0", ""),
                                  ("3", "refused", "", "6.0", "")])

    def test_the_optimizer_learns_from_the_settings_in_use(self):
        for n in (1, 2):
            with self.subTest(objectives=n):
                _, log, choices, _, _ = run_backend(n, [
                    objectives(n, parameters={"gap": 3}),                 # one setting changed
                    objectives(n, parameters={"speed": 2, "gap": 1.2}),   # both sent, as proposed
                    objectives(n, parameters={"speed": 1.0, "gap": 3}),   # back to the first design
                    objectives(n)])
                self.assertEqual([(float(row["speed"]), float(row["gap"])) for row in log],
                                 [(1, 3), (2, 1.2), (1, 3), (6, 2.2)])
                self.assertEqual([(c["Iteration"], c["Choice"], c["Proposed gap"], c["Used gap"]) for c in choices],
                                 [("1", "own settings", "1.1", "3.0"), ("3", "own settings", "2.0", "3.0")])

    def test_no_choice_no_log(self):
        sent, _, choices, _, info = run_backend(1, [objectives()] * 4)
        self.assertIsNone(choices)
        self.assertNotIn("limits", info)
        self.assertEqual(next(m for m in sent if m["type"] == "parameters")["supports"], person_choice.SUPPORTS)

    def test_wrong_settings_are_refused(self):
        for settings, error in (({"speed": 11}, ValueError), ({"sped": 1}, KeyError), ({"speed": True}, ValueError),
                                ({"speed": "3"}, ValueError), ([1, 2], RuntimeError)):
            with self.subTest(settings=settings), self.assertRaises(error):
                run_backend(1, [objectives(parameters=settings)])

    def test_backends_without_support_refuse_instead_of_waiting(self):
        protocol = protocol_module()
        for message in ({"type": "refuse"}, objectives(parameters={"speed": 1})):
            protocol.reset_receive_state()
            with self.subTest(message=message["type"]), self.assertRaisesRegex(RuntimeError, "botorch"):
                protocol.recv_objectives_blocking(FakeConn([json_line(message)]))
        with self.assertRaisesRegex(ValueError, "outcome limits"):
            protocol.parse_keys(init_message(limits=[{"key": "o0", "min": 1}]), 2, 1, [])


class LimitTests(unittest.TestCase):
    LIMITS = [{"key": "discomfort", "init": {"low": 0, "high": 10}, "max": 3}]

    def test_flags_and_metric_count_designs_within_the_limits(self):
        answers = [objectives(value=9.0, discomfort=8.0), objectives(value=4.0, discomfort=3.0),
                   objectives(value=6.0, discomfort=2.0), objectives(value=8.0, discomfort=3.5)]
        _, log, _, metrics, info = run_backend(1, answers, limits=self.LIMITS)
        self.assertEqual([row["discomfort"] for row in log], ["8.0", "3.0", "2.0", "3.5"])
        self.assertEqual([row["IsBest"] for row in log], ["FALSE", "FALSE", "TRUE", "FALSE"])
        self.assertEqual([row["BestObjectiveRaw"] for row in metrics], ["", "4.0", "6.0", "6.0"])
        self.assertEqual(info["limits"], self.LIMITS)

    def test_pareto_front_within_the_limits(self):
        answers = [{"type": "objectives", "values": {"o0": 9.0, "o1": 8.0}},   # o1 is minimized, limit 5
                   {"type": "objectives", "values": {"o0": 4.0, "o1": 5.0}},
                   {"type": "objectives", "values": {"o0": 6.0, "o1": 6.0}},
                   {"type": "objectives", "values": {"o0": 3.0, "o1": 1.0}}]
        _, log, _, metrics, _ = run_backend(2, answers, limits=[{"key": "o1", "max": 5}])
        self.assertEqual([row["IsPareto"] for row in log], ["FALSE", "TRUE", "FALSE", "TRUE"])
        self.assertEqual(float(metrics[0]["Hypervolume"]), 0.0)

    def test_thresholds_follow_the_direction_of_the_outcome(self):
        message = init_message(2, limits=[{"key": "o0", "min": 2}, {"key": "o1", "min": 1, "max": 5}])
        limits = person_choice.parse_limits(message, ["o0", "o1"], [(0, 10, 0), (0, 10, 1)])
        # o0 = 2 is -0.6 in the normalized frame; o1 is minimized, so 5 is 0 and 1 is +0.8 there.
        outcomes = [[-0.6, 0.0], [-0.61, 0.0], [0.0, 0.8], [0.0, 0.81], [0.0, -0.01]]
        self.assertEqual(person_choice.within_limits(outcomes, limits).tolist(), [True, False, True, False, False])
        options = {}
        with mock.patch.object(person_choice.bo_library, "namespace") as names:
            options = person_choice.acquisition_options(2, 2, limits, [], "botorch")
            names.return_value.IdentityMCMultiOutputObjective.assert_called_once_with(outcomes=[0, 1])
        met = np.all([f(np.asarray(outcomes)) <= 1e-9 for f in options["constraints"]], axis=0)
        self.assertEqual(met.tolist(), [True, False, True, False, False])

    def test_inconsistent_limits_are_refused_before_the_first_design(self):
        ranged = {"low": 0, "high": 10}
        for limit, text in (({"key": "o0"}, "needs 'min' or 'max'"), ({"key": "o0", "min": 11}, "within its range"),
                            ({"key": "o0", "min": 1, "init": ranged}, "already has a range"),
                            ({"key": "pain", "max": 1}, "needs its range"),
                            ({"key": "speed", "max": 1, "init": ranged}, "distinct"),
                            ({"key": "o0", "min": 6, "max": 5}, "above 'max'"), ("o0", "list of objects")):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, text):
                run_backend(1, [], limits=[limit])


if __name__ == "__main__":
    unittest.main()

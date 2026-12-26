"""Tests for interactive_bo.client against a scripted iBO server on a real socket (standard library only)."""

import json
import math
import os
import socket
import sys
import threading
import unittest

_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from interactive_bo import (  # noqa: E402
    PROTOCOL_VERSION,
    IboClient,
    Limit,
    Objective,
    Parameter,
    ProtocolError,
    Study,
    run_study,
)


def make_study(**kwargs):
    return Study([Parameter("size", 0.2, 2.0), Parameter("contrast", 0.0, 1.0)],
                 [Objective("usability", 0, 100), Objective("time", 0, 10, minimize=True)], **kwargs)


class ScriptedServer:
    """Accepts one client; ``script(conn, receive)`` plays the server side and records what arrives."""

    def __init__(self, script):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.received = []
        self.error = None
        self._script = script
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            conn, _ = self.listener.accept()
            # The reader holds its own reference to the socket: close both, so the client sees the end.
            with conn, conn.makefile("r", encoding="utf-8") as reader:
                def receive():
                    line = reader.readline()
                    message = json.loads(line) if line else None
                    self.received.append(message)
                    return message

                def send(message, raw=None):
                    conn.sendall(raw if raw is not None else (json.dumps(message) + "\n").encode("utf-8"))

                self._script(send, receive)
        except Exception as e:  # surfaced by join()
            self.error = e
        finally:
            self.listener.close()

    def join(self):
        self._thread.join(timeout=10)
        if self.error is not None:
            raise self.error


def full_session(designs, finish=True):
    """A server that sends each design, waits for its objectives and then finishes."""
    def script(send, receive):
        receive()  # init
        for i, values in enumerate(designs, start=1):
            send({"type": "tempCoverage", "value": i / len(designs)})
            send({"type": "parameters", "values": values, "iteration": i})
            receive()  # objectives
            send({"type": "coverage", "value": float(i)})
        if finish:
            send({"type": "optimization_finished"})
    return script


class StudyTests(unittest.TestCase):
    def test_init_message_matches_the_protocol(self):
        msg = make_study(user_id="P01", condition_id="A", seed=7, optimization_iterations=12).init_message()
        self.assertEqual(msg["type"], "init")
        self.assertEqual(msg["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(msg["parameters"][0], {"key": "size", "init": {"low": 0.2, "high": 2.0}})
        self.assertEqual(msg["objectives"][1], {"key": "time", "init": {"low": 0.0, "high": 10.0, "minimize": 1}})
        self.assertEqual(msg["user"], {"userId": "P01", "conditionId": "A", "groupId": "-1"})
        cfg = msg["config"]
        self.assertEqual((cfg["optimizerBackend"], cfg["nParameters"], cfg["nObjectives"]), ("botorch", 2, 2))
        self.assertEqual((cfg["numSamplingIterations"], cfg["numOptimizationIterations"], cfg["seed"]), (6, 12, 7))
        self.assertEqual((cfg["numRestarts"], cfg["rawSamples"], cfg["mcSamples"], cfg["batchSize"]), (10, 1024, 128, 1))

    def test_config_and_extra_pass_through(self):
        msg = make_study(backend="dbo", config={"dboInitialAlpha": 0.98, "rawSamples": 256},
                         extra={"context": {"enabled": True}}).init_message()
        self.assertEqual(msg["config"]["optimizerBackend"], "dbo")
        self.assertEqual((msg["config"]["dboInitialAlpha"], msg["config"]["rawSamples"]), (0.98, 256))
        self.assertEqual(msg["context"], {"enabled": True})

    def test_limits_serialize(self):
        self.assertNotIn("limits", make_study().init_message())
        msg = make_study(limits=[Limit("usability", minimum=60), Limit("errors", maximum=2, low=0, high=10)]).init_message()
        self.assertEqual(msg["limits"], [{"key": "usability", "min": 60.0},
                                         {"key": "errors", "init": {"low": 0.0, "high": 10.0}, "max": 2.0}])

    def test_kernel_preset_and_parameter_gating_serialize_and_validate(self):
        study = Study(
            [
                Parameter("saturation", 0.0, 1.0),
                Parameter("hue", 0.0, 360.0, gated_by="saturation", gate_threshold=0.05, gate_neutral=0.5, gate_sharpness=20.0),
            ],
            [Objective("aesthetics", 1, 7)],
            kernel_preset="Matern32_DimScaled_ARD",
        )
        msg = study.init_message()
        self.assertEqual(msg["config"]["kernelPreset"], "matern32_dimscaled_ard")
        self.assertNotIn("gatedBy", msg["parameters"][0])
        self.assertEqual(
            msg["parameters"][1],
            {
                "key": "hue",
                "init": {"low": 0.0, "high": 360.0},
                "gatedBy": "saturation",
                "gateThreshold": 0.05,
                "gateNeutral": 0.5,
                "gateSharpness": 20.0,
            },
        )

        bad_cases = [
            (Study([Parameter("x", 0, 1)], [Objective("o", 0, 1)], kernel_preset="bogus"), "kernelPreset"),
            (Study([Parameter("x", 0, 1, gated_by="missing")], [Objective("o", 0, 1)]), "does not match"),
            (Study([Parameter("x", 0, 1, gated_by="x")], [Objective("o", 0, 1)]), "itself"),
            (
                Study(
                    [Parameter("a", 0, 1, gated_by="b"), Parameter("b", 0, 1, gated_by="a")],
                    [Objective("o", 0, 1)],
                ),
                "cycle",
            ),
            (
                Study([Parameter("a", 0, 1), Parameter("b", 0, 1, gated_by="a", gate_threshold=1.0)], [Objective("o", 0, 1)]),
                "gate_threshold",
            ),
            (
                Study([Parameter("a", 0, 1), Parameter("b", 0, 1, gated_by="a", gate_neutral=1.5)], [Objective("o", 0, 1)]),
                "gate_neutral",
            ),
        ]
        for bad_study, pattern in bad_cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                bad_study.init_message()

    def test_invalid_studies_are_refused_before_sending(self):
        cases = [
            (Study([], [Objective("o", 0, 1)]), "at least one parameter"),
            (Study([Parameter("x", 0, 1), Parameter("x", 0, 2)], [Objective("o", 0, 1)]), "unique"),
            (Study([Parameter("x", 0, 1), Parameter(" X ", 0, 2)], [Objective("o", 0, 1)]), "unique"),
            (Study([Parameter("o", 0, 1)], [Objective("o", 0, 1)]), "unique"),
            (Study([Parameter("Usability", 0, 1)], [Objective("usability", 0, 1)]), "unique"),
            (Study([Parameter(" ", 0, 1)], [Objective("o", 0, 1)]), "non-empty"),
            (Study([Parameter("x", 0, math.inf)], [Objective("o", 0, 1)]), "finite"),
            (Study([Parameter("x", 2, 1)], [Objective("o", 0, 1)]), "low 2 > high 1"),
            (Study([Parameter("x", 1, 1)], [Objective("o", 0, 1)]), "low < high"),
            (Study([Parameter("phase", 0, 1)], [Objective("o", 0, 1)]), "ObservationsPerEvaluation.csv"),
            (Study([Parameter("x", 0, 1)], [Objective("isbest", 0, 1)]), "ObservationsPerEvaluation.csv"),
            (Study([Parameter("context", 0, 1)], [Objective("o", 0, 1)],
                   extra={"context": {"enabled": True}}), "ObservationsPerEvaluation.csv"),
        ]
        for study, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                study.init_message()

        limit_cases = [
            (Limit("usability"), "needs a minimum or a maximum"),
            (Limit("usability", minimum=101), "within \\[0, 100\\]"),
            (Limit("usability", minimum=60, maximum=40), "minimum <= maximum"),
            (Limit("usability", minimum=math.nan), "within"),
            (Limit("usability", minimum=60, low=0, high=100), "already has a range"),
            (Limit("errors", maximum=2), "needs its range"),
            (Limit("errors", maximum=2, low=0, high=math.inf), "finite"),
            (Limit("size", maximum=2, low=0, high=10), "unique"),
            (Limit("Phase", maximum=2, low=0, high=10), "ObservationsPerEvaluation.csv"),
        ]
        for limit, message in limit_cases:
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, message):
                make_study(limits=[limit]).init_message()

        # Equal bounds on an objective remain allowed, and 'Context' is allowed when contextual BO is off.
        Study([Parameter("Context", 0, 1)], [Objective("o", 1, 1)]).init_message()


class ClientTests(unittest.TestCase):
    def test_full_loop_tracks_progress_and_finishes(self):
        server = ScriptedServer(full_session([{"size": 1.0, "contrast": 0.5}, {"size": 1.5, "contrast": 0.9}]))
        seen = []
        with IboClient(timeout=10, port=server.port, on_message=seen.append) as client:
            client.start(make_study())
            design = client.next_design()
            self.assertEqual((design.values, design.iteration, client.sampling_progress), ({"size": 1.0, "contrast": 0.5}, 1, 0.5))
            client.report({"usability": 80, "time": 2.5})
            design = client.next_design()
            self.assertEqual((design.iteration, client.coverage), (2, 1.0))
            client.report({"usability": 90, "time": 2.0})
            self.assertIsNone(client.next_design())
            self.assertTrue(client.finished)
            self.assertEqual(client.coverage, 2.0)
        server.join()
        init, first, second = server.received
        self.assertEqual(init["type"], "init")
        self.assertEqual(first, {"type": "objectives", "values": {"usability": 80.0, "time": 2.5}})
        self.assertEqual(second["values"], {"usability": 90.0, "time": 2.0})
        self.assertEqual([m["type"] for m in seen][-1], "optimization_finished")

    def test_unknown_messages_and_split_utf8_are_handled(self):
        def script(send, receive):
            receive()
            payload = (json.dumps({"type": "parameters", "values": {"Größe": 1.0}, "iteration": 1},
                                  ensure_ascii=False) + "\n").encode("utf-8")
            cut = payload.index("ö".encode("utf-8")) + 1  # split inside the two-byte character
            send(None, raw=b'{"type": "status", "text": "warming up"}\n\n' + payload[:cut])
            send(None, raw=payload[cut:])
            receive()
            send({"type": "optimization_finished"})
        server = ScriptedServer(script)
        with IboClient(timeout=10, port=server.port) as client:
            client.start({"type": "init"})
            self.assertEqual(client.next_design().values, {"Größe": 1.0})
            client.report({"o": 1})
            self.assertIsNone(client.next_design())
        server.join()

    def test_server_closing_early_is_an_error(self):
        server = ScriptedServer(full_session([{"size": 1.0}], finish=False))
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study())
            client.next_design()
            client.report({"usability": 1, "time": 1})
            with self.assertRaisesRegex(ProtocolError, "closed the connection before the study finished"):
                client.next_design()
        server.join()

    def test_report_and_next_design_must_alternate(self):
        server = ScriptedServer(full_session([{"size": 1.0}]))
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study())
            with self.assertRaisesRegex(RuntimeError, "call next_design"):
                client.report({"usability": 1, "time": 1})
            client.next_design()
            with self.assertRaisesRegex(RuntimeError, "Report the objectives"):
                client.next_design()
            with self.assertRaisesRegex(ValueError, "not a finite number"):
                client.report({"usability": float("nan"), "time": 1})
            client.report({"usability": 1, "time": 1})
            self.assertIsNone(client.next_design())
        server.join()

    def test_values_the_server_would_refuse_are_not_sent(self):
        server = ScriptedServer(full_session([{"size": 1.0}]))
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study())
            client.next_design()
            for values, message in [({"usability": 80}, r"missing \['time'\]"),
                                    ({"usability": 80, "time": 1, "Time": 1}, r"unknown \['Time'\]"),
                                    ({"usability": 101, "time": 1}, r"'usability' is 101, outside its range \[0, 100\]"),
                                    ({"usability": 80, "time": -0.5}, r"'time' is -0.5, outside its range \[0, 10\]")]:
                with self.subTest(values=values), self.assertRaisesRegex(ValueError, message):
                    client.report(values)
            client.report({"usability": 100, "time": 0})  # the trial is still open; the bounds themselves are valid
            self.assertIsNone(client.next_design())
        server.join()
        self.assertEqual([m["values"] for m in server.received[1:]], [{"usability": 100.0, "time": 0.0}])

    def test_a_person_refuses_a_design_and_changes_another(self):
        def script(send, receive):
            receive()  # init
            for size in (1.0, 1.5):
                send({"type": "parameters", "values": {"size": size, "contrast": 0.5}, "iteration": 1,
                      "supports": ["limits", "refuse", "parameters"]})
                receive()
            send({"type": "optimization_finished"})

        server = ScriptedServer(script)
        outcomes = {"usability": 80, "time": 2.5, "errors": 1}
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study(limits=[Limit("errors", maximum=2, low=0, high=10)]))
            client.next_design()
            client.refuse("too large")
            with self.assertRaisesRegex(RuntimeError, "no design to refuse"):
                client.refuse()
            self.assertEqual(client.next_design().values["size"], 1.5)
            with self.assertRaisesRegex(ValueError, "missing \\['errors'\\]"):
                client.report({"usability": 80, "time": 2.5})
            for used in ({"colour": 1}, {"size": 2.1}):
                with self.subTest(used=used), self.assertRaisesRegex(ValueError, "names no parameter"):
                    client.report(outcomes, used=used)
            client.report(outcomes, used={"size": 0.4})
            self.assertIsNone(client.next_design())
        server.join()
        self.assertEqual(server.received[1:], [
            {"type": "refuse", "reason": "too large"},
            {"type": "objectives", "values": {"usability": 80.0, "time": 2.5, "errors": 1.0}, "parameters": {"size": 0.4}},
        ])

    def test_an_older_server_is_recognized(self):
        design = {"size": 1.0, "contrast": 0.5}
        server = ScriptedServer(full_session([design]))
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study())
            client.next_design()
            with self.assertRaisesRegex(RuntimeError, "cannot replace a refused design"):
                client.refuse()
            with self.assertRaisesRegex(RuntimeError, "cannot learn from settings"):
                client.report({"usability": 80, "time": 2.5}, used={"size": 0.4})
            client.report({"usability": 80, "time": 2.5})
            self.assertIsNone(client.next_design())
        server.join()

        server = ScriptedServer(lambda send, receive: (receive(), send({"type": "parameters", "values": design})))
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study(limits=[Limit("usability", minimum=60)]))
            with self.assertRaisesRegex(ProtocolError, "ignores the study's limits"):
                client.next_design()
        server.join()

    def test_stop_is_sent(self):
        def script(send, receive):
            receive()
            send({"type": "parameters", "values": {"size": 1.0}, "iteration": 1})
            receive()
        server = ScriptedServer(script)
        with IboClient(timeout=10, port=server.port) as client:
            client.start(make_study())
            client.next_design()
            client.stop("participant left")
        server.join()
        self.assertEqual(server.received[-1], {"type": "stop", "reason": "participant left"})

    def test_run_study_returns_the_history(self):
        server = ScriptedServer(full_session([{"size": 1.0, "contrast": 0.1}, {"size": 2.0, "contrast": 0.2}]))
        history = run_study(make_study(), lambda d: {"usability": d["size"] * 10, "time": d["contrast"]}, port=server.port, timeout=10)
        server.join()
        self.assertEqual([h["iteration"] for h in history], [1, 2])
        self.assertEqual(history[1]["objectives"], {"usability": 20.0, "time": 0.2})

    def test_run_study_starts_from_the_given_settings(self):
        def script(send, receive):
            receive()  # init
            for size in (1.0, 2.0):
                send({"type": "parameters", "values": {"size": size, "contrast": 0.1}, "supports": ["parameters"]})
                receive()
            send({"type": "optimization_finished"})

        server = ScriptedServer(script)
        history = run_study(make_study(), lambda d: {"usability": d["size"] * 10, "time": 1}, port=server.port,
                            timeout=10, start={"size": 0.5})
        server.join()
        self.assertEqual([h["parameters"] for h in history], [{"size": 0.5, "contrast": 0.1}, {"size": 2.0, "contrast": 0.1}])
        self.assertEqual(history[0]["objectives"]["usability"], 5)
        self.assertEqual([m.get("parameters") for m in server.received[1:]], [{"size": 0.5}, None])



class GoalWeightTests(unittest.TestCase):
    GOAL = {"usability": 3, "time": 1}

    def test_goal_is_sent_with_the_init_and_can_change(self):
        def script(send, receive):
            receive()
            send({"type": "parameters", "values": {"size": 1.0, "contrast": 0.5}, "iteration": 1, "supports": ["goal"]})
            receive(), receive()
            send({"type": "optimization_finished"})

        server = ScriptedServer(script)
        with IboClient(port=server.port, timeout=10) as client:
            client.start(make_study(goal_weights=self.GOAL))
            client.next_design()
            client.set_goal({"usability": 0, "time": 1})
            client.report({"usability": 50, "time": 5})
            self.assertIsNone(client.next_design())
            for weights in ({"usability": 1}, {"usability": -1, "time": 1}, {"usability": 0, "time": 0},
                            {"usability": math.nan, "time": 1}):
                with self.subTest(weights=weights), self.assertRaises(ValueError):
                    client.set_goal(weights)
        init, goal, objectives = server.received
        self.assertIs(init["config"]["goalWeighting"], True)
        self.assertEqual([o["weight"] for o in init["objectives"]], [3, 1])
        self.assertEqual(goal, {"type": "goal", "weights": {"usability": 0, "time": 1}})
        self.assertEqual(objectives["type"], "objectives")

    def test_server_that_ignores_the_goal_is_refused(self):
        def script(send, receive):
            receive()
            send({"type": "parameters", "values": {"size": 1.0, "contrast": 0.5}, "iteration": 1})

        with IboClient(port=ScriptedServer(script).port, timeout=10) as client:
            client.start(make_study(goal_weights=self.GOAL))
            with self.assertRaisesRegex(ProtocolError, "goal weights"):
                client.next_design()

    def test_unusable_goals_are_refused(self):
        for study in (make_study(goal_weights={"usability": 1}), make_study(goal_weights=self.GOAL, backend="cabop")):
            with self.assertRaises(ValueError):
                study.init_message()
        client = IboClient()
        with self.assertRaises(RuntimeError):
            client.set_goal(self.GOAL)


if __name__ == "__main__":
    unittest.main()

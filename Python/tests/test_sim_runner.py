"""Loopback protocol tests for interactive_bo.sim_runner."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import threading
import unittest

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from interactive_bo import (  # noqa: E402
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

    def _serve(self) -> None:
        conn, _ = self._sock.accept()
        with conn:
            reader = conn.makefile("r", encoding="utf-8")
            init_line = reader.readline()
            init_msg = json.loads(init_line)
            assert init_msg["type"] == "init"
            for idx, values in enumerate(self._designs):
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

    def test_run_sim_warmstarted_study_switches_from_sim_to_human(self) -> None:
        designs = [{"size": 0.08}, {"size": 0.14}, {"size": 0.20}]
        with _LoopbackIboServer(designs) as srv:
            history = run_sim_warmstarted_study(
                self.study,
                sim_evaluator=lambda p: {"time": 1.2, "usability": 70.0},
                human_evaluator=lambda p: {"time": 1.5, "usability": 82.0},
                sim_trials=2,
                port=srv.port,
            )
        self.assertEqual([h["fidelity_source"] for h in history], ["simulation", "simulation", "human"])
        self.assertAlmostEqual(history[2]["objectives"]["usability"], 82.0)


if __name__ == "__main__":
    unittest.main()

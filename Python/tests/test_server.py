"""Tests for interactive_bo.server: launching ibo_server.py (a stand-in script; standard library only)."""

import io
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from interactive_bo import IboClient, ProtocolError, launch_server  # noqa: E402
from interactive_bo import server as server_module  # noqa: E402
from interactive_bo.demo import run_demo  # noqa: E402
from interactive_bo.server import READY_LINE  # noqa: E402

# Behaves like the real server on the wire: prints the ready line, serves one session, exits.
FAKE_SERVER = textwrap.dedent(f"""
    import json, os, socket, time
    print("env", json.dumps({{k: os.environ.get(k) for k in ("BO_PORT", "BO_LOG_ROOT", "BO_INIT_ROOT")}}), flush=True)
    print("cwd", os.getcwd(), flush=True)
    s = socket.socket()
    s.bind(("127.0.0.1", int(os.environ["BO_PORT"])))
    s.listen(1)
    print({READY_LINE!r}, flush=True)
    conn, addr = s.accept()
    print("Connected by", addr, flush=True)
    reader = conn.makefile("r", encoding="utf-8")
    init = json.loads(reader.readline())
    conn.sendall((json.dumps({{"type": "parameters", "values": {{"x": 0.5}}, "iteration": 1}}) + "\\n").encode())
    last = reader.readline()
    if "stop" not in last:
        conn.sendall(b'{{"type": "optimization_finished"}}\\n')
    conn.close()
    time.sleep(0.5)  # the real server still writes its logs here
    print("logs saved", flush=True)
""")


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.backend_dir = self.root / "BOData" / "BayesianOptimization"
        self.backend_dir.mkdir(parents=True)

    def write_server(self, source):
        (self.backend_dir / "ibo_server.py").write_text(source, encoding="utf-8")

    def test_starts_serves_one_session_and_passes_the_folders(self):
        self.write_server(FAKE_SERVER)
        log_root = self.root / "logs"
        with launch_server(backend_dir=self.backend_dir, log_root=log_root, ready_timeout=30) as server:
            with IboClient(port=server.port, timeout=10) as client:
                client.start({"type": "init"})
                self.assertEqual(client.next_design().values, {"x": 0.5})
                client.report({"o": 1.0})
                self.assertIsNone(client.next_design())
            self.assertEqual(server.wait(timeout=30), 0)
        env_line = next(line for line in server.output if line.startswith("env "))
        env = json.loads(env_line[4:])
        self.assertEqual(env["BO_PORT"], str(server.port))
        self.assertEqual(pathlib.Path(env["BO_LOG_ROOT"]), log_root.resolve())
        self.assertEqual(pathlib.Path(env["BO_INIT_ROOT"]), (self.backend_dir.parent / "InitData").resolve())
        self.assertTrue(log_root.is_dir())
        cwd_line = next(line for line in server.output if line.startswith("cwd "))
        self.assertEqual(pathlib.Path(cwd_line[4:]).resolve(), self.backend_dir.parent.resolve())

    def test_leaving_the_block_lets_the_server_save_its_logs(self):
        self.write_server(FAKE_SERVER)
        for end in ("report", "stop"):
            with self.subTest(end=end):
                with launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=30) as server:
                    with IboClient(port=server.port, timeout=10) as client:
                        client.start({"type": "init"})
                        client.next_design()
                        if end == "report":
                            client.report({"o": 1.0})
                            self.assertIsNone(client.next_design())
                        else:
                            client.stop("participant left")
                self.assertEqual(server.process.returncode, 0)
                self.assertEqual(server.output[-1], "logs saved")

    def test_leaving_the_block_waits_although_the_output_is_read_late(self):
        """On a busy computer, a short session can end before its "Connected by" line was read."""
        self.write_server(FAKE_SERVER)
        console = mock.Mock()
        console.write.side_effect = lambda text: time.sleep(0.4) if text.startswith("Connected by") else None
        with mock.patch.object(sys, "stdout", console):
            with launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=30, echo=True) as server:
                with IboClient(port=server.port, timeout=10) as client:
                    client.start({"type": "init"})
                    client.next_design()
                    client.stop("participant left")
        self.assertEqual(server.process.returncode, 0)
        self.assertEqual(server.output[-1], "logs saved")

    def test_leaving_the_block_ends_an_unused_server_at_once(self):
        self.write_server(FAKE_SERVER)
        begin = time.monotonic()
        with launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=30) as server:
            started = time.monotonic()
        self.assertLess(time.monotonic() - started, 5.0, f"started after {started - begin:.1f} s")
        self.assertIsNotNone(server.process.returncode)

    def test_echo_survives_a_console_that_cannot_show_a_character(self):
        self.write_server(FAKE_SERVER.replace('print("logs saved"', 'print("Gr\u00f6\u00dfe \u2192 1")\nprint("logs saved"'))
        console = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        with mock.patch.object(sys, "stdout", console):
            with launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=30, echo=True) as server:
                with IboClient(port=server.port, timeout=10) as client:
                    client.start({"type": "init"})
                    client.next_design()
                    client.report({"o": 1.0})
                    self.assertIsNone(client.next_design())
        self.assertEqual(list(server.output)[-2:], ["Gr\u00f6\u00dfe \u2192 1", "logs saved"])
        self.assertIn(b"logs saved", console.buffer.getvalue())

    def test_a_failing_demo_shows_the_server_output(self):
        self.write_server(FAKE_SERVER.split("init =")[0] + 'reader.readline()\nprint("no optimizer here", flush=True)\n')
        with self.assertRaisesRegex(ProtocolError, r"(?s)ended early.*no optimizer here"):
            run_demo(log_root=str(self.root / "logs"), backend_dir=str(self.backend_dir))

    def test_a_server_that_fails_at_startup_reports_its_output(self):
        self.write_server('print("Traceback: no module named torch", flush=True)\nraise SystemExit(3)\n')
        with self.assertRaisesRegex(RuntimeError, r"(?s)exited with code 3.*no module named torch"):
            launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=30)

    def test_a_server_that_never_gets_ready_is_stopped(self):
        self.write_server("import time\nprint('loading', flush=True)\ntime.sleep(60)\n")
        with self.assertRaisesRegex(RuntimeError, r"(?s)did not start within 1 s.*loading"):
            launch_server(backend_dir=self.backend_dir, log_root=self.root / "logs", ready_timeout=1)

    def test_default_backend_dir_order(self):
        backend = self.root / "checkout" / "Backend"
        backend.mkdir(parents=True)
        (backend / "ibo_server.py").write_text("", encoding="utf-8")
        installed = str(self.root / "venv" / "site-packages" / "interactive_bo" / "server.py")
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        with mock.patch.object(server_module, "__file__", installed), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IBO_BACKEND_DIR", None)
            os.chdir(self.root / "checkout")  # repository root after `pip install ./Python`
            self.assertEqual(server_module.default_backend_dir(), backend.resolve())
            os.environ["IBO_BACKEND_DIR"] = str(self.backend_dir)
            self.assertEqual(server_module.default_backend_dir(), self.backend_dir.resolve())

    def test_a_relative_interpreter_path_is_made_absolute(self):
        relative = os.path.join(".venv", "bin", "python")
        self.assertEqual(server_module.interpreter_path(relative), os.path.abspath(relative))
        self.assertEqual(server_module.interpreter_path("python3"), "python3")
        self.assertEqual(server_module.interpreter_path(None), sys.executable)

    def test_missing_script(self):
        with self.assertRaisesRegex(FileNotFoundError, "ibo_server.py not found"):
            launch_server(backend_dir=self.root, log_root=self.root / "logs")


if __name__ == "__main__":
    unittest.main()

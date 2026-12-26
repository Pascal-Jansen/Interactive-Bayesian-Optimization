"""Tests for interactive_bo.page_study: the requests of the participant's page, against a scripted iBO server."""

import json
import os
import pathlib
import queue
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from concurrent import futures
from unittest import mock

_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in (_CORE_DIR, os.path.dirname(os.path.abspath(__file__))):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from interactive_bo import Limit, Objective, Parameter, Question, Study, run_page_study, run_pair_study  # noqa: E402
from test_client import ScriptedServer  # noqa: E402

PAGE = pathlib.Path(_CORE_DIR) / "interactive_bo" / "rating_page" / "index.html"
STUDY = Study([Parameter("volume", 40, 80, label="Volume of the voice", unit="dB"), Parameter("lead", 0, 1)],
              [Objective("comfort", 1, 7), Objective("time", 0, 10, minimize=True)],
              limits=[Limit("effort", maximum=50, low=0, high=100)], sampling_iterations=2, optimization_iterations=1)
QUESTIONS = [Question("comfort", "How pleasant was it?", "very unpleasant", "very pleasant"),
             Question("comfort", "How calm did you feel?"), Question("effort", "How hard was it?")]


def ask(address, action, **body):
    """Send a request as the participant's browser does."""
    data = json.dumps(body).encode() if body else None
    with urllib.request.urlopen(urllib.request.Request(address + action, data), timeout=10) as reply:
        return json.loads(reply.read())


class StudyOnAPage:
    """Runs a study in a thread."""

    def __init__(self, designs, **options):
        def session(send, receive):
            receive()  # init
            for i, values in enumerate(designs, start=1):
                send({"type": "parameters", "values": values, "iteration": i,
                      "supports": ["limits", "parameters", "refuse"]})
                receive()
            send({"type": "optimization_finished"})

        self.server = ScriptedServer(session)
        self.shown = []
        self.history = None
        announced = queue.Queue()

        def show(settings):
            self.shown.append((threading.current_thread(), settings))
            return {"time": 2.5}

        def run():
            self.history = run_page_study(STUDY, show, QUESTIONS, announce=announced.put, port=self.server.port,
                                          **options)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self.address = announced.get(timeout=10).split()[-1]

    def ask(self, action, **body):
        return ask(self.address, action, **body)

    def finish(self):
        self.thread.join(timeout=15)
        self.server.join()
        return self.history, self.server.received[1:]


class PageStudyTests(unittest.TestCase):
    def test_the_participant_answers_changes_and_skips_versions(self):
        study = StudyOnAPage([{"volume": 60, "lead": 0.5}, {"volume": 80, "lead": 0.1}, {"volume": 50, "lead": 0.9}],
                             change=["volume"], caption=lambda settings: f"A voice at {settings['volume']:g} dB")
        trial = study.ask("trial")
        self.assertEqual((trial["trial"], trial["trials"], trial["shown"], trial["refuse"]), (1, 3, False, True))
        self.assertEqual(trial["change"], [{"key": "volume", "label": "Volume of the voice", "unit": "dB",
                                            "low": 40, "high": 80}])
        self.assertEqual([(q["key"], q["low"], q["high"]) for q in trial["questions"]],
                         [("comfort", 1, 7), ("comfort", 1, 7), ("effort", 0, 100)])
        self.assertEqual(study.ask("play", id=trial["id"], changes={}), {"caption": "A voice at 60 dB"})
        self.assertTrue(study.ask("trial")["shown"])
        study.ask("answer", id=trial["id"], answers=[4, 7, 30])

        trial = study.ask("trial")
        study.ask("refuse", id=trial["id"], reason="too loud")

        trial = study.ask("trial")
        self.assertEqual((trial["trial"], trial["settings"]), (2, {"volume": 50, "lead": 0.9}))  # no trial is used up
        study.ask("play", id=trial["id"], changes={"volume": 44})
        self.assertEqual(study.ask("trial")["changes"], {"volume": 44})
        study.ask("answer", id=trial["id"], answers=[6, 6, 10])
        self.assertEqual(study.ask("trial"), {"finished": True})

        history, received = study.finish()
        self.assertEqual(received, [
            {"type": "objectives", "values": {"time": 2.5, "comfort": 5.5, "effort": 30}},
            {"type": "refuse", "reason": "too loud"},
            {"type": "objectives", "values": {"time": 2.5, "comfort": 6, "effort": 10}, "parameters": {"volume": 44}}])
        self.assertEqual(study.shown, [(study.thread, {"volume": 60, "lead": 0.5}),
                                       (study.thread, {"volume": 44, "lead": 0.9})])
        self.assertEqual(history[1], {"iteration": 3, "parameters": {"volume": 44, "lead": 0.9}, "answers": [6, 6, 10],
                                      "objectives": {"time": 2.5, "comfort": 6, "effort": 10}})

    def test_an_answer_that_is_sent_twice_counts_once(self):
        study = StudyOnAPage([{"volume": 60, "lead": 0.5}, {"volume": 80, "lead": 0.1}])
        first = study.ask("trial")["id"]
        study.ask("play", id=first)
        study.ask("answer", id=first, answers=[4, 4, 0])
        with self.assertRaises(urllib.error.HTTPError) as error:
            study.ask("answer", id=first, answers=[4, 4, 0])
        self.assertEqual(error.exception.code, 409)
        second = study.ask("trial")["id"]
        study.ask("play", id=second)
        study.ask("answer", id=second, answers=[2, 2, 0])
        study.ask("trial")
        self.assertEqual([row["answers"] for row in study.finish()[0]], [[4, 4, 0], [2, 2, 0]])

    def test_the_first_version_can_hold_the_participants_own_settings(self):
        study = StudyOnAPage([{"volume": 60, "lead": 0.5}], start={"volume": 45})
        trial = study.ask("trial")
        self.assertEqual(trial["settings"], {"volume": 45, "lead": 0.5})
        study.ask("play", id=trial["id"])
        study.ask("answer", id=trial["id"], answers=[4, 4, 0])
        study.ask("trial")
        self.assertEqual(study.finish()[1][0]["parameters"], {"volume": 45})

    def test_the_files_need_the_whole_address(self):
        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder, "index.html").write_text("My own page", encoding="utf-8")
            pathlib.Path(folder, "voice.js").write_text("", encoding="utf-8")
            study = StudyOnAPage([{"volume": 60, "lead": 0.5}], page=folder)
            with urllib.request.urlopen(study.address, timeout=10) as reply:
                self.assertEqual(reply.read(), b"My own page")
            with urllib.request.urlopen(study.address + "voice.js", timeout=10) as reply:
                self.assertEqual(reply.headers["Content-Type"], "text/javascript")
            root = study.address.rsplit("/", 2)[0]
            for wrong in (root + "/", root + "/index.html", root + "/trial", study.address + "nothing"):
                with self.subTest(wrong), self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(wrong, timeout=10)
                self.assertEqual(error.exception.code, 404)
            trial = study.ask("trial")["id"]
            study.ask("play", id=trial)
            study.ask("answer", id=trial, answers=[4, 4, 0])
            study.ask("trial")
            study.finish()

    def test_unknown_keys_are_refused_before_the_study_starts(self):
        for questions, change in (([Question("comfrot", "?")], []), (QUESTIONS, ["loudness"])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "comfrot|loudness"):
                run_page_study(STUDY, None, questions, change)

    def test_the_page_has_every_text_that_its_script_uses(self):
        page = PAGE.read_text(encoding="utf-8")
        used = re.findall(r'text\((?:[\w.\[\]]+ \? )?"([\w-]+)"(?: : "([\w-]+)")?', page)
        named = re.findall(r'<p id="([\w-]+)">', page)
        self.assertLessEqual({name for names in used for name in names if name}, set(named))


class PairStudyTests(unittest.TestCase):
    def test_the_participant_chooses_between_two_versions(self):
        optimizer, shown, announced = mock.Mock(), [], queue.Queue()
        optimizer.suggest_pair.side_effect = [({"volume": 60.0 + i}, {"volume": 40.0 + i}) for i in range(4)]
        with tempfile.TemporaryDirectory() as folder:
            log = pathlib.Path(folder, "P01.csv")
            result = futures.ThreadPoolExecutor().submit(
                run_pair_study, optimizer, shown.append, 4, log=log, announce=announced.put,
                caption=lambda settings: f"A voice at {settings['volume']:g} dB")
            address = announced.get(timeout=10).split()[-1]
            pairs = []
            for i in range(4):  # the answers in their order: version A, version B, no difference, no decision
                trial = ask(address, "trial")
                pairs.append(trial["settings"])
                self.assertEqual((trial["trial"], trial["trials"], trial["shown"]), (i + 1, 4, [False, False]))
                self.assertEqual(ask(address, "play", id=trial["id"], version=1, changes={}),
                                 {"caption": f"A voice at {pairs[i][1]['volume']:g} dB"})
                self.assertEqual(ask(address, "trial")["shown"], [False, True])
                self.assertEqual(shown[-1], pairs[i][1])
                ask(address, "answer", id=trial["id"], answers=[i])
            self.assertEqual(ask(address, "trial"), {"finished": True})
            history = result.result(timeout=15)
            rows = log.read_text(encoding="utf-8").splitlines()
            with self.assertRaises(FileExistsError):  # never adds to the file of another participant
                run_pair_study(optimizer, None, 1, log=log)
        self.assertEqual(optimizer.observe_preference.call_args_list, [mock.call(*pairs[0]), mock.call(*pairs[1][::-1])])
        optimizer.observe_tie.assert_called_once_with(*pairs[2])
        optimizer.skip_pair.assert_called_once_with(*pairs[3])
        self.assertEqual([row["choice"] for row in history], ["a", "b", "equal", "undecided"])
        self.assertEqual(rows[0], "Trial;Choice;A_volume;B_volume")
        self.assertEqual(rows[2], f"2;b;{pairs[1][0]['volume']};{pairs[1][1]['volume']}")


if __name__ == "__main__":
    unittest.main()

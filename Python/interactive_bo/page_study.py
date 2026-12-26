"""Ask the participant on a web page, for example on their own phone with their own screen reader.

    questions = [Question("comfort", "How comfortable was it?", "very uncomfortable", "very comfortable")]
    history = run_page_study(study, show, questions, port=server.port, page_host="192.168.0.12")

``show(settings)`` presents a design and returns when the presentation has ended. It runs in the calling thread, each
time the participant presses Start or Repeat. It may return further outcomes, such as {"errors": 2}.

``run_pair_study`` presents two designs instead, and asks which one is better.
"""

from __future__ import annotations

import csv
import json
import queue
import random
import secrets
import threading
from concurrent import futures
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import fmean
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .client import DEFAULT_HOST, DEFAULT_PORT, Design, IboClient, Study

Show = Callable[[Dict[str, float]], Optional[Mapping[str, float]]]
Reply = Callable[..., None]


@dataclass(frozen=True)
class Question:
    """A question on the page. Several questions with the same ``key`` count as one outcome, their mean.

    The outcome's range sets the answers: a choice for whole numbers up to 10 apart, such as 1 to 7, otherwise a number.
    """

    key: str
    text: str
    low_label: str = ""
    high_label: str = ""


def run_page_study(study: Study, show: Optional[Show], questions: Sequence[Question], change: Sequence[str] = (),
                   caption: Optional[Callable[[Dict[str, float]], str]] = None, page: Union[str, Path, None] = None,
                   page_host: str = "127.0.0.1", page_port: int = 0, announce: Callable[[str], None] = print,
                   host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, start: Optional[Mapping[str, float]] = None,
                   **client_options) -> List[Dict[str, Any]]:
    """Run a whole study in which the participant answers on a page; returns the history, as ``run_study`` does.

    show:      presents a design; None if your own page presents it
    change:    keys of the parameters that the participant may change before they answer
    caption:   text for the page while a design is presented, such as the words of a voice
    page:      folder with your own index.html, for example a translated copy of rating_page
    page_host: address of this computer in the participant's network; by default only this computer can open the page
    announce:  gets the address of the page
    """
    outcomes = {item.key: item for item in [*study.limits, *study.objectives]}
    parameters = {p.key: p for p in study.parameters}
    unknown = [q.key for q in questions if q.key not in outcomes] + [key for key in change if key not in parameters]
    if unknown:
        raise ValueError(f"The study has no outcome or parameter with these keys: {unknown}")
    config = study.init_message()["config"]
    fixed = {
        "trials": config["numSamplingIterations"] + config["numOptimizationIterations"],
        "questions": [{**asdict(q), "low": outcomes[q.key].low, "high": outcomes[q.key].high} for q in questions],
        "change": [{"key": key, "label": parameters[key].label or key, "unit": parameters[key].unit,
                    "low": parameters[key].low, "high": parameters[key].high} for key in change],
    }
    history: List[Dict[str, Any]] = []
    proposals = 0

    def run_trial(bridge: _Bridge, client: IboClient, design: Design, settings: Dict[str, float]) -> None:
        state = {**fixed, "id": proposals, "trial": len(history) + 1, "settings": settings, "changes": {},
                 "shown": False, "refuse": client.supports("refuse")}
        measured: Mapping[str, float] = {}
        while True:
            action, body, reply = bridge.next_request()
            if action == "trial":
                reply(dict(state))
            elif body["id"] != proposals:  # sent twice, or from a second browser
                reply(status=409)
            elif action == "play":
                state["changes"] = body.get("changes", {})
                settings = {**state["settings"], **state["changes"]}
                reply({"caption": caption(dict(settings)) if caption else ""})
                measured = (show(dict(settings)) if show else None) or {}
                state["shown"] = True
            elif action == "refuse":
                client.refuse(body.get("reason", ""))
                return reply()
            else:
                answers = body["answers"]
                if len(answers) != len(questions):
                    raise ValueError(f"The page sent {len(answers)} answers to {len(questions)} questions.")
                rated = {q.key: fmean(a for p, a in zip(questions, answers) if p.key == q.key) for q in questions}
                objectives = {**measured, **rated}
                client.report(objectives, used={k: v for k, v in settings.items() if v != design.values[k]})
                history.append({"iteration": design.iteration, "parameters": settings, "objectives": objectives,
                                "answers": answers})
                return reply()

    with _Bridge(page, page_host, page_port) as bridge, IboClient(host, port, **client_options) as client:
        announce(f"Open this page on the participant's device: {bridge.address}")
        client.start(study)
        while (design := client.next_design()) is not None:
            if change or start:
                client.require("parameters", "learn from settings that the person changed")
            proposals += 1
            run_trial(bridge, client, design, {**design.values, **((start or {}) if proposals == 1 else {})})
        bridge.finish()
    return history


def run_pair_study(optimizer: Any, show: Optional[Show], trials: int, question: str = "Which version do you prefer?",
                   answers: Sequence[str] = ("Version A", "Version B", "No difference", "I cannot decide"),
                   log: Union[str, Path, None] = None, caption: Optional[Callable[[Dict[str, float]], str]] = None,
                   page: Union[str, Path, None] = None, page_host: str = "127.0.0.1", page_port: int = 0,
                   announce: Callable[[str], None] = print) -> List[Dict[str, Any]]:
    """Let the participant choose between two versions on a page; returns the pairs and the choices.

    optimizer: proposes the pairs and learns from the choices, such as a PreferentialPairwiseOptimizer
    answers:   the names of the two versions, then the answers for no difference and for no decision
    log:       a new CSV file that gets every choice at once

    The other arguments are those of run_page_study. This study needs no iBO server.
    """
    learn = {"a": optimizer.observe_preference, "b": lambda a, b: optimizer.observe_preference(b, a),
             "equal": optimizer.observe_tie, "undecided": optimizer.skip_pair}
    history: List[Dict[str, Any]] = []
    with _Bridge(page, page_host, page_port) as bridge, \
            (open(log, "x", newline="", encoding="utf-8") if log else nullcontext()) as file:
        announce(f"Open this page on the participant's device: {bridge.address}")
        for trial in range(1, trials + 1):
            pair = random.sample(optimizer.suggest_pair(), 2)  # so that the better design so far does not always come first
            state = {"id": trial, "trial": trial, "trials": trials, "versions": answers[:2], "settings": pair, "changes": {},
                     "shown": [False, False], "change": [], "refuse": False,
                     "questions": [{"text": question, "low": 0, "high": 3, "answers": answers}]}
            choice = None
            while choice is None:
                action, body, reply = bridge.next_request()
                if action == "trial":
                    reply(state)
                elif body["id"] != trial or action == "refuse":
                    reply(status=409)
                elif action == "play":
                    settings = pair[body["version"]]
                    reply({"caption": caption(dict(settings)) if caption else ""})
                    if show:
                        show(dict(settings))
                    state["shown"][body["version"]] = True
                else:
                    choice = list(learn)[body["answers"][0]]
                    reply()
            learn[choice](*pair)
            history.append({"trial": trial, "a": pair[0], "b": pair[1], "choice": choice})
            if file:
                row = {"Trial": trial, "Choice": choice, **{f"{name}_{key}": value for name, design in zip("AB", pair)
                                                            for key, value in design.items()}}
                writer = csv.DictWriter(file, row, delimiter=";")
                if trial == 1:
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
        bridge.finish()
    return history


class _Bridge(ThreadingHTTPServer):
    """Serves the page and hands its requests to the thread that runs the study."""

    daemon_threads = False  # closing waits for the last reply

    def __init__(self, page: Union[str, Path, None], host: str, port: int):
        folder = Path(page) if page else Path(__file__).with_name("rating_page")
        if not (folder / "index.html").is_file():
            raise FileNotFoundError(f"There is no index.html in {folder}.")
        super().__init__((host, port), partial(_Handler, directory=str(folder)))
        self.root = f"/{secrets.token_hex(4)}/"  # nobody else in the network can guess the address
        self.address = f"http://{host}:{self.server_port}{self.root}"
        self.requests: "queue.Queue[Tuple[str, Dict[str, Any], futures.Future]]" = queue.Queue()
        self.closed = False
        self.last_reply: Tuple[int, Dict[str, Any]] = (503, {})

    def __enter__(self) -> "_Bridge":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.closed = True
        self.shutdown()
        self.server_close()

    def next_request(self) -> Tuple[str, Dict[str, Any], Reply]:
        """The page's next request, and a function that replies to it."""
        while True:
            try:
                action, body, future = self.requests.get(timeout=1)  # Ctrl+C on Windows needs a timeout
            except queue.Empty:
                continue
            return action, body, lambda data=None, status=200: future.set_result((status, data or {}))

    def finish(self) -> None:
        """Tell the page that the study is over, once it asks for the next trial."""
        self.last_reply = (200, {"finished": True})
        try:
            self.requests.get(timeout=10)
        except queue.Empty:
            pass  # the participant has closed the page


class _Handler(SimpleHTTPRequestHandler):
    server: _Bridge
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may say text/plain

    def do_GET(self) -> None:
        if self.path == self.server.root + "trial":
            self._ask("trial", {})
        else:
            super().do_GET()

    def do_POST(self) -> None:
        action = self.path[len(self.server.root):]
        if self.path != self.server.root + action or action not in ("play", "answer", "refuse"):
            return self.send_error(404)
        self._ask(action, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def _ask(self, action: str, body: Dict[str, Any]) -> None:
        future: futures.Future = futures.Future()
        self.server.requests.put((action, body, future))
        while True:
            try:
                status, data = future.result(timeout=0.5)
                break
            except futures.TimeoutError:
                if self.server.closed:
                    status, data = self.server.last_reply
                    break
        payload = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        except ConnectionError:
            pass  # the phone was locked or the page reloaded; it asks again

    def send_head(self) -> Any:
        if not self.path.startswith(self.server.root):
            return self.send_error(404)
        return super().send_head()

    def translate_path(self, path: str) -> str:
        return super().translate_path(path[len(self.server.root) - 1:])

    def log_message(self, *args: Any) -> None:
        pass

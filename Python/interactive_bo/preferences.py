"""Settings that a participant approves and takes to another system.

    learned = Preferences.from_log(study, "LogData/P01/A/run")     # the best design of a finished run
    learned.write_page("P01.html")                                 # the participant corrects, limits and saves it

    own = Preferences.load("my-settings.json")                     # the file that the page saved
    study = own.limit(next_study)                                  # ranges within the participant's limits
    history = run_study(study, evaluate, start=own.start(study))   # the first trial shows their settings

The file holds the approved settings, and no name, ID or rating (protocol/ibo-preferences-v1.schema.json).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from .client import Parameter, Study

FORMAT = "ibo-preferences"
VERSION = 1


@dataclass(frozen=True)
class Setting:
    """One value in its own unit. ``minimum`` and ``maximum`` are the participant's limits, not the study's range."""

    key: str
    value: float
    label: str = ""
    unit: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    origin: str = "learned"  # "chosen" once the participant changed the value

    def __post_init__(self) -> None:
        bounds = [self.value if limit is None else limit for limit in (self.minimum, self.value, self.maximum)]
        if not all(isinstance(b, (int, float)) and math.isfinite(b) for b in bounds) or bounds != sorted(bounds):
            raise ValueError(f"Setting '{self.key}' needs numbers with minimum <= value <= maximum, "
                             f"got ({self.minimum}, {self.value}, {self.maximum}).")

    def to_message(self) -> Dict[str, Any]:
        item = {"key": self.key, "label": self.label, "unit": self.unit, "value": self.value,
                "min": self.minimum, "max": self.maximum, "origin": self.origin}
        return {name: value for name, value in item.items() if value not in ("", None)}


@dataclass(frozen=True)
class Preferences:
    """A participant's settings. ``approved`` is the date of their approval, empty until they give it."""

    settings: Tuple[Setting, ...]
    approved: str = ""

    @classmethod
    def from_log(cls, study: Study, run_folder: Union[str, Path]) -> Preferences:
        """The final design of a run, with values rounded to read well (steps below 1% of the range)."""
        with open(Path(run_folder) / "ObservationsPerEvaluation.csv", newline="", encoding="utf-8-sig") as f:
            rows = [row for row in csv.DictReader(f, delimiter=";") if row["Phase"] != "finaldesign"]
        design = _final_design(study, rows)
        by_key = {p.key: p for p in study.parameters}

        def has_effect(p: Parameter) -> bool:  # a gated parameter has none while the other one is switched off
            gate = by_key.get(p.gated_by or "")
            return gate is None or (has_effect(gate) and _position(design, gate) > p.gate_threshold)

        settings = []
        for p in filter(has_effect, study.parameters):
            digits = 2 - math.floor(math.log10(p.high - p.low))
            value = min(max(round(float(design[p.key]), digits), p.low), p.high)
            settings.append(Setting(p.key, value, p.label, p.unit))
        return cls(tuple(settings))

    @classmethod
    def load(cls, path: Union[str, Path], names: Optional[Mapping[str, str]] = None) -> Preferences:
        """Read an approved file. ``names`` maps its keys to those of your study: ``{"volume": "cue_volume"}``."""
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or (data.get("format"), data.get("version")) != (FORMAT, VERSION):
            raise ValueError(f"{path} is no {FORMAT} file of version {VERSION}.")
        if not data.get("approved"):
            raise ValueError(f"The participant has not approved the settings in {path}.")
        settings = tuple(
            Setting((names or {}).get(item["key"], item["key"]), item["value"], item.get("label", ""),
                    item.get("unit", ""), item.get("min"), item.get("max"), item.get("origin", "learned"))
            for item in data["settings"])
        if len({s.key for s in settings}) < len(settings):
            raise ValueError(f"{path} holds a setting twice.")
        return cls(settings, data["approved"])

    def save(self, path: Union[str, Path]) -> None:
        """Write the file yourself, if the participant approved the settings in another way than on the page."""
        if not self.approved:
            raise ValueError("Set 'approved' to the date on which the participant approved the settings.")
        data = {"format": FORMAT, "version": VERSION, "approved": self.approved,
                "settings": [s.to_message() for s in self.settings]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def write_page(self, path: Union[str, Path], template: Union[str, Path, None] = None) -> None:
        """Write the page on which the participant approves the settings; ``template``: a translated preferences.html."""
        source = Path(template) if template else resources.files(__package__).joinpath("preferences.html")
        settings = json.dumps([s.to_message() for s in self.settings], ensure_ascii=False).replace("<", "\\u003c")
        Path(path).write_text(source.read_text(encoding="utf-8").replace("{{settings}}", settings), encoding="utf-8")

    def limit(self, study: Study) -> Study:
        """The study with its parameter ranges cut to the participant's limits."""
        own = self._matching(study)

        def cut(p: Parameter) -> Parameter:
            s = own.get(p.key)
            if s is None:
                return p
            low = p.low if s.minimum is None else max(p.low, s.minimum)
            high = p.high if s.maximum is None else min(p.high, s.maximum)
            if low >= high:
                raise ValueError(f"The study cannot keep the participant's limits of '{p.key}' "
                                 f"({s.minimum} to {s.maximum}): its range is {p.low:g} to {p.high:g}.")
            return replace(p, low=low, high=high)

        return replace(study, parameters=[cut(p) for p in study.parameters])

    def start(self, study: Study) -> Dict[str, float]:
        """The participant's values for the parameters of the study, moved into its ranges if necessary."""
        own = self._matching(study)
        return {p.key: float(min(max(own[p.key].value, p.low), p.high)) for p in study.parameters if p.key in own}

    def _matching(self, study: Study) -> Dict[str, Setting]:
        own = {s.key: s for s in self.settings}
        for p in study.parameters:
            if p.key in own and own[p.key].unit != p.unit:
                raise ValueError(f"'{p.key}' has the unit '{own[p.key].unit}' in the participant's settings "
                                 f"and '{p.unit}' in the study.")
        return own


def _position(design: Mapping[str, str], p: Parameter) -> float:
    return (float(design[p.key]) - p.low) / (p.high - p.low)


def _final_design(study: Study, rows: List[Dict[str, str]]) -> Dict[str, str]:
    """The choice of Unity's final design round (docs/unity-manual.md, section 8.10.8)."""
    flag = "IsPareto" if rows and "IsPareto" in rows[0] else "IsBest"
    best = [i for i, row in enumerate(rows) if row[flag] == "TRUE"]
    if not best:
        raise ValueError(f"No design of this run is marked in '{flag}'.")
    scores = []
    for o in study.objectives:
        values = [(-1 if o.minimize else 1) * float(row[o.key]) for row in rows]
        span = max(values) - min(values)
        scores.append([(v - min(values)) / span if span else 0.5 for v in values])

    def rank(i: int) -> Tuple[float, ...]:
        own = [column[i] for column in scores]
        from_middle = [_position(rows[i], p) - 0.5 for p in study.parameters]
        return (round(math.dist(own, [1.0] * len(own)), 6), -round(min(own), 6), round(math.hypot(*from_middle), 6),
                int(rows[i]["Iteration"]))

    return rows[min(best, key=rank)]

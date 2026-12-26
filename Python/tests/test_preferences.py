"""Tests for interactive_bo.preferences: the learned design, the page for the participant and the approved file."""

import json
import os
import pathlib
import re
import sys
import tempfile
import unittest

_CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from interactive_bo import Objective, Parameter, Preferences, Setting, Study  # noqa: E402

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None

SCHEMA_PATH = pathlib.Path(_CORE_DIR).parent / "protocol" / "ibo-preferences-v1.schema.json"
HEADER = "UserID;ConditionID;GroupID;Timestamp;Iteration;Phase;"
STUDY = Study([Parameter("volume", 40, 80, label="Volume of the voice", unit="dB"), Parameter("lead", 0.0, 1.0)],
              [Objective("clear", 0, 10), Objective("calm", 0, 10)])
APPROVED = {
    "format": "ibo-preferences", "version": 1, "approved": "2026-12-26",
    "settings": [{"key": "volume", "label": "Volume of the voice", "unit": "dB", "value": 62, "min": 50, "max": 70,
                  "origin": "chosen"},
                 {"key": "lead", "value": 0.25}, {"key": "colour", "value": 3}],
}


class PreferencesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def write_log(self, header, *rows):
        text = "\n".join((HEADER + header,) + rows) + "\n"
        (self.folder / "ObservationsPerEvaluation.csv").write_text(text, encoding="utf-8")

    def load(self, names=None, **changes):
        path = self.folder / "my-settings.json"
        path.write_text(json.dumps({**APPROVED, **changes}), encoding="utf-8")
        return Preferences.load(path, names)

    def test_the_learned_design_is_the_one_that_unity_shows_last(self):
        two = "IsPareto;clear;calm;volume;lead"
        slow = [Objective("clear", 0, 1000, minimize=True), Objective("calm", 0, 10)]
        # The first two cases are those of Unity's FinalDesignSelectorEditModeTests.
        cases = {
            "balanced": (STUDY.objectives, two, 60, "P;A;-1;t;1;sampling;TRUE;2;8;44;0.1", "P;A;-1;t;2;sampling;TRUE;8;2;76;0.9",
                         "P;A;-1;t;3;optimization;TRUE;6;6;60;0.5", "P;A;-1;t;4;finaldesign;TRUE;9;9;56;0.4"),
            "smaller is better": (slow, two, 76, "P;A;-1;t;1;sampling;TRUE;900;6;44;0.1",
                                  "P;A;-1;t;2;sampling;TRUE;300;8;76;0.9", "P;A;-1;t;3;optimization;TRUE;600;7;60;0.5"),
            "not marked": (STUDY.objectives, two, 44, "P;A;-1;t;1;sampling;TRUE;2;8;44;0.1", "P;A;-1;t;2;sampling;FALSE;9;9;76;0.9"),
            "tie: nearer to the middle": (STUDY.objectives[:1], "IsBest;clear;volume;lead", 64, "P;A;-1;t;1;sampling;TRUE;7;44;0.1",
                                          "P;A;-1;t;2;sampling;FALSE;3;60;0.5", "P;A;-1;t;3;optimization;TRUE;7;64;0.4"),
            "tie: earlier": (STUDY.objectives[:1], "IsBest;clear;volume;lead", 56, "P;A;-1;t;1;sampling;TRUE;7;56;0.5",
                             "P;A;-1;t;2;sampling;TRUE;7;64;0.5"),
        }
        for name, (objectives, header, volume, *rows) in cases.items():
            with self.subTest(name):
                self.write_log(header, *rows)
                learned = Preferences.from_log(Study(STUDY.parameters, objectives), self.folder)
                self.assertEqual(learned.settings[0], Setting("volume", volume, "Volume of the voice", "dB"))

    def test_learned_values_are_rounded_within_the_range(self):
        parameters = [Parameter("volume", 40, 80), Parameter("lead", 0.1234, 1.0), Parameter("steps", 0, 20000)]
        self.write_log("IsBest;clear;volume;lead;steps", "P;A;-1;t;1;sampling;TRUE;7;61.83726;0.1234;12345.6")
        learned = Preferences.from_log(Study(parameters, STUDY.objectives[:1]), self.folder)
        self.assertEqual([s.value for s in learned.settings], [61.8, 0.1234, 12300])

    def test_settings_without_effect_are_left_out(self):
        parameters = [Parameter("opacity", 0, 2), Parameter("size", 0, 1, gated_by="opacity", gate_threshold=0.25),
                      Parameter("blur", 0, 1, gated_by="size")]
        for opacity, size, expected in ((0.5, 0.3, ["opacity"]), (0.6, 0.0, ["opacity", "size"]), (0.6, 0.3, ["opacity", "size", "blur"])):
            self.write_log("IsBest;clear;opacity;size;blur", f"P;A;-1;t;1;sampling;TRUE;7;{opacity};{size};0.5")
            with self.subTest(opacity=opacity, size=size):
                learned = Preferences.from_log(Study(parameters, STUDY.objectives[:1]), self.folder)
                self.assertEqual([s.key for s in learned.settings], expected)

    def test_a_run_without_a_marked_design_is_refused(self):
        for rows in ([], ["P;A;-1;t;1;sampling;FALSE;7;44;0.1"]):
            self.write_log("IsBest;clear;volume;lead", *rows)
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "No design of this run is marked"):
                Preferences.from_log(STUDY, self.folder)

    def test_the_page_holds_the_settings_and_names_every_field(self):
        settings = (Setting("volume", 62, "Volume </script><b>", "dB"), Setting("lead", 0.25))
        Preferences(settings).write_page(self.folder / "page.html")
        page = (self.folder / "page.html").read_text(encoding="utf-8")
        data = re.search(r'<script type="application/json">(.*?)</script>', page, re.DOTALL).group(1)
        self.assertEqual(json.loads(data), [s.to_message() for s in settings])
        fields = [line for line in page.splitlines() if "<input" in line]
        self.assertEqual(len(fields), 4)
        self.assertTrue(all("<label>" in line for line in fields), fields)

        translated = self.folder / "de.html"
        translated.write_text("<h1>Ihre Einstellungen</h1>{{settings}}", encoding="utf-8")
        Preferences(settings[1:]).write_page(self.folder / "page.html", template=translated)
        self.assertEqual((self.folder / "page.html").read_text(encoding="utf-8"),
                         '<h1>Ihre Einstellungen</h1>[{"key": "lead", "value": 0.25, "origin": "learned"}]')

    def test_the_next_study_starts_from_the_approved_settings_within_the_limits(self):
        own = self.load()
        study = own.limit(STUDY)
        self.assertEqual([(p.key, p.low, p.high) for p in study.parameters], [("volume", 50, 70), ("lead", 0, 1)])
        self.assertEqual((STUDY.parameters[0].low, study.objectives), (40, STUDY.objectives))
        self.assertEqual(own.start(study), {"volume": 62.0, "lead": 0.25})

        quieter = Study([Parameter("voice", 40, 55, unit="dB")], STUDY.objectives)
        own = self.load(names={"volume": "voice"})
        self.assertEqual(own.start(own.limit(quieter)), {"voice": 55.0})

    def test_settings_that_do_not_fit_the_study_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unit 'dB' in the participant's settings and '%' in the study"):
            self.load().start(Study([Parameter("volume", 0, 100, unit="%")], STUDY.objectives))
        with self.assertRaisesRegex(ValueError, "cannot keep the participant's limits of 'volume'"):
            self.load().limit(Study([Parameter("volume", 70, 90, unit="dB")], STUDY.objectives))

    def test_only_approved_and_complete_files_are_read(self):
        for message, changes in {
            "no ibo-preferences file of version 1": {"version": 2},
            "has not approved": {"approved": ""},
            "needs numbers with minimum <= value <= maximum": {"settings": [{"key": "volume", "value": 62, "max": 50}]},
            "holds a setting twice": {"settings": [{"key": "volume", "value": 62}] * 2},
        }.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(**changes)
        for value in (float("nan"), "62", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "needs numbers"):
                self.load(settings=[{"key": "volume", "value": value}])

    def test_a_saved_file_is_read_back_and_fits_the_schema(self):
        own = self.load()
        own.save(self.folder / "copy.json")
        self.assertEqual(Preferences.load(self.folder / "copy.json"), own)
        with self.assertRaisesRegex(ValueError, "Set 'approved'"):
            Preferences(own.settings).save(self.folder / "copy.json")
        if jsonschema is None:
            self.skipTest("the schema check needs jsonschema")
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        check = jsonschema.Draft202012Validator(schema)
        for data in (APPROVED, json.loads((self.folder / "copy.json").read_text(encoding="utf-8"))):
            check.validate(data)
        for name in ("userId", "rating"):  # nothing else travels with the settings
            self.assertFalse(check.is_valid({**APPROVED, name: "P01"}))


if __name__ == "__main__":
    unittest.main()

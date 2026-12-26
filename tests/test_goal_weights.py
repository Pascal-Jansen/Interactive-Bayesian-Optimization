"""Tests for goal_weights.py: which goals are accepted, and how a goal message changes them."""

import math
import os
import sys
import unittest

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _stubs import BACKEND_DIR  # noqa: E402

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import goal_weights  # noqa: E402


class GoalTests(unittest.TestCase):
    def test_weights_default_to_equal_and_are_scaled(self):
        self.assertEqual(goal_weights.Goal([{}, {}], ["a", "b"]).weights, [0.5, 0.5])
        self.assertEqual(goal_weights.Goal([{"weight": 3}, {"weight": 1}], ["a", "b"]).weights, [0.75, 0.25])

    def test_goal_message_replaces_the_weights(self):
        goal = goal_weights.Goal([{}, {}], ["a", "b"])
        goal.handle_message({"type": "status"})
        self.assertEqual(goal.weights, [0.5, 0.5])
        goal.handle_message({"type": "goal", "weights": {"b": 2, "a": 0}})
        self.assertEqual(goal.weights, [0.0, 1.0])

    def test_unusable_goals_are_refused(self):
        for weights in (None, {"a": 1}, {"a": 1, "b": 1, "c": 1}, {"a": 0, "b": 0}, {"a": -1, "b": 2},
                        {"a": math.nan, "b": 1}, {"a": math.inf, "b": 1}, {"a": True, "b": 1}, {"a": "1", "b": 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                goal_weights.normalize_weights(weights, ["a", "b"])

    def test_best_design_is_chosen_among_the_allowed_ones(self):
        goal = goal_weights.Goal([{}, {"weight": 0}], ["a", "b"])
        self.assertEqual(goal.best_flags(np.array([[1, 0], [3, 0], [2, 9]]), [True, False, True]), ["FALSE", "FALSE", "TRUE"])
        self.assertEqual(goal.best_flags(np.array([[1, 0], [3, 0]]), [False, False]), ["FALSE", "FALSE"])


if __name__ == "__main__":
    unittest.main()

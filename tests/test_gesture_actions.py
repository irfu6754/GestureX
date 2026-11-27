"""Tests for stable gesture-to-action mapping and transition handling."""

import unittest

from src.gesture_actions import GestureActionMapper, map_gesture_to_action


class GestureActionMappingTests(unittest.TestCase):
    def test_all_gesture_mappings(self):
        self.assertEqual(map_gesture_to_action("OPEN_PALM"), "PAUSE")
        self.assertEqual(map_gesture_to_action("FIST"), "STOP")
        self.assertEqual(map_gesture_to_action("PINCH"), "SELECT")
        self.assertEqual(map_gesture_to_action("TWO_FINGER_SCROLL"), "SCROLL")
        self.assertEqual(map_gesture_to_action("THUMBS_UP"), "NO_ACTION")
        self.assertEqual(map_gesture_to_action("UNKNOWN"), "NO_ACTION")

    def test_same_gesture_does_not_repeat_action(self):
        mapper = GestureActionMapper()
        self.assertEqual(mapper.update("OPEN_PALM"), "PAUSE")
        self.assertIsNone(mapper.update("OPEN_PALM"))
        self.assertIsNone(mapper.update("OPEN_PALM"))

    def test_changing_gestures_emits_each_new_action(self):
        mapper = GestureActionMapper()
        self.assertEqual(mapper.update("OPEN_PALM"), "PAUSE")
        self.assertEqual(mapper.update("FIST"), "STOP")
        self.assertEqual(mapper.update("PINCH"), "SELECT")

    def test_unknown_resets_active_action_once(self):
        mapper = GestureActionMapper()
        self.assertEqual(mapper.update("FIST"), "STOP")
        self.assertEqual(mapper.active_action, "STOP")
        self.assertEqual(mapper.update("UNKNOWN"), "NO_ACTION")
        self.assertIsNone(mapper.active_action)
        self.assertIsNone(mapper.update("UNKNOWN"))

    def test_recognized_gesture_triggers_again_after_unknown(self):
        mapper = GestureActionMapper()
        self.assertEqual(mapper.update("PINCH"), "SELECT")
        self.assertEqual(mapper.update("UNKNOWN"), "NO_ACTION")
        self.assertEqual(mapper.update("PINCH"), "SELECT")

    def test_initial_unknown_does_not_emit_redundant_action(self):
        mapper = GestureActionMapper()
        self.assertIsNone(mapper.update("UNKNOWN"))


if __name__ == "__main__":
    unittest.main()

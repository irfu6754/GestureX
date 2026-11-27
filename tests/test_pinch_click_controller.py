"""Safety tests for one-shot pinch-to-click behavior (all clicks are mocked)."""

import unittest
from unittest.mock import Mock

from src.pinch_click_controller import PinchClickController


class PinchClickControllerTests(unittest.TestCase):
    def setUp(self):
        self.mouse = Mock()
        self.controller = PinchClickController(pyautogui_module=self.mouse)

    def arm(self):
        self.assertEqual(
            self.controller.update("OPEN_PALM", "OPEN_PALM"), "READY"
        )

    def stable_pinch(self):
        return self.controller.update("PINCH", "PINCH")

    def test_one_stable_pinch_produces_one_left_click(self):
        self.arm()
        # Early raw pinch frames are not stable, so they must not click.
        self.controller.update("PINCH", "OPEN_PALM")
        self.controller.update("PINCH", "OPEN_PALM")
        self.assertEqual(self.stable_pinch(), "CLICKED")
        self.mouse.click.assert_called_once_with(button="left", _pause=False)

    def test_holding_pinch_does_not_repeat_clicks(self):
        self.arm()
        for _ in range(30):
            self.stable_pinch()
        self.mouse.click.assert_called_once_with(button="left", _pause=False)
        self.assertEqual(self.controller.status, "CLICKED")

    def test_open_palm_release_rearms_for_next_click(self):
        self.arm()
        self.stable_pinch()
        self.assertEqual(
            self.controller.update("OPEN_PALM", "OPEN_PALM"), "READY"
        )
        self.stable_pinch()
        self.assertEqual(self.mouse.click.call_count, 2)

    def test_unstable_pinch_does_not_click(self):
        self.arm()
        for _ in range(5):
            self.controller.update("PINCH", "OPEN_PALM")
        self.mouse.click.assert_not_called()

    def test_pinch_without_a_release_is_not_armed(self):
        for _ in range(5):
            self.stable_pinch()
        self.mouse.click.assert_not_called()
        self.assertEqual(self.controller.status, "DISABLED")

    def test_unknown_disarms_and_does_not_click(self):
        self.arm()
        self.controller.update("UNKNOWN", "OPEN_PALM")
        self.assertFalse(self.controller.armed)
        self.stable_pinch()
        self.mouse.click.assert_not_called()

    def test_fist_disarms_and_does_not_click(self):
        self.arm()
        self.controller.update("FIST", "OPEN_PALM")
        self.assertFalse(self.controller.armed)
        self.stable_pinch()
        self.mouse.click.assert_not_called()

    def test_scrolling_disarms_clicks_to_prevent_accidental_clicks(self):
        self.arm()
        self.controller.update("TWO_FINGER_SCROLL", "TWO_FINGER_SCROLL")
        self.assertFalse(self.controller.armed)
        self.stable_pinch()
        self.mouse.click.assert_not_called()

    def test_hand_disappearance_disarms_and_does_not_click(self):
        self.arm()
        self.controller.update("UNKNOWN", "OPEN_PALM", hand_present=False)
        self.assertFalse(self.controller.armed)
        self.stable_pinch()
        self.mouse.click.assert_not_called()

    def test_shutdown_prevents_later_clicks(self):
        self.arm()
        self.controller.shutdown()
        for _ in range(5):
            self.stable_pinch()
        self.mouse.click.assert_not_called()
        self.assertEqual(self.controller.status, "DISABLED")


if __name__ == "__main__":
    unittest.main()

"""Tests for scroll movement using a mocked PyAutoGUI API."""

import unittest
from unittest.mock import Mock

from src.scroll_controller import ScrollController


def make_controller(*, sensitivity=80.0, smoothing=1.0, dead_zone=0.002):
    """Create a controller that cannot scroll the real system."""
    mouse = Mock()
    controller = ScrollController(
        sensitivity=sensitivity,
        smoothing=smoothing,
        dead_zone=dead_zone,
        pyautogui_module=mouse,
    )
    return controller, mouse


def update(controller, y, *, raw="TWO_FINGER_SCROLL", stable="TWO_FINGER_SCROLL", hand=True):
    return controller.update(raw, stable, y, hand_present=hand)


class ScrollControllerTests(unittest.TestCase):
    def test_finger_movement_up_scrolls_page_up(self):
        controller, mouse = make_controller()
        self.assertEqual(update(controller, 0.5), 0)  # calibrate neutral point
        self.assertEqual(update(controller, 0.4), 8)
        mouse.scroll.assert_called_once_with(8, _pause=False)

    def test_finger_movement_down_scrolls_page_down(self):
        controller, mouse = make_controller()
        update(controller, 0.5)
        self.assertEqual(update(controller, 0.6), -8)
        mouse.scroll.assert_called_once_with(-8, _pause=False)

    def test_dead_zone_ignores_small_movement(self):
        controller, mouse = make_controller(dead_zone=0.01)
        update(controller, 0.5)
        update(controller, 0.505)
        mouse.scroll.assert_not_called()

    def test_smoothing_reduces_each_frame_scroll_amount(self):
        controller, mouse = make_controller(sensitivity=100.0, smoothing=0.5)
        update(controller, 0.5)
        self.assertEqual(update(controller, 0.4), 5)
        mouse.scroll.assert_called_once_with(5, _pause=False)

    def test_scroll_requires_matching_raw_and_stable_gesture(self):
        controller, mouse = make_controller()
        update(controller, 0.5, stable="OPEN_PALM")
        self.assertFalse(controller.active)
        update(controller, 0.4, raw="UNKNOWN")
        mouse.scroll.assert_not_called()

    def test_scroll_deactivates_immediately_when_gesture_becomes_invalid(self):
        controller, mouse = make_controller()
        update(controller, 0.5)
        self.assertTrue(controller.active)
        update(controller, 0.4, raw="UNKNOWN", stable="TWO_FINGER_SCROLL")
        self.assertFalse(controller.active)
        mouse.scroll.assert_not_called()

    def test_hand_disappearance_stops_scroll_and_resets_reference(self):
        controller, mouse = make_controller()
        update(controller, 0.5)
        self.assertTrue(controller.active)
        update(controller, None, raw="UNKNOWN", stable="TWO_FINGER_SCROLL", hand=False)
        self.assertFalse(controller.active)

        # Reappearance calibrates a fresh baseline without generating a jump.
        self.assertEqual(update(controller, 0.1), 0)
        mouse.scroll.assert_not_called()

    def test_shutdown_disables_scrolling(self):
        controller, mouse = make_controller()
        update(controller, 0.5)
        controller.shutdown()
        self.assertEqual(update(controller, 0.2), 0)
        self.assertFalse(controller.active)
        mouse.scroll.assert_not_called()


if __name__ == "__main__":
    unittest.main()

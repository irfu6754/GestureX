"""Timed session-state and interaction-safety tests using mocked PyAutoGUI."""

import unittest
from unittest.mock import Mock

from src.control_mode import ControlModeManager
from src.cursor_controller import CursorController
from src.pinch_click_controller import PinchClickController
from src.scroll_controller import ScrollController


class FakeClock:
    def __init__(self, now=10.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_active(manager, clock):
    """Activate an initially inactive manager with its timed open-palm rule."""
    manager.update("OPEN_PALM")
    clock.advance(1.0)
    assert manager.update("OPEN_PALM") == "ACTIVE"


class ControlModeManagerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.mode = ControlModeManager(clock=self.clock)

    def test_starts_inactive_and_interaction_paused(self):
        self.assertFalse(self.mode.active)
        self.assertEqual(self.mode.status, "INACTIVE")
        self.assertEqual(
            self.mode.interaction_status("OPEN_PALM", "OPEN_PALM"), "PAUSED"
        )

    def test_open_palm_activates_after_one_second_and_shows_countdown(self):
        self.assertIsNone(self.mode.update("OPEN_PALM"))
        self.assertEqual(self.mode.countdown_text, "ACTIVATING IN: 1.0s")
        self.clock.advance(0.9)
        self.assertIsNone(self.mode.update("OPEN_PALM"))
        self.assertTrue(self.mode.countdown_text.startswith("ACTIVATING IN: 0.1s"))
        self.clock.advance(0.1)
        self.assertEqual(self.mode.update("OPEN_PALM"), "ACTIVE")
        self.assertEqual(self.mode.status, "ACTIVE")
        self.assertEqual(self.mode.countdown_text, "")

    def test_short_fist_only_pauses_then_control_resumes(self):
        make_active(self.mode, self.clock)
        self.mode.update("FIST")
        self.assertTrue(self.mode.active)
        self.assertEqual(self.mode.countdown_text, "DEACTIVATING IN: 2.0s")
        self.assertEqual(self.mode.interaction_status("FIST", "FIST"), "PAUSED")

        self.clock.advance(1.9)
        self.assertIsNone(self.mode.update("FIST"))
        self.assertTrue(self.mode.active)
        self.mode.update("OPEN_PALM")
        self.assertEqual(self.mode.status, "ACTIVE")
        self.assertEqual(
            self.mode.interaction_status("OPEN_PALM", "OPEN_PALM"), "READY"
        )

    def test_two_second_fist_deactivates_once(self):
        make_active(self.mode, self.clock)
        self.mode.update("FIST")
        self.clock.advance(1.99)
        self.assertIsNone(self.mode.update("FIST"))
        self.assertTrue(self.mode.active)

        self.clock.advance(0.02)
        self.assertEqual(self.mode.update("FIST"), "INACTIVE")
        self.assertFalse(self.mode.active)
        for _ in range(20):
            self.assertIsNone(self.mode.update("FIST"))
        self.assertEqual(self.mode.status, "INACTIVE")

    def test_interrupted_fist_resets_its_timer(self):
        make_active(self.mode, self.clock)
        self.mode.update("FIST")
        self.clock.advance(1.5)
        self.assertIsNone(self.mode.update("UNKNOWN"))
        self.assertEqual(self.mode.countdown_text, "")

        self.clock.advance(5.0)
        self.assertIsNone(self.mode.update("FIST"))  # new hold starts now
        self.clock.advance(1.9)
        self.assertIsNone(self.mode.update("FIST"))
        self.assertTrue(self.mode.active)
        self.clock.advance(0.2)
        self.assertEqual(self.mode.update("FIST"), "INACTIVE")

    def test_tracking_loss_resets_fist_timer(self):
        make_active(self.mode, self.clock)
        self.mode.update("FIST")
        self.clock.advance(1.0)
        self.assertIsNone(self.mode.update("FIST", hand_present=False))
        self.clock.advance(5.0)
        self.assertIsNone(self.mode.update("FIST"))
        self.clock.advance(1.99)
        self.assertIsNone(self.mode.update("FIST"))
        self.assertTrue(self.mode.active)
        self.clock.advance(0.02)
        self.assertEqual(self.mode.update("FIST"), "INACTIVE")

    def test_interrupted_open_palm_resets_activation_timer(self):
        self.mode.update("OPEN_PALM")
        self.clock.advance(0.6)
        self.assertIsNone(self.mode.update("UNKNOWN"))
        self.clock.advance(3.0)
        self.assertIsNone(self.mode.update("FIST"))
        self.assertFalse(self.mode.active)

        self.mode.update("OPEN_PALM")
        self.clock.advance(0.9)
        self.assertIsNone(self.mode.update("OPEN_PALM"))
        self.assertFalse(self.mode.active)
        self.clock.advance(0.1)
        self.assertEqual(self.mode.update("OPEN_PALM"), "ACTIVE")

    def test_tracking_loss_resets_activation_timer(self):
        self.mode.update("OPEN_PALM")
        self.clock.advance(0.5)
        self.assertIsNone(self.mode.update("OPEN_PALM", hand_present=False))
        self.clock.advance(5.0)
        self.assertIsNone(self.mode.update("OPEN_PALM"))
        self.assertFalse(self.mode.active)
        self.clock.advance(1.0)
        self.assertEqual(self.mode.update("OPEN_PALM"), "ACTIVE")

    def test_holding_open_palm_after_activation_does_not_retrigger(self):
        self.mode.update("OPEN_PALM")
        self.clock.advance(1.0)
        self.assertEqual(self.mode.update("OPEN_PALM"), "ACTIVE")
        self.clock.advance(20.0)
        for _ in range(20):
            self.assertIsNone(self.mode.update("OPEN_PALM"))
        self.assertTrue(self.mode.active)

    def test_unknown_and_lost_hand_never_deactivate_an_active_session(self):
        make_active(self.mode, self.clock)
        self.mode.update("FIST")
        self.clock.advance(1.0)
        self.mode.update("UNKNOWN")
        self.assertIsNone(self.mode.update("FIST", hand_present=False))
        self.assertTrue(self.mode.active)

    def test_interaction_state_is_independent_of_session_state(self):
        make_active(self.mode, self.clock)
        self.assertEqual(
            self.mode.interaction_status("OPEN_PALM", "OPEN_PALM"), "READY"
        )
        self.assertEqual(self.mode.interaction_status("FIST", "FIST"), "PAUSED")
        self.assertEqual(
            self.mode.interaction_status("UNKNOWN", "UNKNOWN"), "PAUSED"
        )
        self.assertEqual(
            self.mode.interaction_status("OPEN_PALM", "OPEN_PALM", hand_present=False),
            "PAUSED",
        )
        # A one-frame raw/stable transition is paused in the overlay while the
        # individual controllers retain their existing edge/stability logic.
        self.assertEqual(
            self.mode.interaction_status("PINCH", "OPEN_PALM"), "PAUSED"
        )

    def test_inactive_mode_blocks_cursor_click_and_scroll(self):
        mouse = Mock()
        mouse.size.return_value = (1000, 800)
        mouse.position.return_value = (500, 400)
        cursor = CursorController(pyautogui_module=mouse)
        click = PinchClickController(pyautogui_module=mouse)
        scroll = ScrollController(pyautogui_module=mouse)

        raw = self.mode.gate_gesture("OPEN_PALM")
        stable = self.mode.gate_gesture("OPEN_PALM")
        cursor.process_frame(raw, stable, (0.5, 0.5))
        click.update(self.mode.gate_gesture("PINCH"), self.mode.gate_gesture("PINCH"))
        scroll.update(
            self.mode.gate_gesture("TWO_FINGER_SCROLL"),
            self.mode.gate_gesture("TWO_FINGER_SCROLL"),
            0.5,
        )

        self.assertFalse(cursor.active)
        self.assertFalse(scroll.active)
        mouse.moveTo.assert_not_called()
        mouse.click.assert_not_called()
        mouse.scroll.assert_not_called()

    def test_fist_stops_interaction_without_deactivating_session(self):
        mouse = Mock()
        mouse.size.return_value = (1000, 800)
        mouse.position.return_value = (500, 400)
        cursor = CursorController(pyautogui_module=mouse)
        click = PinchClickController(pyautogui_module=mouse)
        scroll = ScrollController(pyautogui_module=mouse)

        make_active(self.mode, self.clock)
        cursor.process_frame("OPEN_PALM", "OPEN_PALM", (0.5, 0.5))
        click.update("OPEN_PALM", "OPEN_PALM")
        scroll.update("TWO_FINGER_SCROLL", "TWO_FINGER_SCROLL", 0.5)
        self.assertTrue(cursor.active)
        self.assertTrue(scroll.active)

        self.mode.update("FIST")
        cursor.process_frame("FIST", "FIST", (0.6, 0.6))
        click.update("FIST", "FIST")
        scroll.update("FIST", "FIST", 0.6)

        self.assertTrue(self.mode.active)
        self.assertEqual(self.mode.interaction_status("FIST", "FIST"), "PAUSED")
        self.assertFalse(cursor.active)
        self.assertFalse(scroll.active)
        mouse.moveTo.assert_not_called()
        mouse.click.assert_not_called()
        mouse.scroll.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Gesture-driven rotation calibration tests with mocked OS input controllers."""

import unittest
from math import cos, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src.cursor_controller import CursorController
from src.pinch_click_controller import PinchClickController
from src.rotation_calibration import RotationCalibrationController
from src.rotation_estimator import RotationEstimator
from src.scroll_controller import ScrollController


SCROLL_POSE = "TWO_FINGER_SCROLL"


class FakeClock:
    def __init__(self):
        self.now = 20.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def landmarks_for_palm():
    points = np.zeros((21, 3), dtype=float)
    points[0] = (0.0, 0.0, 0.0)
    points[5] = (1.0, 0.5, 0.0)
    points[9] = (0.0, 1.0, 0.0)
    points[17] = (-1.0, 0.5, 0.0)
    return to_landmarks(points)


def to_landmarks(points):
    return [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in points]


def rotate_hand(hand, axis, angle):
    angle = radians(angle)
    c = cos(angle)
    s = sin(angle)
    if axis == "x":
        matrix = np.array(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=float)
    elif axis == "y":
        matrix = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=float)
    else:
        matrix = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=float)
    points = np.array([(item.x, item.y, item.z) for item in hand])
    return to_landmarks(points @ matrix.T)


class RotationCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.estimator = RotationEstimator(calibration_frames=3, smoothing=1.0)
        self.request_recalibration = Mock(wraps=self.estimator.request_recalibration)
        self.estimator.request_recalibration = self.request_recalibration
        self.neutral_hand = landmarks_for_palm()
        for _ in range(3):
            self.estimator.update(self.neutral_hand)
        self.assertTrue(self.estimator.calibrated)
        self.calibration = RotationCalibrationController(
            self.estimator,
            hold_seconds=2.0,
            capture_seconds=2.0,
            clock=self.clock,
        )

    def enter_capture(self):
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, session_active=True), "WAITING"
        )
        self.clock.advance(2.01)
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, session_active=True), "CAPTURING"
        )
        self.assertTrue(self.estimator.recalibration_pending)
        self.assertTrue(self.calibration.blocks_interactions)

    def test_successful_hold_and_capture_commits_new_neutral(self):
        rotated_hand = rotate_hand(self.neutral_hand, "y", 27)
        self.enter_capture()
        self.assertEqual(
            self.calibration.instruction,
            "Hold your hand in a comfortable neutral orientation",
        )

        # Samples are taken from MediaPipe-style 3D world landmarks during the
        # two-second capture window, then committed as one neutral reference.
        for _ in range(4):
            self.estimator.update(rotated_hand)
            self.clock.advance(0.5)
            self.calibration.update(SCROLL_POSE, session_active=True)

        self.assertEqual(self.calibration.status, "COMPLETE")
        self.assertEqual(self.calibration.instruction, "ROTATION CALIBRATION COMPLETE")
        reading = self.estimator.update(rotated_hand)
        self.assertAlmostEqual(reading.pitch_deg, 0.0, places=5)
        self.assertTrue(self.calibration.blocks_interactions)

        # The completed pose must be released before a new calibration begins.
        self.calibration.update("OPEN_PALM", session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.assertFalse(self.calibration.blocks_interactions)

    def test_interrupted_hold_restarts_timer_instead_of_capturing(self):
        self.calibration.update(SCROLL_POSE, session_active=True)
        self.clock.advance(1.5)
        self.calibration.update("OPEN_PALM", session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.assertFalse(self.estimator.recalibration_pending)

        self.clock.advance(10.0)
        self.calibration.update(SCROLL_POSE, session_active=True)
        self.clock.advance(1.9)
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, session_active=True), "WAITING"
        )
        self.assertFalse(self.estimator.recalibration_pending)
        self.clock.advance(0.2)
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, session_active=True), "CAPTURING"
        )

    def test_tracking_loss_during_capture_cancels_and_preserves_old_reference(self):
        rotated_hand = rotate_hand(self.neutral_hand, "z", 19)
        self.enter_capture()
        self.estimator.update(rotated_hand)
        self.clock.advance(0.5)
        self.calibration.update(SCROLL_POSE, session_active=True)

        self.estimator.update(None)
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, hand_present=False, session_active=True),
            "CANCELLED",
        )
        self.assertEqual(
            self.calibration.instruction, "ROTATION CALIBRATION CANCELLED"
        )
        self.assertTrue(self.estimator.calibrated)
        self.assertFalse(self.estimator.recalibration_pending)

        # The interrupted candidate was discarded; relative yaw still uses the
        # committed neutral from before calibration began.
        reading = self.estimator.update(rotated_hand)
        self.assertAlmostEqual(reading.yaw_deg, 19.0, places=5)

    def test_cancelled_capture_requires_release_before_retriggering(self):
        self.enter_capture()
        self.calibration.update("FIST", session_active=True)
        self.assertEqual(self.calibration.status, "CANCELLED")
        self.assertFalse(self.estimator.recalibration_pending)

        # The held scroll pose alone cannot restart; a tracked release is needed.
        self.calibration.update(SCROLL_POSE, session_active=True)
        self.assertEqual(self.calibration.status, "CANCELLED")
        self.assertFalse(self.estimator.recalibration_pending)
        self.calibration.update("OPEN_PALM", session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.calibration.update(SCROLL_POSE, session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.assertFalse(self.estimator.recalibration_pending)

    def test_calibration_takes_priority_over_scroll_and_other_actions(self):
        mouse = Mock()
        mouse.size.return_value = (1000, 800)
        mouse.position.return_value = (500, 400)
        cursor = CursorController(pyautogui_module=mouse)
        click = PinchClickController(pyautogui_module=mouse)
        scroll = ScrollController(pyautogui_module=mouse)

        self.enter_capture()
        # The tracker passes UNKNOWN while calibration blocks interactions.
        gated_raw = "UNKNOWN" if self.calibration.blocks_interactions else SCROLL_POSE
        gated_stable = "UNKNOWN" if self.calibration.blocks_interactions else SCROLL_POSE
        cursor.process_frame(gated_raw, gated_stable, (0.5, 0.5))
        click.update(gated_raw, gated_stable, hand_present=False)
        scroll.update(gated_raw, gated_stable, 0.5, hand_present=False)

        self.assertFalse(cursor.active)
        self.assertFalse(scroll.active)
        mouse.moveTo.assert_not_called()
        mouse.click.assert_not_called()
        mouse.scroll.assert_not_called()

    def test_moving_two_finger_pose_is_treated_as_scroll_not_calibration(self):
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, control_y=0.50), "WAITING"
        )
        self.assertTrue(self.calibration.blocks_interactions)

        # A deliberate vertical movement crosses the configured intent
        # threshold. The held pose then remains available to ScrollController.
        self.clock.advance(0.3)
        self.assertEqual(
            self.calibration.update(SCROLL_POSE, control_y=0.53), "WAITING"
        )
        self.assertFalse(self.calibration.blocks_interactions)
        self.clock.advance(5.0)
        self.calibration.update(SCROLL_POSE, control_y=0.54)
        self.assertFalse(self.estimator.recalibration_pending)
        self.request_recalibration.assert_not_called()

        # A tracked release re-arms calibration for a later still hold.
        self.calibration.update("OPEN_PALM", control_y=0.54)
        self.calibration.update(SCROLL_POSE, control_y=0.54)
        self.assertTrue(self.calibration.blocks_interactions)

    def test_sustained_pose_triggers_only_once_until_release(self):
        self.enter_capture()
        self.assertEqual(self.request_recalibration.call_count, 1)

        for _ in range(6):
            self.estimator.update(self.neutral_hand)
            self.clock.advance(0.5)
            self.calibration.update(SCROLL_POSE, session_active=True)
        self.assertEqual(self.calibration.status, "COMPLETE")
        self.assertEqual(self.request_recalibration.call_count, 1)

        # A continuing pose cannot initiate a second calibration after success.
        self.clock.advance(5.0)
        for _ in range(4):
            self.calibration.update(SCROLL_POSE, session_active=True)
        self.assertEqual(self.calibration.status, "COMPLETE")
        self.assertEqual(self.request_recalibration.call_count, 1)

        self.calibration.update("OPEN_PALM", session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.calibration.update(SCROLL_POSE, session_active=True)
        self.assertEqual(self.calibration.status, "WAITING")
        self.assertEqual(self.request_recalibration.call_count, 1)


if __name__ == "__main__":
    unittest.main()

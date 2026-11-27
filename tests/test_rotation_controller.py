"""Tests for dry-run rotation command detection and hysteresis."""

import unittest
from types import SimpleNamespace

from src.rotation_controller import RotationController


class FakeClock:
    def __init__(self):
        self.now = 50.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def estimate(roll=0.0, pitch=0.0, yaw=0.0, calibrated=True, status="TRACKING"):
    return SimpleNamespace(
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_deg=yaw,
        calibration_status="CALIBRATED" if calibrated else "UNCALIBRATED",
        orientation_status=status,
        orientation_confident=True,
        orientation_warning=None,
    )


class RotationControllerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.controller = RotationController(clock=self.clock)

    def test_positive_and_negative_axis_mappings(self):
        cases = (
            ("ROLL", -25.0, "PREVIOUS", "NEGATIVE"),
            ("ROLL", 25.0, "NEXT", "POSITIVE"),
            ("PITCH", 25.0, "SCROLL_DOWN", "POSITIVE"),
            ("PITCH", -25.0, "SCROLL_UP", "NEGATIVE"),
            ("YAW", -25.0, "PREVIOUS_PROFILE", "NEGATIVE"),
            ("YAW", 25.0, "NEXT_PROFILE", "POSITIVE"),
        )
        for axis, value, command, direction in cases:
            with self.subTest(axis=axis, value=value):
                clock = FakeClock()
                controller = RotationController(clock=clock)
                angles = {"ROLL": 0.0, "PITCH": 0.0, "YAW": 0.0}
                angles[axis] = value
                reading = estimate(**{name.lower(): angle for name, angle in angles.items()})

                first = controller.update(reading, session_active=True)
                self.assertEqual(first.active_axis, axis)
                self.assertEqual(first.direction, direction)
                self.assertEqual(first.candidate_command, command)
                clock.advance(0.4)
                ready = controller.update(reading, session_active=True)
                self.assertTrue(ready.hold_satisfied)
                self.assertEqual(ready.candidate_command, command)

    def test_activation_threshold_boundary(self):
        below = self.controller.update(estimate(roll=19.99), session_active=True)
        self.assertFalse(below.threshold_crossed)
        crossed = self.controller.update(estimate(roll=20.0), session_active=True)
        self.assertTrue(crossed.threshold_crossed)
        self.assertEqual(crossed.active_axis, "ROLL")

    def test_both_roll_signs_require_twenty_degree_activation_threshold(self):
        for sign in (-1, 1):
            for magnitude in (8, 12, 19):
                with self.subTest(sign=sign, magnitude=magnitude):
                    controller = RotationController(clock=FakeClock())
                    state = controller.update(
                        estimate(roll=sign * magnitude), session_active=True
                    )
                    self.assertFalse(state.threshold_crossed)
                    self.assertIsNone(state.candidate_command)
                    self.assertFalse(state.hold_satisfied)
            for magnitude in (20, 21):
                with self.subTest(sign=sign, magnitude=magnitude):
                    controller = RotationController(clock=FakeClock())
                    state = controller.update(
                        estimate(roll=sign * magnitude), session_active=True
                    )
                    self.assertTrue(state.threshold_crossed)
                    self.assertEqual(state.active_axis, "ROLL")
                    self.assertEqual(state.direction, "POSITIVE" if sign > 0 else "NEGATIVE")
                    self.assertFalse(state.hold_satisfied)

    def test_exact_observed_subthreshold_sample_cannot_start_or_keep_ready_command(self):
        observed = estimate(roll=-9.9, pitch=-2.2, yaw=-4.2)

        fresh = RotationController(clock=FakeClock()).update(
            observed, session_active=True
        )
        self.assertEqual(fresh.status, "BELOW THRESHOLD")
        self.assertIsNone(fresh.candidate_command)
        self.assertFalse(fresh.threshold_crossed)
        self.assertFalse(fresh.hold_satisfied)

        clock = FakeClock()
        controller = RotationController(clock=clock)
        controller.update(estimate(roll=-21), session_active=True)
        clock.advance(0.4)
        ready = controller.update(estimate(roll=-21), session_active=True)
        self.assertEqual(ready.status, "READY")
        self.assertEqual(ready.candidate_command, "PREVIOUS")

        released = controller.update(observed, session_active=True)
        self.assertEqual(released.status, "RETURN TO NEUTRAL")
        self.assertEqual(
            released.suppression_reason,
            "COMMAND RELEASED; RETURN TO NEUTRAL",
        )
        self.assertIsNone(released.candidate_command)
        self.assertFalse(released.threshold_crossed)
        self.assertFalse(released.hold_satisfied)

    def test_twelve_degree_release_only_keeps_existing_command_above_boundary(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                clock = FakeClock()
                controller = RotationController(clock=clock)
                controller.update(estimate(roll=sign * 21), session_active=True)
                clock.advance(0.4)
                ready = controller.update(estimate(roll=sign * 21), session_active=True)
                self.assertEqual(ready.status, "READY")

                still_active = controller.update(
                    estimate(roll=sign * 19), session_active=True
                )
                self.assertEqual(still_active.status, "READY")
                self.assertTrue(still_active.threshold_crossed)

                released_at_boundary = controller.update(
                    estimate(roll=sign * 12), session_active=True
                )
                self.assertEqual(released_at_boundary.status, "RETURN TO NEUTRAL")
                self.assertIsNone(released_at_boundary.candidate_command)
                self.assertFalse(released_at_boundary.threshold_crossed)
                self.assertFalse(released_at_boundary.hold_satisfied)

                # The released candidate cannot be resurrected by the 12-degree
                # hysteresis edge; neutral re-arm is required first.
                blocked = controller.update(
                    estimate(roll=sign * 12), session_active=True
                )
                self.assertIsNone(blocked.candidate_command)
                controller.update(estimate(roll=sign * 8), session_active=True)
                below = controller.update(estimate(roll=sign * 12), session_active=True)
                self.assertFalse(below.threshold_crossed)
                self.assertIsNone(below.candidate_command)

    def test_hysteresis_and_neutral_zone_require_return_before_new_candidate(self):
        self.controller.update(estimate(roll=25), session_active=True)
        held = self.controller.update(estimate(roll=15), session_active=True)
        self.assertEqual(held.status, "HOLDING")  # above 12-degree release edge
        self.assertTrue(held.threshold_crossed)

        canceled = self.controller.update(estimate(roll=10, pitch=25), session_active=True)
        self.assertEqual(canceled.status, "AMBIGUOUS")
        self.assertIsNone(canceled.candidate_command)
        self.assertIn("AXIS", canceled.suppression_reason)
        still_outside_neutral = self.controller.update(
            estimate(roll=8.1, pitch=0), session_active=True
        )
        self.assertEqual(still_outside_neutral.status, "RETURN TO NEUTRAL")
        neutral = self.controller.update(estimate(roll=8, pitch=0), session_active=True)
        self.assertEqual(neutral.status, "NEUTRAL")
        next_candidate = self.controller.update(estimate(pitch=25), session_active=True)
        self.assertEqual(next_candidate.candidate_command, "SCROLL_DOWN")

    def test_hold_duration_must_reach_configured_time(self):
        self.controller.update(estimate(roll=24), session_active=True)
        self.clock.advance(0.399)
        almost = self.controller.update(estimate(roll=24), session_active=True)
        self.assertEqual(almost.status, "HOLDING")
        self.assertFalse(almost.hold_satisfied)
        self.clock.advance(0.001)
        ready = self.controller.update(estimate(roll=24), session_active=True)
        self.assertEqual(ready.status, "READY")
        self.assertTrue(ready.hold_satisfied)

    def test_ready_command_does_not_repeat_until_all_axes_return_to_neutral(self):
        self.controller.update(estimate(roll=25), session_active=True)
        self.clock.advance(0.4)
        first_ready = self.controller.update(estimate(roll=25), session_active=True)
        self.assertEqual(first_ready.candidate_command, "NEXT")

        changed_axis = self.controller.update(
            estimate(roll=25, pitch=40), session_active=True
        )
        self.assertEqual(changed_axis.status, "AMBIGUOUS")
        self.assertIsNone(changed_axis.candidate_command)

        neutral = self.controller.update(estimate(), session_active=True)
        self.assertEqual(neutral.status, "NEUTRAL")
        next_command = self.controller.update(estimate(pitch=25), session_active=True)
        self.assertEqual(next_command.candidate_command, "SCROLL_DOWN")
        self.assertFalse(next_command.hold_satisfied)

    def test_uncalibrated_and_tracking_loss_clear_candidate_and_require_neutral(self):
        self.controller.update(estimate(roll=25), session_active=True)
        unavailable = self.controller.update(
            estimate(roll=25, calibrated=False), session_active=True
        )
        self.assertEqual(unavailable.status, "UNAVAILABLE")
        self.assertIsNone(unavailable.candidate_command)

        still_rotated = self.controller.update(estimate(roll=25), session_active=True)
        self.assertEqual(still_rotated.status, "RETURN TO NEUTRAL")
        self.controller.update(estimate(), session_active=True)
        self.assertEqual(
            self.controller.update(estimate(roll=25), session_active=True).status,
            "HOLDING",
        )

        lost = self.controller.update(
            estimate(status="NO HAND"), session_active=True
        )
        self.assertEqual(lost.status, "UNAVAILABLE")
        self.assertIsNone(lost.candidate_command)

    def test_inactive_session_ignores_angles_and_requires_neutral_on_resume(self):
        inactive = self.controller.update(estimate(roll=30), session_active=False)
        self.assertEqual(inactive.status, "INACTIVE")
        self.assertFalse(inactive.threshold_crossed)
        resumed_rotated = self.controller.update(estimate(roll=30), session_active=True)
        self.assertEqual(resumed_rotated.status, "RETURN TO NEUTRAL")
        neutral = self.controller.update(estimate(), session_active=True)
        self.assertEqual(neutral.status, "NEUTRAL")

    def test_direction_mapping_can_be_configured(self):
        controller = RotationController(
            direction_commands={"ROLL_POSITIVE": "CUSTOM_NEXT"},
            clock=self.clock,
        )
        state = controller.update(estimate(roll=25), session_active=True)
        self.assertEqual(state.candidate_command, "CUSTOM_NEXT")

    def test_simultaneous_axis_threshold_crossings_are_ambiguous(self):
        state = self.controller.update(
            estimate(roll=26, pitch=-23), session_active=True
        )
        self.assertEqual(state.status, "AMBIGUOUS")
        self.assertEqual(state.ambiguous_axes, ("ROLL", "PITCH"))
        self.assertIsNone(state.candidate_command)
        self.assertIn("MULTIPLE AXES", state.suppression_reason)

    def test_axis_dominance_margin_suppresses_coupled_secondary_motion(self):
        # Only roll crosses 20 degrees, but pitch is close enough to suggest
        # coupled movement rather than an isolated roll command.
        state = self.controller.update(
            estimate(roll=25, pitch=18), session_active=True
        )
        self.assertEqual(state.status, "AMBIGUOUS")
        self.assertEqual(state.ambiguous_axes, ("ROLL", "PITCH"))
        self.assertIsNone(state.candidate_command)

    def test_secondary_axis_crossing_during_hold_cancels_candidate(self):
        self.controller.update(estimate(roll=32), session_active=True)
        ambiguous = self.controller.update(
            estimate(roll=32, yaw=22), session_active=True
        )
        self.assertEqual(ambiguous.status, "AMBIGUOUS")
        self.assertIsNone(ambiguous.candidate_command)

    def test_ambiguous_pose_must_return_to_neutral_before_detection(self):
        self.controller.update(estimate(roll=25, pitch=25), session_active=True)
        blocked = self.controller.update(estimate(roll=25), session_active=True)
        self.assertEqual(blocked.status, "RETURN TO NEUTRAL")
        self.assertIsNone(blocked.candidate_command)

        self.controller.update(estimate(), session_active=True)
        recovered = self.controller.update(estimate(roll=25), session_active=True)
        self.assertEqual(recovered.status, "HOLDING")
        self.assertEqual(recovered.candidate_command, "NEXT")

    def test_unconfident_orientation_suppresses_candidate_with_reason(self):
        uncertain = estimate(roll=40)
        uncertain.orientation_confident = False
        uncertain.orientation_warning = "NEAR SINGULAR"
        state = self.controller.update(uncertain, session_active=True)
        self.assertEqual(state.status, "UNAVAILABLE")
        self.assertFalse(state.threshold_crossed)
        self.assertEqual(state.suppression_reason, "NEAR SINGULAR")


if __name__ == "__main__":
    unittest.main()

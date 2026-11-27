"""Synthetic 3D landmark tests for calibrated palm-orientation estimation."""

import unittest
from math import cos, radians, sin
from types import SimpleNamespace

import numpy as np

from src.rotation_estimator import RotationEstimator


def make_hand():
    """Make a simple neutral palm whose derived local axes are +X, +Y, +Z."""
    coordinates = np.zeros((21, 3), dtype=float)
    coordinates[0] = (0.0, 0.0, 0.0)       # wrist
    coordinates[5] = (1.0, 0.5, 0.0)       # index MCP
    coordinates[9] = (0.0, 1.0, 0.0)       # middle MCP
    coordinates[17] = (-1.0, 0.5, 0.0)     # pinky MCP
    return to_landmarks(coordinates)


def to_landmarks(coordinates):
    return [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in coordinates]


def rotation_matrix(axis, angle_degrees):
    """Return a right-handed rotation about one palm-local axis."""
    angle = radians(angle_degrees)
    c = cos(angle)
    s = sin(angle)
    if axis == "x":
        return np.array(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=float)
    if axis == "y":
        return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=float)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=float)


def rotate_hand(hand, axis, angle_degrees):
    matrix = rotation_matrix(axis, angle_degrees)
    coordinates = np.array([(landmark.x, landmark.y, landmark.z) for landmark in hand])
    return to_landmarks(coordinates @ matrix.T)


def calibrated_estimator(**options):
    options.setdefault("smoothing", 1.0)
    estimator = RotationEstimator(calibration_frames=1, **options)
    reading = estimator.update(make_hand())
    assert reading.orientation_status == "TRACKING"
    return estimator


class RotationEstimatorTests(unittest.TestCase):
    def test_neutral_calibration_produces_near_zero_angles(self):
        estimator = calibrated_estimator()
        reading = estimator.update(make_hand())
        self.assertAlmostEqual(reading.roll_deg, 0.0, places=5)
        self.assertAlmostEqual(reading.pitch_deg, 0.0, places=5)
        self.assertAlmostEqual(reading.yaw_deg, 0.0, places=5)
        self.assertEqual(reading.calibration_status, "CALIBRATED")

    def test_roll_pitch_and_yaw_changes_are_detected(self):
        for axis, field in (("x", "roll_deg"), ("y", "pitch_deg"), ("z", "yaw_deg")):
            with self.subTest(axis=axis):
                estimator = calibrated_estimator()
                reading = estimator.update(rotate_hand(make_hand(), axis, 30))
                self.assertAlmostEqual(getattr(reading, field), 30.0, places=5)
                for other_field in {"roll_deg", "pitch_deg", "yaw_deg"} - {field}:
                    self.assertAlmostEqual(getattr(reading, other_field), 0.0, places=5)

    def test_angle_signs_follow_the_right_hand_rule(self):
        for axis, field in (("x", "roll_deg"), ("y", "pitch_deg"), ("z", "yaw_deg")):
            with self.subTest(axis=axis):
                estimator = calibrated_estimator()
                positive = estimator.update(rotate_hand(make_hand(), axis, 20))
                self.assertGreater(getattr(positive, field), 0)

                estimator = calibrated_estimator()
                negative = estimator.update(rotate_hand(make_hand(), axis, -20))
                self.assertLess(getattr(negative, field), 0)

    def test_small_landmark_noise_does_not_create_large_angle_jitter(self):
        estimator = calibrated_estimator(smoothing=0.25)
        base = np.array([(landmark.x, landmark.y, landmark.z) for landmark in make_hand()])
        generator = np.random.default_rng(12)
        magnitudes = []
        for _ in range(80):
            noisy = base.copy()
            for index in (0, 5, 9, 17):
                noisy[index] += generator.normal(0.0, 0.001, size=3)
            reading = estimator.update(to_landmarks(noisy))
            magnitudes.append(
                max(abs(reading.roll_deg), abs(reading.pitch_deg), abs(reading.yaw_deg))
            )
        self.assertLess(max(magnitudes), 1.0)

    def test_smoothing_wraps_across_180_degrees_by_shortest_path(self):
        estimator = calibrated_estimator(smoothing=0.25)
        previous = rotation_matrix("z", 179)
        estimator._filtered_quaternion = estimator._quaternion_from_matrix(previous)
        estimator._previous_relative_rotation = previous
        reading = estimator.update(rotate_hand(make_hand(), "z", -179))

        # Quaternion interpolation takes the 2-degree path across 180 instead
        # of treating the readings as 358 degrees apart.
        self.assertAlmostEqual(reading.yaw_deg, 179.5, places=4)
        self.assertGreater(reading.yaw_deg, 179.0)

    def test_large_angles_near_positive_and_negative_180_are_preserved(self):
        for angle in (179.0, -179.0):
            with self.subTest(angle=angle):
                estimator = calibrated_estimator(smoothing=1.0)
                rotated = rotate_hand(make_hand(), "z", angle)
                reading = estimator.update(rotated)
                for _ in range(3):
                    reading = estimator.update(rotated)
                self.assertAlmostEqual(reading.yaw_deg, angle, places=4)

    def test_euler_branch_crossing_is_flagged_for_diagnostic_and_command_suppression(self):
        estimator = calibrated_estimator(smoothing=1.0)
        before = rotation_matrix("z", 179)
        estimator._filtered_quaternion = estimator._quaternion_from_matrix(before)
        estimator._previous_relative_rotation = before
        estimator._previous_euler_angles = (0.0, 0.0, 179.0)

        reading = estimator.update(rotate_hand(make_hand(), "z", -179))
        self.assertAlmostEqual(reading.yaw_deg, -179.0, places=4)
        self.assertIn("EULER WRAP", reading.orientation_warning)
        self.assertFalse(reading.orientation_confident)

    def test_near_singular_pitch_is_reported_and_not_confident(self):
        estimator = calibrated_estimator(smoothing=1.0)
        singular_hand = rotate_hand(make_hand(), "y", 90)
        readings = [estimator.update(singular_hand) for _ in range(4)]

        final = readings[-1]
        self.assertAlmostEqual(final.pitch_deg, 90.0, places=4)
        self.assertFalse(final.orientation_confident)
        self.assertIn("NEAR SINGULAR", final.orientation_warning)
        self.assertTrue(all(value is not None for value in (
            final.roll_deg, final.pitch_deg, final.yaw_deg
        )))

    def test_large_genuine_rotation_is_preserved_after_stability_recovery(self):
        estimator = calibrated_estimator(smoothing=1.0)
        rotated = rotate_hand(make_hand(), "x", 145)
        first = estimator.update(rotated)
        self.assertIn("VERIFYING STABILITY", first.orientation_warning)
        self.assertFalse(first.orientation_confident)

        recovered = [estimator.update(rotated) for _ in range(3)][-1]
        self.assertAlmostEqual(recovered.roll_deg, 145.0, places=4)
        self.assertTrue(recovered.orientation_confident)

    def test_single_frame_landmark_jump_is_suppressed_then_recovers(self):
        estimator = calibrated_estimator(smoothing=1.0)
        base = make_hand()
        jump = rotate_hand(base, "x", 100)
        spike = estimator.update(jump)
        self.assertFalse(spike.orientation_confident)
        self.assertIn("VERIFYING STABILITY", spike.orientation_warning)

        # Returning to the original pose is another abrupt sample. Once the
        # landmarks settle, values return to neutral without preserving a spike.
        estimator.update(base)
        stable = [estimator.update(base) for _ in range(3)][-1]
        self.assertTrue(stable.orientation_confident)
        self.assertAlmostEqual(stable.roll_deg, 0.0, places=4)

    def test_compound_rotation_uses_documented_zyx_convention(self):
        roll = rotation_matrix("x", -12)
        pitch = rotation_matrix("y", 18)
        yaw = rotation_matrix("z", 25)
        composite = yaw @ pitch @ roll
        coordinates = np.array([
            (landmark.x, landmark.y, landmark.z) for landmark in make_hand()
        ])
        hand = to_landmarks(coordinates @ composite.T)
        estimator = calibrated_estimator(smoothing=1.0)
        reading = estimator.update(hand)

        self.assertAlmostEqual(reading.roll_deg, -12.0, places=4)
        self.assertAlmostEqual(reading.pitch_deg, 18.0, places=4)
        self.assertAlmostEqual(reading.yaw_deg, 25.0, places=4)

    def test_uncalibrated_reading_is_distinct_from_zero_degrees(self):
        estimator = RotationEstimator(calibration_frames=2)
        reading = estimator.update(make_hand())
        self.assertEqual(reading.orientation_status, "CALIBRATING")
        self.assertIsNone(reading.roll_deg)
        self.assertIsNone(reading.pitch_deg)
        self.assertIsNone(reading.yaw_deg)

    def test_degenerate_landmarks_are_reported_without_invalid_angles(self):
        estimator = RotationEstimator(calibration_frames=1)
        degenerate = to_landmarks(np.zeros((21, 3)))
        reading = estimator.update(degenerate)
        self.assertEqual(reading.orientation_status, "INVALID LANDMARKS")
        self.assertIsNone(reading.roll_deg)
        self.assertIsNone(reading.pitch_deg)
        self.assertIsNone(reading.yaw_deg)
        self.assertFalse(estimator.calibrated)

    def test_nearly_collinear_palm_geometry_is_rejected(self):
        points = np.zeros((21, 3), dtype=float)
        points[5] = (1.0, 0.0, 0.0)
        points[17] = (-1.0, 0.0, 0.0)
        points[9] = (0.999, 0.001, 0.0)
        reading = RotationEstimator(calibration_frames=1).update(to_landmarks(points))
        self.assertEqual(reading.orientation_status, "INVALID LANDMARKS")
        self.assertIsNone(reading.roll_deg)

    def test_missing_hand_returns_no_angles_and_keeps_calibrated_reference(self):
        estimator = calibrated_estimator()
        reading = estimator.update(None)
        self.assertEqual(reading.orientation_status, "NO HAND")
        self.assertEqual(reading.calibration_status, "CALIBRATED")
        self.assertIsNone(reading.roll_deg)
        self.assertIsNone(reading.pitch_deg)
        self.assertIsNone(reading.yaw_deg)

    def test_invalid_landmarks_after_calibration_do_not_destroy_reference(self):
        estimator = calibrated_estimator()
        reading = estimator.update(to_landmarks(np.zeros((21, 3))))
        self.assertEqual(reading.orientation_status, "INVALID LANDMARKS")
        self.assertTrue(estimator.calibrated)
        self.assertEqual(estimator.update(make_hand()).roll_deg, 0.0)

    def test_calibration_waits_for_consecutive_stable_samples(self):
        estimator = RotationEstimator(
            calibration_frames=3,
            smoothing=1.0,
            calibration_tolerance_deg=5.0,
        )
        self.assertEqual(estimator.update(make_hand()).calibration_status, "CALIBRATING 1/3")
        moved = rotate_hand(make_hand(), "x", 30)
        self.assertEqual(estimator.update(moved).calibration_status, "CALIBRATING 1/3")
        estimator.update(make_hand())
        estimator.update(make_hand())
        ready = estimator.update(make_hand())
        self.assertTrue(estimator.calibrated)
        self.assertEqual(ready.calibration_status, "CALIBRATED")

    def test_recalibration_resets_reference_to_current_orientation(self):
        estimator = calibrated_estimator()
        rotated = rotate_hand(make_hand(), "y", 25)
        before = estimator.update(rotated)
        self.assertAlmostEqual(before.pitch_deg, 25.0, places=5)

        estimator.request_recalibration()
        self.assertTrue(estimator.calibrated)  # old reference remains live while staging
        for _ in range(estimator.calibration_frames):
            estimator.update(rotated)
        self.assertTrue(estimator.commit_recalibration())
        recalibrated = estimator.update(rotated)
        self.assertAlmostEqual(recalibrated.roll_deg, 0.0, places=5)
        self.assertAlmostEqual(recalibrated.pitch_deg, 0.0, places=5)
        self.assertAlmostEqual(recalibrated.yaw_deg, 0.0, places=5)

    def test_cancelled_recalibration_keeps_previous_reference(self):
        estimator = calibrated_estimator()
        rotated = rotate_hand(make_hand(), "z", 18)
        estimator.request_recalibration()
        estimator.update(rotated)
        estimator.cancel_recalibration()
        reading = estimator.update(rotated)
        self.assertTrue(estimator.calibrated)
        self.assertAlmostEqual(reading.yaw_deg, 18.0, places=5)


if __name__ == "__main__":
    unittest.main()

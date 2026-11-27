"""Synthetic landmark tests for GestureX's rule-based gesture recognition."""

import unittest
from types import SimpleNamespace

from src.gesture_recognition import (
    PINCH_DISTANCE_RATIO,
    PINCH_RELEASE_DISTANCE_RATIO,
    GestureStabilizer,
    analyze_gesture,
    recognize_gesture,
)


def point(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def make_open_palm() -> list[SimpleNamespace]:
    """Build an upright, spread hand with 21 MediaPipe-style landmarks."""
    landmarks = [point(0.5, 0.5) for _ in range(21)]
    landmarks[0] = point(0.5, 0.9)  # wrist
    landmarks[1] = point(0.33, 0.72)  # thumb CMC, used by the palm boundary

    # Index, middle, ring, and little fingers: MCP, PIP, DIP, then tip.
    fingers = (
        (5, 0.38, 0.60, 0.49, 0.38, 0.25),
        (9, 0.50, 0.60, 0.49, 0.38, 0.25),
        (13, 0.62, 0.60, 0.49, 0.38, 0.25),
        (17, 0.72, 0.62, 0.51, 0.40, 0.27),
    )
    for mcp, x, mcp_y, pip_y, dip_y, tip_y in fingers:
        landmarks[mcp] = point(x, mcp_y)
        landmarks[mcp + 1] = point(x, pip_y)
        landmarks[mcp + 2] = point(x, dip_y)
        landmarks[mcp + 3] = point(x, tip_y)

    # The thumb is straight and spread away from the index knuckle.
    landmarks[2] = point(0.37, 0.68)
    landmarks[3] = point(0.29, 0.61)
    landmarks[4] = point(0.21, 0.54)
    return landmarks


def make_fist() -> list[SimpleNamespace]:
    """Build four curled fingers near the palm; thumb direction is arbitrary."""
    landmarks = make_open_palm()
    for mcp, x, *_ in (
        (5, 0.38),
        (9, 0.50),
        (13, 0.62),
        (17, 0.72),
    ):
        landmarks[mcp + 1] = point(x, 0.49)       # PIP
        landmarks[mcp + 2] = point(x + 0.04, 0.51)  # DIP
        landmarks[mcp + 3] = point(x + 0.07, 0.54)  # fingertip curled toward palm
    # Keep the thumb/index distance near the observed ordinary-fist value.
    landmarks[4] = point(0.534, 0.54)
    return landmarks


def make_two_finger_scroll() -> list[SimpleNamespace]:
    """Build extended index/middle fingers with folded ring/little fingers."""
    landmarks = make_open_palm()
    for mcp, x in ((13, 0.62), (17, 0.72)):
        landmarks[mcp + 1] = point(x, 0.49)  # PIP
        landmarks[mcp + 2] = point(x + 0.04, 0.51)  # DIP
        landmarks[mcp + 3] = point(x + 0.07, 0.54)  # fingertip curled inward
    return landmarks


def make_thumbs_up() -> list[SimpleNamespace]:
    """Build a raised, extended thumb with the four other fingers folded."""
    landmarks = make_fist()
    landmarks[2] = point(0.30, 0.68)  # thumb MCP
    landmarks[3] = point(0.28, 0.57)  # thumb IP
    landmarks[4] = point(0.26, 0.45)  # thumb tip above the palm boundary
    return landmarks


class GestureRecognitionTests(unittest.TestCase):
    def test_straight_open_palm(self):
        label, details = analyze_gesture(make_open_palm())
        self.assertEqual(label, "OPEN_PALM")
        self.assertGreater(details["normalized_pinch_distance"], 0.25)
        self.assertIn("tip", details["normalized_wrist_distances"]["index"])
        self.assertIn("pip", details["normalized_wrist_distances"]["index"])

    def test_open_palm_with_thumb_angled_outward(self):
        landmarks = make_open_palm()
        landmarks[2] = point(0.37, 0.68)  # thumb MCP
        landmarks[3] = point(0.30, 0.64)  # thumb IP
        landmarks[4] = point(0.23, 0.60)  # thumb tip angled outward
        self.assertEqual(recognize_gesture(landmarks), "OPEN_PALM")

    def test_open_palm_with_ambiguous_thumb_angled_inward(self):
        landmarks = make_open_palm()
        # The thumb is straight but points inward, leaving its tip closer to the
        # index MCP than its IP joint. The normal thumb rule calls it ambiguous;
        # the validated position fallback should still accept the open palm.
        landmarks[2] = point(0.21, 0.70)  # thumb MCP
        landmarks[3] = point(0.28, 0.63)  # thumb IP
        landmarks[4] = point(0.31, 0.57)  # thumb tip
        label, details = analyze_gesture(landmarks)
        self.assertEqual(details["thumb"], "AMBIGUOUS")
        self.assertEqual(label, "OPEN_PALM")

    def test_thumb_folded_across_palm_is_not_open(self):
        landmarks = make_open_palm()
        # Keep the thumb nearly straight but lay it across the palm. These
        # angle/length checks alone look extended, while the palm boundary
        # correctly identifies the tip as tucked inside the hand.
        landmarks[2] = point(0.20, 0.72)  # thumb MCP
        landmarks[3] = point(0.35, 0.68)  # thumb IP
        landmarks[4] = point(0.49, 0.64)  # thumb tip inside palm
        label, details = analyze_gesture(landmarks)
        self.assertEqual(details["thumb"], "FOLDED")
        self.assertEqual(label, "UNKNOWN")

    def test_thumb_tucked_near_palm_center_is_not_open(self):
        landmarks = make_open_palm()
        landmarks[2] = point(0.20, 0.72)
        landmarks[3] = point(0.37, 0.69)
        landmarks[4] = point(0.50, 0.68)
        label, details = analyze_gesture(landmarks)
        self.assertEqual(details["thumb"], "FOLDED")
        self.assertEqual(label, "UNKNOWN")

    def test_partially_closed_hand_is_unknown(self):
        landmarks = make_open_palm()
        # Curl the middle finger while leaving the other three extended.
        landmarks[10] = point(0.50, 0.49)  # PIP
        landmarks[11] = point(0.54, 0.51)  # DIP
        landmarks[12] = point(0.57, 0.54)  # fingertip
        self.assertEqual(recognize_gesture(landmarks), "UNKNOWN")

    def test_fist(self):
        label, details = analyze_gesture(make_fist())
        self.assertEqual(label, "FIST")
        for finger in ("index", "middle", "ring", "little"):
            self.assertEqual(details[finger], "FOLDED")

    def test_two_finger_scroll_pose(self):
        label, details = analyze_gesture(make_two_finger_scroll())
        self.assertEqual(label, "TWO_FINGER_SCROLL")
        self.assertEqual(details["index"], "EXTENDED")
        self.assertEqual(details["middle"], "EXTENDED")
        self.assertEqual(details["ring"], "FOLDED")
        self.assertEqual(details["little"], "FOLDED")

    def test_two_finger_scroll_uses_existing_three_frame_stabilizer(self):
        stabilizer = GestureStabilizer(required_frames=3)
        raw_gesture = recognize_gesture(make_two_finger_scroll())
        self.assertEqual(stabilizer.update(raw_gesture), "UNKNOWN")
        self.assertEqual(stabilizer.update(raw_gesture), "UNKNOWN")
        self.assertEqual(stabilizer.update(raw_gesture), "TWO_FINGER_SCROLL")

    def test_two_finger_scroll_does_not_require_a_thumb_pose(self):
        landmarks = make_two_finger_scroll()
        # A thumb folded across the palm is allowed for scrolling, while the
        # fingertips stay far enough apart that this is not a pinch.
        landmarks[2] = point(0.20, 0.72)
        landmarks[3] = point(0.35, 0.68)
        landmarks[4] = point(0.49, 0.64)
        self.assertEqual(recognize_gesture(landmarks), "TWO_FINGER_SCROLL")

    def test_two_finger_scroll_is_distinct_from_open_palm_fist_and_pinch(self):
        self.assertEqual(recognize_gesture(make_open_palm()), "OPEN_PALM")
        self.assertEqual(recognize_gesture(make_fist()), "FIST")

        pinch = make_two_finger_scroll()
        pinch[4] = pinch[8]
        self.assertEqual(recognize_gesture(pinch), "PINCH")

    def test_thumbs_up_requires_extended_thumb_and_four_folded_fingers(self):
        label, details = analyze_gesture(make_thumbs_up())
        self.assertEqual(label, "THUMBS_UP")
        self.assertEqual(details["thumb"], "EXTENDED")
        for finger in ("index", "middle", "ring", "little"):
            self.assertEqual(details[finger], "FOLDED")

    def test_thumbs_up_is_stable_only_after_three_matching_frames(self):
        stabilizer = GestureStabilizer(required_frames=3)
        raw_gesture = recognize_gesture(make_thumbs_up())
        self.assertEqual(stabilizer.update(raw_gesture), "UNKNOWN")
        self.assertEqual(stabilizer.update(raw_gesture), "UNKNOWN")
        self.assertEqual(stabilizer.update(raw_gesture), "THUMBS_UP")

    def test_thumbs_up_remains_distinct_from_open_palm_fist_and_pinch(self):
        self.assertEqual(recognize_gesture(make_open_palm()), "OPEN_PALM")
        self.assertEqual(recognize_gesture(make_fist()), "FIST")
        self.assertEqual(recognize_gesture(make_thumbs_up()), "THUMBS_UP")

        # A thumb/index touch is still PINCH because pinch has priority.
        pinch = make_thumbs_up()
        pinch[4] = pinch[8]
        self.assertEqual(recognize_gesture(pinch), "PINCH")

    def test_ambiguous_finger_pose_is_not_two_finger_scroll(self):
        landmarks = make_two_finger_scroll()
        # Move ring tip into the wrist-distance ambiguity band.
        landmarks[16] = point(0.6345, 0.438)
        self.assertNotEqual(recognize_gesture(landmarks), "TWO_FINGER_SCROLL")

    def test_pinch(self):
        landmarks = make_open_palm()
        # Pinch with index and thumb while the middle, ring, and little fingers
        # remain extended. Index extension is not required for pinch.
        landmarks[8] = landmarks[4]
        label, details = analyze_gesture(landmarks)
        self.assertEqual(label, "PINCH")
        self.assertLessEqual(details["normalized_pinch_distance"], PINCH_DISTANCE_RATIO)

    def test_pinch_with_other_fingers_folded(self):
        landmarks = make_fist()
        # A closed-finger pinch can have all four fingers folded, including
        # the index; thumb-index contact must still take priority over FIST.
        landmarks[4] = landmarks[8]
        self.assertEqual(recognize_gesture(landmarks), "PINCH")

    def test_ordinary_fist_distance_is_outside_pinch_range(self):
        landmarks = make_fist()
        label, details = analyze_gesture(landmarks)
        self.assertAlmostEqual(details["normalized_pinch_distance"], 0.28, places=2)
        self.assertGreater(details["normalized_pinch_distance"], PINCH_RELEASE_DISTANCE_RATIO)
        self.assertEqual(label, "FIST")

    def test_ambiguous_pose(self):
        landmarks = make_open_palm()
        # Put the ring fingertip in the tolerance band between folded/extended.
        landmarks[16] = point(0.6345, 0.438)
        self.assertEqual(recognize_gesture(landmarks), "UNKNOWN")
        self.assertEqual(analyze_gesture(landmarks)[1]["ring"], "AMBIGUOUS")

    def test_pinch_hysteresis_keeps_near_threshold_contact(self):
        landmarks = make_open_palm()
        index_tip = landmarks[8]
        palm_size = ((landmarks[0].x - landmarks[9].x) ** 2 + (landmarks[0].y - landmarks[9].y) ** 2) ** 0.5
        landmarks[4] = point(index_tip.x + 0.18 * palm_size, index_tip.y)

        self.assertNotEqual(analyze_gesture(landmarks, pinch_active=False)[0], "PINCH")
        self.assertEqual(analyze_gesture(landmarks, pinch_active=True)[0], "PINCH")

    def test_stable_label_requires_consecutive_frames(self):
        stabilizer = GestureStabilizer(required_frames=3)
        self.assertEqual(stabilizer.update("OPEN_PALM"), "UNKNOWN")
        self.assertEqual(stabilizer.update("OPEN_PALM"), "UNKNOWN")
        self.assertEqual(stabilizer.update("OPEN_PALM"), "OPEN_PALM")
        self.assertEqual(stabilizer.update("FIST"), "OPEN_PALM")
        self.assertEqual(stabilizer.update("FIST"), "OPEN_PALM")
        self.assertEqual(stabilizer.update("FIST"), "FIST")


if __name__ == "__main__":
    unittest.main()

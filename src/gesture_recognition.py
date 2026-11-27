"""Rule-based recognition for a few simple hand gestures."""

from math import acos, degrees, hypot


# Tune these module-level ratios from the normalized distance shown in the
# webcam window. A new pinch starts at 0.17 palm units and remains active until
# it grows past 0.21, creating a small hysteresis band.
PINCH_DISTANCE_RATIO = 0.17
PINCH_RELEASE_DISTANCE_RATIO = 0.21

# Finger tip-to-wrist distance must exceed the PIP-to-wrist distance by at
# least this much palm length to be confidently extended. Values within the
# tolerance band remain AMBIGUOUS.
FINGER_DISTANCE_TOLERANCE_RATIO = 0.12

# Fallback geometry used only when all four non-thumb fingers are extended but
# the thumb's stricter angle/spread classifier reports AMBIGUOUS.
OPEN_PALM_THUMB_MIN_SPREAD_RATIO = 0.23
OPEN_PALM_THUMB_MIN_LENGTH_RATIO = 0.32
OPEN_PALM_THUMB_MIN_STRAIGHTNESS = 0.70
OPEN_PALM_THUMB_MIN_ANGLE = 120
OPEN_PALM_THUMB_MAX_INWARD_FOLD_RATIO = 0.12


def _distance(first, second) -> float:
    """Return the 2D distance between two normalized landmarks."""
    return hypot(first.x - second.x, first.y - second.y)


def _joint_angle(first, joint, last) -> float:
    """Return the angle at joint in degrees (180 degrees is straight)."""
    first_vector = (first.x - joint.x, first.y - joint.y)
    last_vector = (last.x - joint.x, last.y - joint.y)
    vector_lengths = hypot(*first_vector) * hypot(*last_vector)
    if vector_lengths == 0:
        return 0.0

    dot_product = first_vector[0] * last_vector[0] + first_vector[1] * last_vector[1]
    # Clamp for floating point rounding before calling acos.
    cosine = max(-1.0, min(1.0, dot_product / vector_lengths))
    return degrees(acos(cosine))


def _straightness(hand_landmarks, start_index: int, middle_index: int, tip_index: int) -> float:
    """Compare end-to-end length with the two joint segments (1.0 is straight)."""
    start = hand_landmarks[start_index]
    middle = hand_landmarks[middle_index]
    tip = hand_landmarks[tip_index]
    segment_total = _distance(start, middle) + _distance(middle, tip)
    if segment_total == 0:
        return 0.0
    return _distance(start, tip) / segment_total


def _thumb_tip_inside_palm(hand_landmarks) -> bool:
    """Return whether the thumb tip lies inside the hand-relative palm boundary.

    The boundary follows the wrist, thumb CMC/MCP, and the four finger MCPs.
    A ray-casting point-in-polygon check uses the hand's own landmarks, so it
    works for either hand and does not depend on a fixed screen direction.
    Points on the boundary count as inside, which is the conservative choice
    for open-palm recognition.
    """
    boundary = [hand_landmarks[index] for index in (0, 1, 2, 5, 9, 13, 17)]
    tip = hand_landmarks[4]
    inside = False

    for index, start in enumerate(boundary):
        end = boundary[(index + 1) % len(boundary)]
        cross = (tip.x - start.x) * (end.y - start.y) - (tip.y - start.y) * (end.x - start.x)
        if (
            abs(cross) <= 1e-9
            and min(start.x, end.x) - 1e-9 <= tip.x <= max(start.x, end.x) + 1e-9
            and min(start.y, end.y) - 1e-9 <= tip.y <= max(start.y, end.y) + 1e-9
        ):
            return True

        crosses_ray = (start.y > tip.y) != (end.y > tip.y)
        if crosses_ray:
            crossing_x = start.x + (tip.y - start.y) * (end.x - start.x) / (end.y - start.y)
            if tip.x < crossing_x:
                inside = not inside

    return inside


def _finger_status(hand_landmarks, mcp: int, pip: int, dip: int, tip: int) -> str:
    """Classify one finger for open-palm detection from angle and straightness."""
    landmarks = hand_landmarks
    bend_angle = _joint_angle(landmarks[mcp], landmarks[pip], landmarks[dip])
    straightness = _straightness(landmarks, mcp, dip, tip)

    # Both measures should agree before assigning a state. An extended finger
    # has a nearly straight chain and an open PIP joint; a curled finger has a
    # visibly bent PIP joint and a shorter end-to-end chain.
    # Accept either a naturally bent but still straight finger chain, or a
    # nearly straight PIP joint whose projected chain is shortened by angle.
    # Requiring both measurements in either path avoids accepting a clearly
    # curled finger just because one measurement looks extended.
    if (bend_angle >= 135 and straightness >= 0.80) or (
        bend_angle >= 155 and straightness >= 0.72
    ):
        return "EXTENDED"
    if bend_angle <= 125 and straightness <= 0.78:
        return "FOLDED"
    return "AMBIGUOUS"


def _wrist_distance_metrics(hand_landmarks, pip_index: int, tip_index: int, palm_size: float) -> dict[str, float]:
    """Return wrist-to-PIP and wrist-to-tip distances normalized by palm size."""
    wrist = hand_landmarks[0]
    return {
        "tip": _distance(wrist, hand_landmarks[tip_index]) / palm_size,
        "pip": _distance(wrist, hand_landmarks[pip_index]) / palm_size,
    }


def _wrist_distance_finger_status(metrics: dict[str, float]) -> str:
    """Classify a finger using the tip/PIP distance difference from the wrist."""
    # A folded fingertip curls back toward the palm, so its distance from the
    # wrist is close to (or shorter than) the PIP's. An extended tip is clearly
    # farther away. The middle band is intentionally left undecided.
    difference = metrics["tip"] - metrics["pip"]
    tolerance = FINGER_DISTANCE_TOLERANCE_RATIO
    if difference <= tolerance:
        return "FOLDED"
    if difference >= 2 * tolerance:
        return "EXTENDED"
    return "AMBIGUOUS"


def _thumb_status(hand_landmarks, palm_size: float) -> str:
    """Classify thumb extension without depending on left/right image direction."""
    landmarks = hand_landmarks
    straightness = _straightness(landmarks, 2, 3, 4)
    bend_angle = _joint_angle(landmarks[2], landmarks[3], landmarks[4])

    # Measure spread from the thumb tip to the index knuckle, then normalize it
    # by palm size. This works for either hand and for mirrored webcam images.
    thumb_spread = _distance(landmarks[4], landmarks[5]) / palm_size

    # A straight thumb can still be folded across the palm. Reject it before
    # applying angle, length, or index-knuckle spread thresholds.
    if _thumb_tip_inside_palm(hand_landmarks):
        return "FOLDED"

    if straightness >= 0.75 and bend_angle >= 135 and thumb_spread >= 0.30:
        return "EXTENDED"
    if straightness <= 0.68 or bend_angle <= 120 or thumb_spread <= 0.20:
        return "FOLDED"
    return "AMBIGUOUS"


def _thumb_open_position_supported(hand_landmarks, palm_size: float) -> bool:
    """Confirm an ambiguous thumb is still extended enough for an open palm.

    This fallback is intentionally independent of the thumb's left/right image
    direction. It compares the thumb tip and IP joint with the index MCP, and
    checks that the thumb MCP-to-tip length is meaningful relative to the palm.
    """
    thumb_mcp = hand_landmarks[2]
    thumb_ip = hand_landmarks[3]
    thumb_tip = hand_landmarks[4]
    index_mcp = hand_landmarks[5]

    tip_spread = _distance(thumb_tip, index_mcp) / palm_size
    ip_spread = _distance(thumb_ip, index_mcp) / palm_size
    thumb_length = _distance(thumb_mcp, thumb_tip) / palm_size
    thumb_straightness = _straightness(hand_landmarks, 2, 3, 4)
    thumb_bend_angle = _joint_angle(thumb_mcp, thumb_ip, thumb_tip)

    # The tip must remain separated from the index knuckle, extend beyond the
    # thumb IP joint, and avoid folding significantly back toward the index.
    return (
        not _thumb_tip_inside_palm(hand_landmarks)
        and tip_spread >= OPEN_PALM_THUMB_MIN_SPREAD_RATIO
        and thumb_length >= OPEN_PALM_THUMB_MIN_LENGTH_RATIO
        and thumb_straightness >= OPEN_PALM_THUMB_MIN_STRAIGHTNESS
        and thumb_bend_angle >= OPEN_PALM_THUMB_MIN_ANGLE
        and tip_spread - ip_spread >= -OPEN_PALM_THUMB_MAX_INWARD_FOLD_RATIO
    )


def analyze_gesture(
    hand_landmarks,
    pinch_active: bool = False,
) -> tuple[str, dict[str, object]]:
    """Return a gesture label and temporary per-finger diagnostic values.

    The hand must contain MediaPipe's 21 normalized landmarks. Y coordinates
    increase downward in an image; the angle and distance calculations use the
    coordinates as given, so they do not assume a left/right thumb direction.
    """
    diagnostic = {
        "thumb": "AMBIGUOUS",
        "index": "AMBIGUOUS",
        "middle": "AMBIGUOUS",
        "ring": "AMBIGUOUS",
        "little": "AMBIGUOUS",
        "normalized_pinch_distance": None,
        "normalized_wrist_distances": {},
    }
    if hand_landmarks is None or len(hand_landmarks) != 21:
        return "UNKNOWN", diagnostic

    # Landmark 0 is the wrist and 9 is the middle-finger knuckle. Their distance
    # is a stable reference for scaling the pinch measurement to this hand.
    palm_size = _distance(hand_landmarks[0], hand_landmarks[9])
    if palm_size <= 0:
        return "UNKNOWN", diagnostic

    pinch_ratio = _distance(hand_landmarks[4], hand_landmarks[8]) / palm_size
    diagnostic["normalized_pinch_distance"] = pinch_ratio

    diagnostic["thumb"] = _thumb_status(hand_landmarks, palm_size)
    finger_definitions = (
        ("index", 5, 6, 7, 8),
        ("middle", 9, 10, 11, 12),
        ("ring", 13, 14, 15, 16),
        ("little", 17, 18, 19, 20),
    )
    for name, _, pip, _, tip in finger_definitions:
        metrics = _wrist_distance_metrics(hand_landmarks, pip, tip, palm_size)
        diagnostic["normalized_wrist_distances"][name] = metrics
        diagnostic[name] = _wrist_distance_finger_status(metrics)

    # Include thumb metrics for the on-screen diagnostic. Its status continues
    # to use the existing thumb geometry; fists do not require a thumb pose.
    diagnostic["normalized_wrist_distances"]["thumb"] = _wrist_distance_metrics(
        hand_landmarks, 3, 4, palm_size
    )

    # Pinch is decided before open palm or fist and does not depend on the
    # index finger's extension state. Use a wider release threshold only when
    # the preceding raw frame was already a pinch, which reduces flicker.
    pinch_threshold = (
        PINCH_RELEASE_DISTANCE_RATIO if pinch_active else PINCH_DISTANCE_RATIO
    )
    if pinch_ratio <= pinch_threshold:
        return "PINCH", diagnostic

    states = [diagnostic[name] for name in ("index", "middle", "ring", "little")]
    # THUMBS_UP reuses the existing hand-relative thumb classifier and wrist
    # distance states. Do not change any of the established thresholds.
    if diagnostic["thumb"] == "EXTENDED" and all(
        state == "FOLDED" for state in states
    ):
        return "THUMBS_UP", diagnostic

    # A scroll pose has only the index and middle fingers extended. The thumb
    # is intentionally ignored so users can hold it comfortably in any pose.
    if (
        diagnostic["index"] == "EXTENDED"
        and diagnostic["middle"] == "EXTENDED"
        and diagnostic["ring"] == "FOLDED"
        and diagnostic["little"] == "FOLDED"
    ):
        return "TWO_FINGER_SCROLL", diagnostic

    fist_candidate = all(state == "FOLDED" for state in states)

    # Keep the existing angle/straightness rules for open palm. The wrist-based
    # states above are used for fist detection and the live diagnostics.
    open_palm_states = [
        _finger_status(hand_landmarks, mcp, pip, dip, tip)
        for _, mcp, pip, dip, tip in finger_definitions
    ]
    four_fingers_extended = all(state == "EXTENDED" for state in open_palm_states)
    thumb_extended = diagnostic["thumb"] == "EXTENDED"
    thumb_position_confirms_extension = (
        diagnostic["thumb"] == "AMBIGUOUS"
        and _thumb_open_position_supported(hand_landmarks, palm_size)
    )
    if four_fingers_extended and (thumb_extended or thumb_position_confirms_extension):
        return "OPEN_PALM", diagnostic

    if fist_candidate:
        return "FIST", diagnostic

    return "UNKNOWN", diagnostic


def recognize_gesture(hand_landmarks) -> str:
    """Return a supported gesture label for 21 hand landmarks."""
    gesture, _ = analyze_gesture(hand_landmarks)
    return gesture


class GestureStabilizer:
    """Change the displayed label only after a short run of matching frames."""

    def __init__(self, required_frames: int = 3) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be at least 1")
        self.required_frames = required_frames
        self.stable_label = "UNKNOWN"
        self._pending_label = None
        self._pending_count = 0

    def update(self, raw_label: str) -> str:
        """Record one raw result and return the current stable display label."""
        if raw_label == self.stable_label:
            self._pending_label = None
            self._pending_count = 0
            return self.stable_label

        if raw_label == self._pending_label:
            self._pending_count += 1
        else:
            self._pending_label = raw_label
            self._pending_count = 1

        if self._pending_count >= self.required_frames:
            self.stable_label = raw_label
            self._pending_label = None
            self._pending_count = 0

        return self.stable_label

"""Show one hand's 21 landmarks and connections from the Mac webcam."""

from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import mediapipe as mp
from control_mode import ControlModeManager
from cursor_controller import CursorController
from gesture_actions import GestureActionMapper, map_gesture_to_action
from gesture_recognition import GestureStabilizer, analyze_gesture
from pinch_click_controller import PinchClickController
from rotation_estimator import OrientationEstimate, RotationEstimator
from rotation_calibration import RotationCalibrationController
from rotation_controller import RotationCommandState, RotationController
from scroll_controller import ScrollController


# MediaPipe Tasks requires a separate .task model file. Keep it with project data
# so it is downloaded only once and the program can reuse it on later runs.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "data" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model_file() -> bool:
    """Download the official hand model when it is not already in data/."""
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return True

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".task.tmp")
    print("Downloading the MediaPipe hand-tracking model (first run only)...")

    try:
        # Download to a temporary file so an interrupted download is not kept
        # as if it were a complete model.
        with urlopen(MODEL_URL, timeout=30) as response:
            with temporary_path.open("wb") as model_file:
                while chunk := response.read(1024 * 1024):
                    model_file.write(chunk)
        temporary_path.replace(MODEL_PATH)
    except (OSError, URLError) as error:
        temporary_path.unlink(missing_ok=True)
        print(f"Could not download the MediaPipe model: {error}", file=sys.stderr)
        print("Check your internet connection and run this command again.", file=sys.stderr)
        return False

    print(f"Model saved to {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    return True


def draw_hand_landmarks(frame, hand_landmarks, connections) -> None:
    """Draw each detected landmark and each MediaPipe hand connection."""
    height, width = frame.shape[:2]
    points = []

    # MediaPipe reports x and y as values from 0 to 1 relative to the image.
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1, cv2.LINE_AA)

    # Connections use indices into the 21-item landmark list.
    for connection in connections:
        start = points[connection.start]
        end = points[connection.end]
        cv2.line(frame, start, end, (255, 150, 0), 2, cv2.LINE_AA)


def draw_action_overlay(
    frame,
    raw_gesture: str,
    stable_gesture: str,
    mapped_action: str,
    cursor_active: bool,
    cursor_position: tuple[int, int],
    click_status: str,
    scroll_active: bool,
    session_status: str,
    interaction_status: str,
    countdown_text: str,
    mode_notice: str,
) -> None:
    """Draw gesture and interaction status on a readable dark panel."""
    lines = [
        f"SESSION: {session_status}",
        f"INTERACTION: {interaction_status}",
    ]
    if countdown_text:
        lines.append(countdown_text)
    if mode_notice:
        lines.append(f"Mode: {mode_notice}")
    lines.extend((
        f"Raw Gesture: {raw_gesture}",
        f"Stable Gesture: {stable_gesture}",
        f"Mapped Action: {mapped_action}",
        f"Cursor Control: {'ACTIVE' if cursor_active else 'INACTIVE'}",
        f"Cursor Position: {cursor_position[0]}, {cursor_position[1]}",
        f"Click: {click_status}",
        f"Scroll: {'ACTIVE' if scroll_active else 'INACTIVE'}",
    ))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    padding = 12
    line_spacing = 25

    text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    frame_height, frame_width = frame.shape[:2]
    panel_width = min(text_width + padding * 2, frame_width - 16)
    panel_height = min(line_spacing * len(lines) + padding, frame_height - 16)
    x = 8
    y = max(8, frame_height - panel_height - 8)

    # Blend a dark rectangle behind the text so labels remain readable over
    # both bright and dark parts of the camera image.
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + panel_width, y + panel_height),
        (18, 18, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    for line_number, line in enumerate(lines):
        baseline_y = y + padding + 18 + line_number * line_spacing
        cv2.putText(
            frame,
            line,
            (x + padding, baseline_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def draw_rotation_overlay(
    frame,
    estimate: OrientationEstimate,
    calibration_status: str,
    calibration_countdown: str,
    calibration_instruction: str,
    command_state: RotationCommandState,
) -> None:
    """Show live orientation, calibration, and dry-run command diagnostics."""
    def format_angle(value: float | None) -> str:
        # OpenCV's Hershey font is ASCII-oriented, so spell out degrees.
        return "--" if value is None else f"{value:+.1f} deg"

    calibrated = estimate.calibration_status == "CALIBRATED"
    lines = [
        f"ROTATION: {'CALIBRATED' if calibrated else 'NOT CALIBRATED'}",
        f"ROLL: {format_angle(estimate.roll_deg)}",
        f"PITCH: {format_angle(estimate.pitch_deg)}",
        f"YAW: {format_angle(estimate.yaw_deg)}",
        f"Orientation: {estimate.orientation_status} ({'VALID' if estimate.orientation_confident else 'UNCONFIDENT'})",
        f"Calibration: {calibration_status}",
        f"Orientation warning: {estimate.orientation_warning or '--'}",
    ]
    detected = "--"
    if command_state.active_axis and command_state.direction:
        detected = f"{command_state.active_axis} {command_state.direction}"
    lines.extend((
        f"Detected: {detected}",
        f"Candidate action: {command_state.candidate_command or '--'}",
        f"Threshold: {'CROSSED' if command_state.threshold_crossed else 'NOT CROSSED'}",
        f"Hold: {'READY' if command_state.hold_satisfied else 'WAITING'}",
        f"Command status: {command_state.status}",
    ))
    if command_state.ambiguous_axes:
        lines.append(f"Ambiguous axes: {', '.join(command_state.ambiguous_axes)}")
    if command_state.suppression_reason:
        lines.append(f"Suppressed: {command_state.suppression_reason}")
    if calibration_countdown:
        lines.append(calibration_countdown)
    if calibration_instruction:
        lines.append(calibration_instruction)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.49
    thickness = 2
    padding = 10
    line_spacing = 19
    text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    frame_height, frame_width = frame.shape[:2]
    panel_width = min(text_width + padding * 2, frame_width - 16)
    panel_height = min(line_spacing * len(lines) + padding, frame_height - 16)
    x = max(8, frame_width - panel_width - 8)
    y = max(8, frame_height - panel_height - 8)

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + panel_width, y + panel_height),
        (18, 18, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
    for line_number, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x + padding, y + padding + 16 + line_number * line_spacing),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def main() -> int:
    """Open the webcam, track one hand, and show the live video window."""
    if not ensure_model_file():
        return 1

    # CAP_AVFOUNDATION selects OpenCV's native macOS webcam backend.
    camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        print(
            "Could not open the MacBook webcam. Check camera permissions and "
            "make sure another app is not using it.",
            file=sys.stderr,
        )
        camera.release()
        return 1

    try:
        cursor_controller = CursorController()
        pinch_click_controller = PinchClickController()
        scroll_controller = ScrollController()
        control_mode = ControlModeManager()
        rotation_estimator = RotationEstimator()
        rotation_calibration = RotationCalibrationController(rotation_estimator)
        rotation_controller = RotationController()
    except Exception as error:
        print(f"Could not initialize cursor control: {error}", file=sys.stderr)
        camera.release()
        return 1

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            last_timestamp_ms = -1
            gesture_stabilizer = GestureStabilizer(required_frames=3)
            action_mapper = GestureActionMapper()
            previous_raw_gesture = "UNKNOWN"
            mode_notice = ""
            mode_notice_until = 0.0
            while True:
                success, frame = camera.read()
                if not success:
                    print("Could not read a frame from the webcam.", file=sys.stderr)
                    return 1

                # The Mac webcam feed is mirrored. Unmirror it once before
                # both MediaPipe detection and display so landmarks, cursor
                # coordinates, and the preview all use the same orientation.
                frame = cv2.flip(frame, 1)

                # The webcam frame is BGR; MediaPipe Tasks expects an RGB image.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Video mode requires timestamps that increase on every frame.
                timestamp_ms = max(time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)
                raw_gesture = "UNKNOWN"
                control_point = None
                scroll_control_y = None
                hand_present = bool(result.hand_landmarks)
                orientation_estimate = None

                if result.hand_landmarks:
                    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
                    world_hands = getattr(result, "hand_world_landmarks", None) or []
                    for hand_index, hand in enumerate(result.hand_landmarks):
                        draw_hand_landmarks(frame, hand, connections)
                        # MediaPipe landmark 8 is the index fingertip used as
                        # the calibrated cursor control point.
                        control_point = (hand[8].x, hand[8].y)
                        # Average index and middle fingertips for scrolling.
                        scroll_control_y = (hand[8].y + hand[12].y) / 2.0
                        # Tasks API supplies a corresponding 3D world-landmark
                        # list. If it is absent, the estimator reports invalid
                        # orientation rather than pretending image XY is 3D.
                        world_hand = (
                            world_hands[hand_index]
                            if hand_index < len(world_hands)
                            else None
                        )
                        orientation_estimate = rotation_estimator.update(world_hand)
                        raw_gesture, diagnostic = analyze_gesture(
                            hand,
                            pinch_active=previous_raw_gesture == "PINCH",
                        )
                        previous_raw_gesture = raw_gesture
                        stable_gesture = gesture_stabilizer.update(raw_gesture)
                        pinch_ratio = diagnostic["normalized_pinch_distance"]
                        pinch_text = "N/A" if pinch_ratio is None else f"{pinch_ratio:.2f}"
                        wrist_distances = diagnostic["normalized_wrist_distances"]
                        diagnostic_lines = (
                            f"Raw gesture: {raw_gesture}",
                            f"Stable gesture: {stable_gesture}",
                            f"Thumb: {diagnostic['thumb']} | tip/PIP[palm]: {wrist_distances['thumb']['tip']:.2f}/{wrist_distances['thumb']['pip']:.2f}",
                            f"Index: {diagnostic['index']} | tip/PIP[palm]: {wrist_distances['index']['tip']:.2f}/{wrist_distances['index']['pip']:.2f}",
                            f"Middle: {diagnostic['middle']} | tip/PIP[palm]: {wrist_distances['middle']['tip']:.2f}/{wrist_distances['middle']['pip']:.2f}",
                            f"Ring: {diagnostic['ring']} | tip/PIP[palm]: {wrist_distances['ring']['tip']:.2f}/{wrist_distances['ring']['pip']:.2f}",
                            f"Little: {diagnostic['little']} | tip/PIP[palm]: {wrist_distances['little']['tip']:.2f}/{wrist_distances['little']['pip']:.2f}",
                            f"Normalised pinch distance: {pinch_text}",
                        )
                        for line_number, line in enumerate(diagnostic_lines):
                            cv2.putText(
                                frame,
                                line,
                                (20, 25 + line_number * 22),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 0),
                                2,
                                cv2.LINE_AA,
                            )
                else:
                    previous_raw_gesture = "UNKNOWN"
                    stable_gesture = gesture_stabilizer.update("UNKNOWN")
                    orientation_estimate = rotation_estimator.update(None)

                # Activation changes only from the stabilized label, and a
                # missing hand is passed explicitly so stale labels cannot
                # toggle control mode after tracking is lost.
                mode_change = control_mode.update(
                    stable_gesture,
                    hand_present=hand_present,
                )
                if mode_change is not None:
                    mode_notice = "ACTIVATED" if mode_change == "ACTIVE" else "DEACTIVATED"
                    mode_notice_until = time.monotonic() + 1.5

                rotation_calibration.update(
                    stable_gesture,
                    hand_present=hand_present,
                    session_active=control_mode.active,
                    control_y=scroll_control_y,
                )
                rotation_command_state = rotation_controller.update(
                    orientation_estimate,
                    session_active=control_mode.active,
                    enabled=not rotation_calibration.blocks_interactions,
                )

                # Simulate the mapped action in the terminal only when the
                # stable gesture changes; no mouse or keyboard input is sent.
                triggered_action = action_mapper.update(stable_gesture)
                if triggered_action is not None:
                    print(f"Stable gesture: {stable_gesture}")
                    print(f"Mapped action: {triggered_action}")

                # The displayed mapping updates continuously; the mapper above
                # still emits terminal actions only once per stable transition.
                mapped_action = map_gesture_to_action(stable_gesture)

                # Gate all interaction controllers while the system is
                # inactive. Real labels remain visible in the recognition UI.
                interaction_raw = control_mode.gate_gesture(
                    raw_gesture,
                    hand_present=hand_present,
                )
                interaction_stable = control_mode.gate_gesture(
                    stable_gesture,
                    hand_present=hand_present,
                )
                if rotation_calibration.blocks_interactions:
                    interaction_raw = "UNKNOWN"
                    interaction_stable = "UNKNOWN"
                interaction_status = control_mode.interaction_status(
                    interaction_raw,
                    interaction_stable,
                    hand_present=hand_present,
                )
                if not control_mode.active or rotation_calibration.blocks_interactions:
                    # These state-only updates disarm click/scroll and make
                    # their status indicators immediately reflect inactivity.
                    pinch_click_controller.update(
                        "UNKNOWN", "UNKNOWN", hand_present=False
                    )
                    scroll_controller.update(
                        "UNKNOWN", "UNKNOWN", None, hand_present=False
                    )

                cursor_position = cursor_controller.process_frame(
                    interaction_raw,
                    interaction_stable,
                    control_point,
                    hand_present=hand_present,
                )
                draw_action_overlay(
                    frame,
                    raw_gesture,
                    stable_gesture,
                    mapped_action,
                    cursor_controller.active,
                    cursor_position,
                    pinch_click_controller.status,
                    scroll_controller.active,
                    control_mode.status,
                    interaction_status,
                    control_mode.countdown_text,
                    mode_notice if time.monotonic() < mode_notice_until else "",
                )
                draw_rotation_overlay(
                    frame,
                    orientation_estimate,
                    rotation_calibration.status,
                    rotation_calibration.countdown_text,
                    rotation_calibration.instruction,
                    rotation_command_state,
                )

                cv2.imshow("GestureX - Hand Tracking", frame)
                # OpenCV returns the pressed key in the low 8 bits.
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                # Check Q before sending any click. The controller also gets
                # shutdown in finally, so it cannot act after application exit.
                pinch_click_controller.update(
                    interaction_raw,
                    interaction_stable,
                    hand_present=hand_present,
                )
                scroll_controller.update(
                    interaction_raw,
                    interaction_stable,
                    scroll_control_y,
                    hand_present=hand_present,
                )
    except (RuntimeError, ValueError) as error:
        print(f"Could not start MediaPipe hand tracking: {error}", file=sys.stderr)
        return 1
    finally:
        # Always free the webcam and close the OpenCV window, even on errors.
        cursor_controller.deactivate()
        pinch_click_controller.shutdown()
        scroll_controller.shutdown()
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

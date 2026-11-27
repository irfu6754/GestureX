"""Estimate palm orientation relative to a stable, user-calibrated neutral pose."""

from dataclasses import dataclass
from math import acos, asin, atan2, cos, degrees, sin, sqrt

import numpy as np

MIN_PALM_SCALE = 1e-5
MIN_PALM_AXIS_SINE = 0.05


@dataclass(frozen=True)
class OrientationEstimate:
    """One orientation reading and its tracking/calibration state."""

    roll_deg: float | None
    pitch_deg: float | None
    yaw_deg: float | None
    calibration_status: str
    orientation_status: str
    orientation_confident: bool = False
    orientation_warning: str | None = None


class RotationEstimator:
    """Estimate relative roll, pitch, and yaw from MediaPipe world landmarks.

    Palm-frame axes are defined anatomically: +X points from pinky MCP (17)
    toward index MCP (5), +Y points from wrist (0) toward middle MCP (9) after
    removing its X component, and +Z is X cross Y. These form a right-handed
    local frame. Relative angles use Z-Y-X Euler decomposition: roll about
    local X, pitch about local Y, then yaw about local Z.

    The relative rotation is filtered as a unit quaternion before Euler
    extraction, so values around +/-180 degrees follow the short orientation
    path. Z-Y-X Euler coordinates are singular when pitch approaches +/-90
    degrees; measured angles remain visible there, but confidence is false
    and rotation commands are suspended.

    The signs follow the right-hand rule in this palm frame. The webcam image
    is unmirrored before MediaPipe inference; the frame is built from landmark
    anatomy rather than screen-left/right assumptions, so no extra X flip is
    applied here.
    """

    def __init__(
        self,
        calibration_frames: int = 15,
        smoothing: float = 0.35,
        calibration_tolerance_deg: float = 5.0,
        jump_threshold_deg: float = 60.0,
        recovery_stable_frames: int = 3,
        singularity_cosine_threshold: float = 0.15,
        filter_error_tolerance_deg: float = 15.0,
    ) -> None:
        if calibration_frames < 1:
            raise ValueError("calibration_frames must be at least 1")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in the range (0, 1]")
        if calibration_tolerance_deg <= 0:
            raise ValueError("calibration_tolerance_deg must be greater than zero")
        if jump_threshold_deg <= 0:
            raise ValueError("jump_threshold_deg must be greater than zero")
        if recovery_stable_frames < 1:
            raise ValueError("recovery_stable_frames must be at least 1")
        if not 0 < singularity_cosine_threshold < 1:
            raise ValueError("singularity_cosine_threshold must be in (0, 1)")
        if filter_error_tolerance_deg <= 0:
            raise ValueError("filter_error_tolerance_deg must be greater than zero")

        self.calibration_frames = calibration_frames
        self.smoothing = smoothing
        self.calibration_tolerance_deg = calibration_tolerance_deg
        self.jump_threshold_deg = jump_threshold_deg
        self.recovery_stable_frames = recovery_stable_frames
        self.singularity_cosine_threshold = singularity_cosine_threshold
        self.filter_error_tolerance_deg = filter_error_tolerance_deg
        self._neutral_rotation: np.ndarray | None = None
        self._calibration_samples: list[np.ndarray] = []
        self._filtered_quaternion: np.ndarray | None = None
        self._previous_relative_rotation: np.ndarray | None = None
        self._previous_euler_angles: tuple[float, float, float] | None = None
        self._recovery_frames_remaining = 0
        self._calibration_active = True
        self._auto_calibration = True

    @property
    def calibrated(self) -> bool:
        return self._neutral_rotation is not None

    @property
    def recalibration_pending(self) -> bool:
        return self._calibration_active and not self._auto_calibration

    @property
    def calibration_status(self) -> str:
        if self._calibration_active:
            return f"CALIBRATING {len(self._calibration_samples)}/{self.calibration_frames}"
        if self.calibrated:
            return "CALIBRATED"
        return "UNCALIBRATED"

    def request_recalibration(self) -> None:
        """Begin staging a new neutral reference without replacing the old one."""
        self._calibration_active = True
        self._auto_calibration = False
        self._calibration_samples.clear()

    def commit_recalibration(self) -> bool:
        """Install a staged neutral only when enough valid samples were captured."""
        if not self.recalibration_pending or len(self._calibration_samples) < self.calibration_frames:
            return False
        self._neutral_rotation = self._average_rotations(self._calibration_samples)
        self._calibration_samples.clear()
        self._calibration_active = False
        self._auto_calibration = False
        self._filtered_quaternion = None
        self._previous_relative_rotation = None
        self._previous_euler_angles = None
        self._recovery_frames_remaining = 0
        return True

    def cancel_recalibration(self) -> None:
        """Discard staged samples while preserving the last committed reference."""
        if not self._calibration_active:
            return
        self._calibration_samples.clear()
        self._calibration_active = False
        self._auto_calibration = False

    def update(self, hand_world_landmarks) -> OrientationEstimate:
        """Consume world landmarks and return relative orientation, if valid.

        Invalid or missing samples never create NaN or infinite angles. Missing
        samples also clear a partial calibration batch so calibration uses
        consecutive stable frames. An existing neutral reference is preserved.
        """
        if hand_world_landmarks is None:
            if self._calibration_active:
                self._calibration_samples.clear()
            self._suspend_tracking()
            return self._empty_reading("NO HAND")

        rotation = self._palm_rotation(hand_world_landmarks)
        if rotation is None:
            if self._calibration_active:
                self._calibration_samples.clear()
            self._suspend_tracking()
            return self._empty_reading("INVALID LANDMARKS")

        if self._calibration_active:
            self._collect_calibration_sample(rotation)

        if self._neutral_rotation is None:
            status = "CALIBRATING" if self._calibration_active else "NOT CALIBRATED"
            return self._empty_reading(status)

        # Columns of each matrix are palm axes expressed in tracker coordinates.
        # This product expresses the current axes relative to the neutral axes.
        relative_rotation = self._neutral_rotation.T @ rotation
        jump_detected = False
        if self._previous_relative_rotation is not None:
            frame_delta = self._rotation_angle_degrees(
                self._previous_relative_rotation.T @ relative_rotation
            )
            if frame_delta > self.jump_threshold_deg:
                # Preserve the reading, but pause filter updates for this frame
                # and require a short stable run before trusting it.
                self._recovery_frames_remaining = self.recovery_stable_frames
                jump_detected = True
            elif self._recovery_frames_remaining > 0:
                self._recovery_frames_remaining -= 1
        elif self._recovery_frames_remaining > 0:
            self._recovery_frames_remaining -= 1
        self._previous_relative_rotation = relative_rotation

        current_quaternion = self._quaternion_from_matrix(relative_rotation)
        if self._filtered_quaternion is None:
            self._filtered_quaternion = current_quaternion
        elif not jump_detected:
            self._filtered_quaternion = self._slerp_quaternions(
                self._filtered_quaternion,
                current_quaternion,
                self.smoothing,
            )

        filtered_rotation = self._matrix_from_quaternion(self._filtered_quaternion)
        filtered = self._extract_zyx_angles(filtered_rotation)
        euler_wrap = (
            self._previous_euler_angles is not None
            and any(
                abs(current - previous) > 180.0
                for current, previous in zip(filtered, self._previous_euler_angles)
            )
        )
        self._previous_euler_angles = filtered
        pitch = asin(max(-1.0, min(1.0, -filtered_rotation[2, 0])))
        near_singular = abs(cos(pitch)) < self.singularity_cosine_threshold
        filter_error = self._rotation_angle_degrees(
            filtered_rotation.T @ relative_rotation
        )
        warnings = []
        if jump_detected or self._recovery_frames_remaining > 0:
            warnings.append("VERIFYING STABILITY")
        elif filter_error > self.filter_error_tolerance_deg:
            warnings.append("ORIENTATION SETTLING")
        if near_singular:
            warnings.append("NEAR SINGULAR")
        if euler_wrap:
            warnings.append("EULER WRAP")
        confident = (
            self._recovery_frames_remaining == 0
            and not jump_detected
            and filter_error <= self.filter_error_tolerance_deg
            and not near_singular
            and not euler_wrap
        )
        return OrientationEstimate(
            *filtered,
            calibration_status=self.calibration_status,
            orientation_status="TRACKING",
            orientation_confident=confident,
            orientation_warning="; ".join(warnings) or None,
        )

    def _suspend_tracking(self) -> None:
        """Clear temporal filter state after invalid data, preserving neutral."""
        self._filtered_quaternion = None
        self._previous_relative_rotation = None
        self._previous_euler_angles = None
        self._recovery_frames_remaining = self.recovery_stable_frames

    def _empty_reading(self, status: str) -> OrientationEstimate:
        return OrientationEstimate(
            None,
            None,
            None,
            self.calibration_status,
            status,
            orientation_confident=False,
            orientation_warning=status,
        )

    @staticmethod
    def _palm_rotation(hand_landmarks) -> np.ndarray | None:
        """Build a proper 3D palm basis from landmarks 0, 5, 9, and 17."""
        try:
            if hand_landmarks is None or len(hand_landmarks) <= 17:
                return None
        except TypeError:
            return None

        try:
            points = np.asarray(
                [
                    [hand_landmarks[index].x, hand_landmarks[index].y, hand_landmarks[index].z]
                    for index in (0, 5, 9, 17)
                ],
                dtype=float,
            )
        except (AttributeError, TypeError, ValueError):
            return None

        if not np.isfinite(points).all():
            return None
        wrist, index_mcp, middle_mcp, pinky_mcp = points
        across = index_mcp - pinky_mcp
        across_length = np.linalg.norm(across)
        if across_length < MIN_PALM_SCALE:
            return None
        x_axis = across / across_length

        toward_fingers = middle_mcp - wrist
        toward_length = np.linalg.norm(toward_fingers)
        if toward_length < MIN_PALM_SCALE:
            return None
        y_axis = toward_fingers - np.dot(toward_fingers, x_axis) * x_axis
        y_length = np.linalg.norm(y_axis)
        if y_length < MIN_PALM_SCALE or y_length / toward_length < MIN_PALM_AXIS_SINE:
            return None
        y_axis /= y_length

        z_axis = np.cross(x_axis, y_axis)
        z_length = np.linalg.norm(z_axis)
        if z_length < 1e-8:
            return None
        z_axis /= z_length

        # Recompute Y to remove numerical non-orthogonality after normalization.
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.column_stack((x_axis, y_axis, z_axis))
        if not np.isfinite(rotation).all() or np.linalg.det(rotation) <= 0:
            return None
        return rotation

    def _collect_calibration_sample(self, rotation: np.ndarray) -> None:
        if self._calibration_samples:
            first = self._calibration_samples[0]
            difference = first.T @ rotation
            if self._rotation_angle_degrees(difference) > self.calibration_tolerance_deg:
                # A moving hand is not a neutral pose; start a new stable window.
                self._calibration_samples = [rotation]
                return

        self._calibration_samples.append(rotation)
        if self._auto_calibration and len(self._calibration_samples) >= self.calibration_frames:
            self._neutral_rotation = self._average_rotations(self._calibration_samples)
            self._calibration_samples.clear()
            self._calibration_active = False
            self._auto_calibration = False

    @staticmethod
    def _average_rotations(rotations: list[np.ndarray]) -> np.ndarray:
        """Average nearby rotation matrices and project the result onto SO(3)."""
        mean_matrix = np.mean(rotations, axis=0)
        left, _, right = np.linalg.svd(mean_matrix)
        result = left @ right
        if np.linalg.det(result) < 0:
            left[:, -1] *= -1
            result = left @ right
        return result

    @staticmethod
    def _rotation_angle_degrees(rotation: np.ndarray) -> float:
        cosine = max(-1.0, min(1.0, (np.trace(rotation) - 1.0) / 2.0))
        return degrees(acos(cosine))

    @staticmethod
    def _extract_zyx_angles(rotation: np.ndarray) -> tuple[float, float, float]:
        """Extract roll-X, pitch-Y, yaw-Z for R = Rz(yaw) Ry(pitch) Rx(roll)."""
        pitch = asin(max(-1.0, min(1.0, -rotation[2, 0])))
        if abs(cos(pitch)) > 1e-7:
            roll = atan2(rotation[2, 1], rotation[2, 2])
            yaw = atan2(rotation[1, 0], rotation[0, 0])
        else:
            # At gimbal lock, keep yaw at zero and extract the remaining
            # combined rotation as roll; this avoids unstable division.
            roll = atan2(-rotation[1, 2], rotation[1, 1])
            yaw = 0.0
        return tuple(_wrap_degrees(degrees(angle)) for angle in (roll, pitch, yaw))

    @staticmethod
    def _quaternion_from_matrix(rotation: np.ndarray) -> np.ndarray:
        """Convert an SO(3) matrix to a unit quaternion ordered [w, x, y, z]."""
        trace = float(np.trace(rotation))
        if trace > 0.0:
            scale = sqrt(trace + 1.0) * 2.0
            quaternion = np.array((
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ))
        else:
            largest = int(np.argmax(np.diag(rotation)))
            if largest == 0:
                scale = sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) * 2.0
                quaternion = np.array((
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                ))
            elif largest == 1:
                scale = sqrt(max(0.0, 1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])) * 2.0
                quaternion = np.array((
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                ))
            else:
                scale = sqrt(max(0.0, 1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])) * 2.0
                quaternion = np.array((
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                ))
        return quaternion / np.linalg.norm(quaternion)

    @staticmethod
    def _matrix_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
        """Convert normalized [w, x, y, z] quaternion to a rotation matrix."""
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        return np.array((
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ))

    @staticmethod
    def _slerp_quaternions(
        start: np.ndarray, end: np.ndarray, amount: float
    ) -> np.ndarray:
        """Interpolate on SO(3), selecting the shortest quaternion arc."""
        left = start / np.linalg.norm(start)
        right = end / np.linalg.norm(end)
        dot = float(np.dot(left, right))
        if dot < 0.0:
            right = -right
            dot = -dot
        dot = max(-1.0, min(1.0, dot))
        if dot > 0.9995:
            result = left + amount * (right - left)
            return result / np.linalg.norm(result)
        arc = acos(dot)
        denominator = sin(arc)
        return (
            sin((1.0 - amount) * arc) / denominator * left
            + sin(amount * arc) / denominator * right
        )


def _wrap_degrees(angle: float) -> float:
    """Wrap an angle to [-180, 180) for stable filtering across the boundary."""
    return (angle + 180.0) % 360.0 - 180.0

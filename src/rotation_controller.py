"""Detect stable rotation-command candidates without executing actions."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic


DEFAULT_DIRECTION_COMMANDS = {
    "ROLL_NEGATIVE": "PREVIOUS",
    "ROLL_POSITIVE": "NEXT",
    "PITCH_POSITIVE": "SCROLL_DOWN",
    "PITCH_NEGATIVE": "SCROLL_UP",
    "YAW_NEGATIVE": "PREVIOUS_PROFILE",
    "YAW_POSITIVE": "NEXT_PROFILE",
}


@dataclass(frozen=True)
class RotationCommandState:
    """Diagnostic state for one relative-orientation sample."""

    active_axis: str | None
    direction: str | None
    candidate_command: str | None
    threshold_crossed: bool
    hold_satisfied: bool
    status: str
    suppression_reason: str | None = None
    ambiguous_axes: tuple[str, ...] = ()


class RotationController:
    """Convert calibrated angles into dry-run commands after a steady hold.

    Angles are the estimator's palm-local Z-Y-X Euler readings. Positive and
    negative labels are mathematical signs; physical directions must be
    checked on the target webcam and can be changed in ``direction_commands``.
    """

    AXES = ("ROLL", "PITCH", "YAW")

    def __init__(
        self,
        threshold_deg: float = 20.0,
        release_threshold_deg: float = 12.0,
        neutral_zone_deg: float = 8.0,
        dominance_margin_deg: float = 8.0,
        hold_seconds: float = 0.4,
        direction_commands: dict[str, str] | None = None,
        clock=monotonic,
    ) -> None:
        """Create a detector.

        ``dominance_margin_deg`` is how far the strongest axis must exceed the
        next strongest axis. It rejects coupled motion close to another axis
        without requiring the other axes to remain exactly at zero.
        """
        if not 0 < neutral_zone_deg < release_threshold_deg < threshold_deg:
            raise ValueError(
                "thresholds must satisfy 0 < neutral zone < release threshold < activation threshold"
            )
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be greater than zero")
        if dominance_margin_deg <= 0:
            raise ValueError("dominance_margin_deg must be greater than zero")

        self.threshold_deg = threshold_deg
        self.release_threshold_deg = release_threshold_deg
        self.neutral_zone_deg = neutral_zone_deg
        self.dominance_margin_deg = dominance_margin_deg
        self.hold_seconds = hold_seconds
        self.direction_commands = dict(DEFAULT_DIRECTION_COMMANDS)
        if direction_commands:
            self.direction_commands.update(direction_commands)
        self._clock = clock
        self._candidate_key: str | None = None
        self._candidate_started_at: float | None = None
        self._ready_latched = False
        self._awaiting_neutral = False

    def update(
        self,
        estimate,
        *,
        session_active: bool,
        enabled: bool = True,
    ) -> RotationCommandState:
        """Return a diagnostic candidate; this method performs no OS actions."""
        if not session_active:
            self._reset_and_require_neutral()
            return self._state(
                None,
                "INACTIVE",
                suppression_reason="SESSION INACTIVE",
            )
        if not enabled:
            self._reset_and_require_neutral()
            return self._state(
                None,
                "SUSPENDED",
                suppression_reason="ROTATION CONTROL SUSPENDED",
            )
        if not self._valid_estimate(estimate):
            self._reset_and_require_neutral()
            reason = getattr(estimate, "orientation_warning", None) or "ORIENTATION NOT CONFIDENT"
            return self._state(None, "UNAVAILABLE", suppression_reason=reason)

        angles = {
            "ROLL": estimate.roll_deg,
            "PITCH": estimate.pitch_deg,
            "YAW": estimate.yaw_deg,
        }
        all_neutral = all(abs(value) <= self.neutral_zone_deg for value in angles.values())

        if self._awaiting_neutral:
            if all_neutral:
                self._awaiting_neutral = False
                return self._state(None, "NEUTRAL")
            crossed = self._crossed_axes(angles)
            if len(crossed) > 1:
                return self._state(
                    None,
                    "AMBIGUOUS",
                    suppression_reason="MULTIPLE AXES CROSSED ACTIVATION THRESHOLD",
                    ambiguous_axes=tuple(axis for axis, _ in crossed),
                    threshold_crossed=True,
                )
            return self._state(
                self._candidate_key,
                "RETURN TO NEUTRAL",
                suppression_reason="RETURN TO NEUTRAL REQUIRED",
                threshold_crossed=bool(crossed),
            )

        if self._ready_latched:
            if all_neutral:
                self._candidate_key = None
                self._candidate_started_at = None
                self._ready_latched = False
                return self._state(None, "NEUTRAL")
            axis, sign = self._split_key(self._candidate_key)
            current_angle = angles[axis]
            if current_angle * sign <= 0 or abs(current_angle) <= self.release_threshold_deg:
                self._candidate_key = None
                self._candidate_started_at = None
                self._ready_latched = False
                self._awaiting_neutral = True
                return self._state(
                    None,
                    "RETURN TO NEUTRAL",
                    suppression_reason="COMMAND RELEASED; RETURN TO NEUTRAL",
                    threshold_crossed=False,
                )
            ambiguity = self._axis_ambiguity(angles, axis)
            if ambiguity:
                self._candidate_key = None
                self._candidate_started_at = None
                self._ready_latched = False
                self._awaiting_neutral = True
                return self._state(
                    None,
                    "AMBIGUOUS",
                    suppression_reason="AXIS NOT SUFFICIENTLY ISOLATED",
                    ambiguous_axes=ambiguity,
                    threshold_crossed=True,
                )
            return self._state(self._candidate_key, "READY")

        if self._candidate_key is None:
            candidate_state = self._start_candidate(angles)
            if candidate_state is not None:
                return candidate_state
            if self._candidate_key is None:
                status = "NEUTRAL" if all_neutral else "BELOW THRESHOLD"
                return self._state(None, status)

        axis, sign = self._split_key(self._candidate_key)
        current_angle = angles[axis]
        ambiguity = self._axis_ambiguity(angles, axis)
        if ambiguity:
            self._candidate_key = None
            self._candidate_started_at = None
            self._awaiting_neutral = True
            return self._state(
                None,
                "AMBIGUOUS",
                suppression_reason="AXIS NOT SUFFICIENTLY ISOLATED",
                ambiguous_axes=ambiguity,
                threshold_crossed=True,
            )
        if current_angle * sign <= 0 or abs(current_angle) <= self.release_threshold_deg:
            # Once a candidate starts, require a return to neutral before a
            # different axis or direction can begin a fresh hold.
            self._candidate_key = None
            self._candidate_started_at = None
            self._awaiting_neutral = not all_neutral
            return self._state(
                None,
                "NEUTRAL" if all_neutral else "RETURN TO NEUTRAL",
                suppression_reason=None if all_neutral else "RETURN TO NEUTRAL REQUIRED",
            )

        elapsed = self._clock() - self._candidate_started_at
        # Monotonic timestamps are floats; tolerate rounding at the exact
        # configured boundary without making a meaningfully shorter hold pass.
        if elapsed + 1e-9 >= self.hold_seconds:
            self._ready_latched = True
            return self._state(self._candidate_key, "READY")
        return self._state(self._candidate_key, "HOLDING")

    def _start_candidate(self, angles: dict[str, float]) -> RotationCommandState | None:
        crossed = self._crossed_axes(angles)
        if len(crossed) > 1:
            self._awaiting_neutral = True
            return self._state(
                None,
                "AMBIGUOUS",
                suppression_reason="MULTIPLE AXES CROSSED ACTIVATION THRESHOLD",
                ambiguous_axes=tuple(axis for axis, _ in crossed),
                threshold_crossed=True,
            )
        if not crossed:
            return None

        axis, value = crossed[0]
        ambiguity = self._axis_ambiguity(angles, axis)
        if ambiguity:
            self._awaiting_neutral = True
            return self._state(
                None,
                "AMBIGUOUS",
                suppression_reason="AXIS NOT SUFFICIENTLY ISOLATED",
                ambiguous_axes=ambiguity,
                threshold_crossed=True,
            )

        direction = "POSITIVE" if value > 0 else "NEGATIVE"
        self._candidate_key = f"{axis}_{direction}"
        self._candidate_started_at = self._clock()
        return None

    def _crossed_axes(self, angles: dict[str, float]) -> list[tuple[str, float]]:
        return [
            (axis, value)
            for axis, value in angles.items()
            if abs(value) >= self.threshold_deg
        ]

    def _axis_ambiguity(
        self, angles: dict[str, float], intended_axis: str
    ) -> tuple[str, ...]:
        secondary = sorted(
            ((axis, abs(value)) for axis, value in angles.items() if axis != intended_axis),
            key=lambda item: item[1],
            reverse=True,
        )
        if not secondary:
            return ()
        second_axis, second_magnitude = secondary[0]
        intended_magnitude = abs(angles[intended_axis])
        if second_magnitude >= self.threshold_deg or (
            intended_magnitude - second_magnitude < self.dominance_margin_deg
        ):
            return intended_axis, second_axis
        return ()

    def _state(
        self,
        key: str | None,
        status: str,
        *,
        suppression_reason: str | None = None,
        ambiguous_axes: tuple[str, ...] = (),
        threshold_crossed: bool | None = None,
    ) -> RotationCommandState:
        if key is None:
            return RotationCommandState(
                None,
                None,
                None,
                bool(threshold_crossed),
                False,
                status,
                suppression_reason=suppression_reason,
                ambiguous_axes=ambiguous_axes,
            )
        axis, sign = self._split_key(key)
        command = self.direction_commands.get(key, "UNMAPPED")
        return RotationCommandState(
            active_axis=axis,
            direction="POSITIVE" if sign > 0 else "NEGATIVE",
            candidate_command=command,
            threshold_crossed=True,
            hold_satisfied=self._ready_latched or status == "READY",
            status=status,
            suppression_reason=suppression_reason,
            ambiguous_axes=ambiguous_axes,
        )

    def _reset_and_require_neutral(self) -> None:
        self._candidate_key = None
        self._candidate_started_at = None
        self._ready_latched = False
        self._awaiting_neutral = True

    @staticmethod
    def _split_key(key: str) -> tuple[str, int]:
        axis, direction = key.rsplit("_", 1)
        return axis, 1 if direction == "POSITIVE" else -1

    @staticmethod
    def _valid_estimate(estimate) -> bool:
        if estimate is None:
            return False
        try:
            if estimate.calibration_status != "CALIBRATED":
                return False
            if estimate.orientation_status != "TRACKING":
                return False
            if not getattr(estimate, "orientation_confident", True):
                return False
            values = (estimate.roll_deg, estimate.pitch_deg, estimate.yaw_deg)
            return all(value is not None and isfinite(value) for value in values)
        except (AttributeError, TypeError, ValueError):
            return False

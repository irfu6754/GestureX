"""Run the gesture-based hold and neutral-capture rotation calibration flow."""

from time import monotonic


class RotationCalibrationController:
    """Use a held two-finger pose to stage and commit a neutral orientation."""

    WAITING = "WAITING"
    CAPTURING = "CAPTURING"
    COMPLETE = "COMPLETE"
    CANCELLED = "CANCELLED"
    CALIBRATION_GESTURE = "TWO_FINGER_SCROLL"

    def __init__(
        self,
        rotation_estimator,
        hold_seconds: float = 2.0,
        capture_seconds: float = 2.0,
        scroll_intent_distance: float = 0.02,
        clock=monotonic,
    ) -> None:
        if hold_seconds <= 0 or capture_seconds <= 0:
            raise ValueError("calibration durations must be greater than zero")
        if scroll_intent_distance <= 0:
            raise ValueError("scroll_intent_distance must be greater than zero")
        self.rotation_estimator = rotation_estimator
        self.hold_seconds = hold_seconds
        self.capture_seconds = capture_seconds
        self.scroll_intent_distance = scroll_intent_distance
        self._clock = clock
        self.status = self.WAITING
        self.countdown_text = ""
        self._hold_started_at = None
        self._hold_start_y = None
        self._capture_started_at = None
        self._release_required = False
        self._scroll_intent_latched = False

    @property
    def blocks_interactions(self) -> bool:
        """Keep cursor, click, and scroll actions off during/after calibration."""
        return (
            self.status == self.CAPTURING
            or self._release_required
            or self._hold_started_at is not None
        )

    @property
    def instruction(self) -> str:
        if self.status == self.CAPTURING:
            return "Hold your hand in a comfortable neutral orientation"
        if self.status == self.COMPLETE:
            return "ROTATION CALIBRATION COMPLETE"
        if self.status == self.CANCELLED:
            return "ROTATION CALIBRATION CANCELLED"
        return ""

    def update(
        self,
        stable_gesture: str,
        hand_present: bool = True,
        session_active: bool = True,
        control_y: float | None = None,
    ) -> str:
        """Advance the hold/capture states using only the stable gesture."""
        now = self._clock()
        self.countdown_text = ""

        if self.status in (self.COMPLETE, self.CANCELLED) and self._release_required:
            # A lost hand is not proof that the user released the gesture.
            if hand_present and stable_gesture != self.CALIBRATION_GESTURE:
                self._release_required = False
                self.status = self.WAITING
                self._hold_started_at = None
                self._hold_start_y = None
                self._scroll_intent_latched = False
            return self.status

        if self.status == self.CAPTURING:
            if not hand_present or not session_active:
                self._cancel(require_release=True)
                return self.status
            if stable_gesture != self.CALIBRATION_GESTURE:
                # The hand is still tracked and the stable pose changed, so
                # this is a genuine release. Keep the canceled status visible.
                self._cancel(require_release=False)
                return self.status

            elapsed = now - self._capture_started_at
            remaining = self.capture_seconds - elapsed
            if remaining <= 0:
                if self.rotation_estimator.commit_recalibration():
                    self.status = self.COMPLETE
                    self._release_required = True
                else:
                    # Never replace a valid old reference with too few samples.
                    self._cancel(require_release=True)
                self._capture_started_at = None
                return self.status

            self.countdown_text = f"NEUTRAL CAPTURE IN: {remaining:.1f}s"
            return self.status

        if not session_active:
            self._hold_started_at = None
            self._hold_start_y = None
            self._scroll_intent_latched = False
            return self.status

        if not hand_present:
            if self._hold_started_at is not None:
                self.status = self.CANCELLED
                self._hold_started_at = None
                self._hold_start_y = None
                self._release_required = True
            return self.status

        if stable_gesture != self.CALIBRATION_GESTURE:
            self._hold_started_at = None
            self._hold_start_y = None
            self._scroll_intent_latched = False
            if self.status == self.CANCELLED:
                self.status = self.WAITING
            return self.status

        if self._release_required:
            return self.status

        if self._scroll_intent_latched:
            return self.status

        if self._hold_started_at is None:
            self._hold_started_at = now
            self._hold_start_y = control_y
        elif (
            control_y is not None
            and self._hold_start_y is not None
            and abs(control_y - self._hold_start_y) >= self.scroll_intent_distance
        ):
            # The user is moving the fingers to scroll, not holding still to
            # calibrate. Let the ordinary scroll controller take over until
            # the pose is released, so the two gestures remain distinguishable.
            self._hold_started_at = None
            self._hold_start_y = None
            self._scroll_intent_latched = True
            return self.status
        remaining = self.hold_seconds - (now - self._hold_started_at)
        if remaining <= 0:
            self.rotation_estimator.request_recalibration()
            self.status = self.CAPTURING
            self._capture_started_at = now
            self._hold_started_at = None
            self._hold_start_y = None
            self.countdown_text = f"NEUTRAL CAPTURE IN: {self.capture_seconds:.1f}s"
            return self.status

        self.countdown_text = f"CALIBRATION HOLD IN: {remaining:.1f}s"
        return self.status

    def _cancel(self, require_release: bool) -> None:
        self.rotation_estimator.cancel_recalibration()
        self.status = self.CANCELLED
        self._hold_started_at = None
        self._hold_start_y = None
        self._capture_started_at = None
        self._scroll_intent_latched = False
        self._release_required = require_release

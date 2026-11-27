"""Manage independent GestureX session and temporary interaction states."""

from time import monotonic


class ControlModeManager:
    """Deactivate after a held fist and reactivate after a held open palm.

    The app starts INACTIVE. Hold stable FIST for two seconds to deactivate an
    active session; hold stable OPEN_PALM for one second to reactivate it.
    Timers use monotonic time and are reset by a changed/unknown gesture or a
    lost hand. Neither timer relies on raw frame-by-frame classifications.
    """

    INTERACTION_GESTURES = {"OPEN_PALM", "PINCH", "TWO_FINGER_SCROLL"}

    def __init__(
        self,
        deactivation_hold_seconds: float = 2.0,
        activation_hold_seconds: float = 1.0,
        clock=monotonic,
    ) -> None:
        if deactivation_hold_seconds <= 0:
            raise ValueError("deactivation_hold_seconds must be greater than zero")
        if activation_hold_seconds <= 0:
            raise ValueError("activation_hold_seconds must be greater than zero")

        self.deactivation_hold_seconds = deactivation_hold_seconds
        self.activation_hold_seconds = activation_hold_seconds
        self._clock = clock
        self.active = False
        self._fist_started_at: float | None = None
        self._open_palm_started_at: float | None = None
        self._countdown_text = ""

    @property
    def status(self) -> str:
        """Return the session label for the overlay."""
        return "ACTIVE" if self.active else "INACTIVE"

    @property
    def countdown_text(self) -> str:
        """Return the current timed-transition countdown, if one is running."""
        return self._countdown_text

    def update(self, stable_gesture: str, hand_present: bool = True) -> str | None:
        """Advance the timed session transitions using the stable gesture.

        Return ACTIVE or INACTIVE only on the frame that a session transition
        occurs. Holding that gesture cannot generate a second transition.
        """
        now = self._clock()
        self._countdown_text = ""

        if not hand_present or stable_gesture == "UNKNOWN":
            self._reset_timers()
            return None

        if self.active:
            self._open_palm_started_at = None
            if stable_gesture != "FIST":
                self._fist_started_at = None
                return None

            # Start timing only when FIST is the current stable label.
            if self._fist_started_at is None:
                self._fist_started_at = now
            elapsed = now - self._fist_started_at
            remaining = self.deactivation_hold_seconds - elapsed
            if remaining <= 0:
                self.active = False
                self._reset_timers()
                return self.status

            self._countdown_text = f"DEACTIVATING IN: {remaining:.1f}s"
            return None

        self._fist_started_at = None
        if stable_gesture != "OPEN_PALM":
            self._open_palm_started_at = None
            return None

        # While inactive, only a stable open palm can start the activation timer.
        if self._open_palm_started_at is None:
            self._open_palm_started_at = now
        elapsed = now - self._open_palm_started_at
        remaining = self.activation_hold_seconds - elapsed
        if remaining <= 0:
            self.active = True
            self._reset_timers()
            return self.status

        self._countdown_text = f"ACTIVATING IN: {remaining:.1f}s"
        return None

    def interaction_status(
        self,
        raw_gesture: str,
        stable_gesture: str,
        hand_present: bool = True,
    ) -> str:
        """Report READY only when an active session has a valid stable control pose."""
        if (
            not self.active
            or not hand_present
            or raw_gesture != stable_gesture
            or stable_gesture not in self.INTERACTION_GESTURES
        ):
            return "PAUSED"
        return "READY"

    def gate_gesture(self, gesture: str, hand_present: bool = True) -> str:
        """Hide all interaction gestures while the session is inactive or hand is lost."""
        if not self.active or not hand_present:
            return "UNKNOWN"
        return gesture

    def _reset_timers(self) -> None:
        self._fist_started_at = None
        self._open_palm_started_at = None
        self._countdown_text = ""

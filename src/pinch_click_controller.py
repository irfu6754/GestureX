"""Safely turn a stable PINCH gesture into one left click per pinch."""


class PinchClickController:
    """Require a stable open-palm release before each one-shot pinch click."""

    def __init__(self, pyautogui_module=None) -> None:
        # Import lazily so tests can inject a mock and module import never
        # performs an operating-system action.
        if pyautogui_module is None:
            import pyautogui as pyautogui_module

        self._mouse = pyautogui_module
        self._armed = False
        self._shutting_down = False
        self.status = "DISABLED"

    @property
    def armed(self) -> bool:
        """Whether a stable open palm has released and armed the next click."""
        return self._armed and not self._shutting_down

    def update(
        self,
        raw_gesture: str,
        stable_gesture: str,
        hand_present: bool = True,
    ) -> str:
        """Update click state; click once only for a matching stable PINCH.

        Requiring raw and stable labels to agree prevents a gesture transition
        from clicking while the three-frame stabilizer is catching up. A
        stable OPEN_PALM is the explicit release that re-arms the next click.
        """
        if self._shutting_down:
            self._disarm()
            return self.status

        if not hand_present or raw_gesture in (
            "FIST",
            "UNKNOWN",
            "TWO_FINGER_SCROLL",
        ) or stable_gesture in ("FIST", "UNKNOWN", "TWO_FINGER_SCROLL"):
            self._disarm()
            return self.status

        if raw_gesture == "OPEN_PALM" and stable_gesture == "OPEN_PALM":
            self._armed = True
            self.status = "READY"
            return self.status

        if raw_gesture == "PINCH" and stable_gesture == "PINCH":
            if self._armed:
                # Disarm before calling PyAutoGUI so even an exception or a
                # fast following frame cannot generate a duplicate click.
                self._armed = False
                self.status = "CLICKED"
                self._mouse.click(button="left", _pause=False)
            elif self.status != "CLICKED":
                self.status = "DISABLED"
            return self.status

        # Keep CLICKED visible while the same pinch is being held through a
        # brief stabilizer transition; no new click is possible while disarmed.
        if self.status != "CLICKED":
            self.status = "DISABLED"
        return self.status

    def _disarm(self) -> None:
        self._armed = False
        self.status = "DISABLED"

    def shutdown(self) -> None:
        """Permanently disable click actions as the application exits."""
        self._shutting_down = True
        self._disarm()

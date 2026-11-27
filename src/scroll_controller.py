"""Scroll vertically from the average index/middle fingertip position."""


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


class ScrollController:
    """Convert relative two-finger vertical movement into scroll-wheel steps."""

    def __init__(
        self,
        sensitivity: float = 80.0,
        smoothing: float = 0.60,
        dead_zone: float = 0.002,
        pyautogui_module=None,
    ) -> None:
        if sensitivity <= 0:
            raise ValueError("sensitivity must be greater than zero")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in the range (0, 1]")
        if dead_zone < 0:
            raise ValueError("dead_zone cannot be negative")

        # Import lazily so tests can inject a mock and importing this module
        # cannot send scroll events to the operating system.
        if pyautogui_module is None:
            import pyautogui as pyautogui_module

        self._mouse = pyautogui_module
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.dead_zone = dead_zone
        self.active = False
        self._smoothed_y = None
        self._scroll_remainder = 0.0
        self._shutting_down = False

    def deactivate(self) -> None:
        """Stop scrolling and reset the relative movement reference."""
        self.active = False
        self._smoothed_y = None
        self._scroll_remainder = 0.0

    def update(
        self,
        raw_gesture: str,
        stable_gesture: str,
        control_y: float | None,
        hand_present: bool = True,
    ) -> int:
        """Scroll only for matching raw/stable scroll labels and a visible hand.

        Positive PyAutoGUI scroll values move the page up. Since image Y grows
        downward, upward finger motion has a negative Y delta, so its scroll
        value is positive.
        """
        if (
            self._shutting_down
            or not hand_present
            or control_y is None
            or raw_gesture != "TWO_FINGER_SCROLL"
            or stable_gesture != "TWO_FINGER_SCROLL"
        ):
            self.deactivate()
            return 0

        control_y = _clamp(control_y, 0.0, 1.0)
        if not self.active:
            # The first valid frame is a neutral reference, so entering the
            # gesture never produces a jump or an initial scroll.
            self._smoothed_y = control_y
            self.active = True
            return 0

        previous_y = self._smoothed_y
        self._smoothed_y += self.smoothing * (control_y - self._smoothed_y)
        movement = self._smoothed_y - previous_y

        # Ignore small tracking noise while still following intentional motion.
        if abs(movement) <= self.dead_zone:
            return 0

        # Image Y increases downward, so negate the relative movement: upward
        # fingers (negative delta) become positive page-up wheel steps.
        self._scroll_remainder += -movement * self.sensitivity
        # Add a tiny tolerance before truncating so values such as 7.999999999
        # caused by binary floating-point rounding still become 8 steps.
        epsilon = 1e-9
        if self._scroll_remainder > 0:
            scroll_steps = int(self._scroll_remainder + epsilon)
        elif self._scroll_remainder < 0:
            scroll_steps = int(self._scroll_remainder - epsilon)
        else:
            scroll_steps = 0
        # Keep partial wheel steps until accumulated movement reaches one step.
        if scroll_steps:
            self._mouse.scroll(scroll_steps, _pause=False)
            self._scroll_remainder -= scroll_steps
        return scroll_steps

    def shutdown(self) -> None:
        """Disable scroll actions when the webcam application exits."""
        self._shutting_down = True
        self.deactivate()
